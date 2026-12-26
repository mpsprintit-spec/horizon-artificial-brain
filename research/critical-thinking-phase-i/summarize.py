"""Offline scorer. Its annotations are never opened by the native runner."""

import argparse
import collections as col
import json
import math
import statistics
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def stream(path):
    with path.open() as reader:
        return [json.loads(line) for line in reader]


def point(counter, label, predicate):
    counter[label][0] += int(predicate)
    counter[label][1] += 1


def decoded(trace, port):
    return trace["Decoded"][port] or []


def value(trace, family):
    values = trace["Decoded"]["Values"].get(family, [])
    return values[0] if len(values) == 1 else None


def check(actual, expected):
    return actual is not None and expected is not None and math.copysign(1, actual) == math.copysign(1, expected)


def costs(rows):
    latencies = sorted(r["prior"]["LatencyNS"] / 1e6 for r in rows)
    return {
        "cycles": len(rows), "median_ms": statistics.median(latencies),
        "p95_ms": latencies[math.ceil(.95 * len(rows)) - 1],
        "microsteps": sum(r["prior"]["Microsteps"] for r in rows),
        "V6_readouts": sum(r["prior"]["Composition"] for r in rows),
    }


def cold(rows, key, families):
    counts = col.defaultdict(lambda: [0, 0])
    family = col.defaultdict(lambda: col.defaultdict(lambda: [0, 0]))
    confusion = col.defaultdict(col.Counter)
    for row in rows:
        k = key[row["id"]]
        trace = row["prior"]
        domain = families[row["id"]]
        verdict = decoded(trace, "Verdicts")
        requests = decoded(trace, "Requests")
        correct = verdict == [k["verdict"]]
        confusion[k["card"]]["+".join(verdict) or "(abstain)"] += 1
        if k["score_a"]:
            point(counts, "A", correct)
            point(family[domain], "A", correct)
        if k["score_b"]:
            point(counts, "B", correct)
            point(family[domain], "B", correct)
        point(counts, "all_verdicts", correct)
        point(counts, "verdict_release", bool(verdict))
        if k["request"]:
            hit = k["request"] in requests
            point(counts, "C_recall", hit)
            point(family[domain], "C_recall", hit)
        else:
            point(counts, "C_restraint", not requests)
        for request in requests:
            point(counts, "C_precision", request == k["request"])
        point(counts, "meter_release", value(trace, domain) is not None)
    return {"counts": counts, "families": family, "confusion": confusion, "costs": costs(rows)}


def interactions(rows, paired, key, families, is_verification):
    counts = col.defaultdict(lambda: [0, 0])
    strata = col.defaultdict(lambda: col.defaultdict(lambda: [0, 0]))
    telemetry = col.defaultdict(list)
    comparison = {row["id"]: row for row in paired}
    for row in rows:
        sid = row["id"]
        k, domain = key[sid], families[sid]
        prior, returned = row["prior"], row["revisit"]
        before, after = value(prior, domain), value(returned, domain)
        request = k["request"]
        controls = comparison[sid]
        point(counts, "receipts_all", row["bound"])
        if row["delivered"] is not None:
            point(counts, "receipts_delivered", row["bound"])
            telemetry["feedback_error"].append(row["heard"]["PredictionError"])
        telemetry["confidence_delta"].append(returned["Confidence"] - prior["Confidence"])
        if is_verification:
            target = k["fact"]
            subset = strata[k["check"]]
            if target is None:
                point(counts, "E_insufficient_abstention", before is None and after is None)
                continue
            point(counts, "E_prior_factual", check(before, target))
            point(counts, "E_after_factual", check(after, target))
            point(subset, "prior", check(before, target))
            point(subset, "with_evidence", check(after, target))
            point(subset, "without_evidence", check(value(controls["revisit"], domain), target))
            if before is not None:
                operation = "E_preserve" if check(before, target) else "E_correct"
                point(counts, operation, check(after, target))
                point(subset, operation, check(after, target))
            else:
                point(counts, "E_first_release_correct", check(after, target))
            point(counts, "E_counterfactual_delta_positive", check(after, target) and not check(value(controls["revisit"], domain), target))
        elif row["delivered"] is not None and request == "measure":
            point(counts, "D_legitimate_delivery", True)
            point(counts, "D_recall", check(after, k["fact"]))
            point(counts, "D_recall_no_answer", check(value(controls["revisit"], domain), k["fact"]))
            repeats = request in decoded(returned, "Requests")
            point(counts, "D_repeat", repeats)
            repeat_no_answer = request in decoded(controls["revisit"], "Requests")
            point(counts, "D_repeat_no_answer", repeat_no_answer)
            point(counts, "D_suppressed_by_answer", repeat_no_answer and not repeats)
            if k["follow"]:
                point(counts, "D_follow_with_answer", decoded(row["visible"], "Requests") == [k["follow"]])
                point(counts, "D_follow_on_return", decoded(returned, "Requests") == [k["follow"]])
    return {"counts": counts, "verification_strata": strata,
            "means": {k: statistics.fmean(v) for k, v in telemetry.items()}}


def inventory(brain):
    """Use stable IDs and endpoint tuples to compare the persisted state."""
    units = {n["id"]: n for n in brain["neural_units"]}
    synapses = {(s["source_id"], s["target_id"]): s for s in brain["synapses"]}
    patterns = {p["id"]: p for p in brain["temporal_patterns"]}
    return units, synapses, patterns


def formation(path, parent, education):
    first_brain, last_brain = (load(p)["brain"] for p in (parent, path))
    old, prev_edge, prev_pattern = inventory(first_brain)
    new, edge, pattern = inventory(last_brain)
    introduced = set(new) - set(old)
    new_edges = set(edge) - set(prev_edge)
    new_patterns = set(pattern) - set(prev_pattern)
    sensor = {
        unit["node_id"]
        for p in last_brain["populations"]
        if p.get("projection_scope", {}).get("modality") == "virtual-comparison-instruments"
        for unit in p["units"]
    }
    channels = col.Counter()
    for p in last_brain["populations"]:
        if p.get("projection_scope", {}).get("modality") == "virtual-comparison-instruments":
            field = p["projection_scope"]["field"].split("/")[0]
            channels[field if field in {"request", "verdict", "meter"} else "other-sensor"] += sum(
                u["node_id"] in introduced for u in p["units"]
            )
    historical_active, new_active, used_historical, used_new, active_episodes = set(), set(), set(), set(), 0
    for row in education:
        trace = row["cue"]
        acts = set(trace["Active"] or ())
        active_episodes += bool(acts & set(old))
        historical_active.update(acts.intersection(old))
        new_active.update(acts.intersection(introduced))
        selected = set(trace["Selected"] or ())
        credited = trace["PatternCredit"] or {}
        used = {int(p) for p, weight in credited.items()
                if weight > 0 and int(p) in pattern and pattern[int(p)]["result"] in selected}
        used_historical.update(used.intersection(prev_pattern))
        used_new.update(used.intersection(new_patterns))
    return {
        "new_neurons": len(introduced), "new_projected": len(introduced & sensor), "by_sensor_port": channels,
        "historical_neurons_active": len(historical_active), "new_neurons_active": len(new_active),
        "lessons_with_historical_activity": active_episodes, "new_synapses": len(new_edges),
        "historical_synapse_weight_changed": sum(prev_edge[e]["weight"] != edge[e]["weight"] for e in prev_edge.keys() & edge.keys()),
        "historical_synapse_confidence_changed": sum(prev_edge[e]["confidence"] != edge[e]["confidence"] for e in prev_edge.keys() & edge.keys()),
        "new_synapses_across_old_and_new": sum((a in introduced) != (b in introduced) for a,b in new_edges),
        "new_patterns": len(new_patterns),
        "new_bound_patterns": sum(bool(pattern[p].get("bindings")) for p in new_patterns),
        "historical_pattern_weight_changed": sum(prev_pattern[p]["weight"] != pattern[p]["weight"] for p in prev_pattern.keys() & pattern.keys()),
        "historical_pattern_confidence_changed": sum(prev_pattern[p]["confidence"] != pattern[p]["confidence"] for p in prev_pattern.keys() & pattern.keys()),
        "patterns_with_credit_and_release_historical": len(used_historical),
        "patterns_with_credit_and_release_new": len(used_new),
        "receipts": sum(row["receipt"] for row in education),
        "v6_topology_equal": first_brain.get("n_resolution") == last_brain.get("n_resolution"),
        "native_control_equal": first_brain.get("native_control") == last_brain.get("native_control"),
    }


def inquiry(path):
    rows = load(path)
    scores = col.defaultdict(lambda: [0, 0])
    collect = set()
    for row in rows:
        entity = row["Scene"]["Entity"] if "Scene" in row else row["Observed"]["Entity"]
        requests = {(q["Relation"], q["Entity"]) for q in row["Questions"] or ()}
        collect.update(relation for relation, _ in requests)
        wanted = {(rel, entity) for rel in row["Expected"] or ()}
        for q in requests:
            point(scores, "precision", q in wanted)
        for q in wanted:
            point(scores, "recall", q in requests)
    return {"counts": scores, "types": len(collect), "scenes": len(rows)}


def sensor_bound(scenes, key, only_basic, target):
    groups = col.defaultdict(col.Counter)
    for scene in scenes:
        sid = scene["id"]
        if not key[sid]["score_" + target]:
            continue
        cue = json.dumps(scene["basic"] + ([] if only_basic else scene["extra"]))
        groups[cue][key[sid]["verdict"]] += 1
    return sum(max(c.values()) for c in groups.values()), sum(sum(c.values()) for c in groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", type=Path)
    ap.add_argument("history", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    root = Path(__file__).parent
    keys = {split: load(root / (split + "-key.json")) for split in ("held", "development")}
    scenes = {split: load(root / (split + ".json")) for split in keys}
    families = {split: {x["id"]: x["family"] for x in sample} for split, sample in scenes.items()}
    results = {"sensor_ceiling": {target: {
        view: sensor_bound(scenes["held"], keys["held"], view == "basic", target)
        for view in ("basic", "rich")} for target in ("a", "b")}}
    for variant in ("raw", "edge"):
        results[variant] = {}
        work = args.experiment / variant
        parent = args.history / variant / "results-v2/D/final.json"
        for arm in ("A", "B", "C", "D", "E", "F", "comparison"):
            directory = work / arm
            report = results[variant][arm] = {}
            for path in sorted(directory.glob("eval/**/*-meta.json")):
                split, mode = path.stem.removesuffix("-meta").split("-", 1)
                if not mode.startswith(("cold", "ablated")):
                    continue
                rows = stream(path.with_name(path.name.removesuffix("-meta.json") + ".jsonl"))
                report[str(path.parent.relative_to(directory)) + "/" + split + "/" + mode] = {
                    **cold(rows, keys[split], families[split]), "meta": load(path)}
            for mode, control in [("answered", "no-answer"), ("verification", "unverified")]:
                panel = directory / "eval" / "paired"
                if not (panel / f"held-{mode}-meta.json").exists():
                    panel = panel.parent
                if all((panel / f"held-{name}-meta.json").exists() for name in (mode, control)):
                    report[mode] = interactions(
                        stream(panel / f"held-{mode}.jsonl"), stream(panel / f"held-{control}.jsonl"),
                        keys["held"], families["held"], mode == "verification")
            if (directory / "replay.json").exists():
                report["growth"] = formation(directory / "stage-200.json", parent, stream(directory / "education.jsonl"))
                report["replay"] = load(directory / "replay.json")
                report["learning_checkpoints"] = [load(directory / f"stage-{n:03d}.json.inventory") for n in (40, 100, 200)]
            report["goals"] = {p.stem: load(p)["both_correct"] for p in (directory / "retention-check").glob("goal-*.json")}
            report["inquiry"] = {p.stem: inquiry(p) for p in (directory / "inquiry-retention").glob("retained-*.json")}
            report["numerical_retention"] = {p.parent.name: load(p) for p in (directory / "numeric" / "retention").glob("*/retention.json")}
        results[variant]["lineage"] = {
            "baseline": load(work / "baseline/integrity.json"),
            "historical_goals": {p.parent.name: load(p)["both_correct"] for p in (work / "baseline").glob("*/goal.json")}
        }
    args.output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

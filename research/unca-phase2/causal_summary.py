"""Summarize the independent witnesses and the frozen causal panels."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


ARMS = "ABCDEFGH"
EXPOSURES = (0, 1, 5, 10, 25, 50, 100)
KINDS = ("raw", "edge")


def json_lines(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def load(path):
    return json.loads(path.read_text())


def count_recorded_choices(rows):
    return dict(sorted(Counter(str(row["choice"]) for row in rows).items()))


def vector_max_difference(a, b):
    return max((abs(a.get(key, 0) - b.get(key, 0)) for key in a.keys() | b.keys()), default=0)


def summarize_path(paths):
    bases = {}
    cuts = defaultdict(Counter)
    operands = defaultdict(Counter)
    for path in paths:
        for row in json_lines(path):
            i, kind = row["case"], row["kind"]
            if kind == "base":
                assert i not in bases, i
                bases[i] = row
                continue
            base = bases[i]
            assessment = base["base"]["Assessment"]
            actual = base["base"]["Actual"]
            if "forecast" in row:
                count = cuts[kind]
                before = base["base"]["Forecast"]
                after = row["forecast"]
                count["interventions"] += 1
                count["predicted_activation_changed"] += vector_max_difference(
                    before["prediction"], after["prediction"]) > 1e-10
                count["activation_changed"] += vector_max_difference(
                    {key: item["V"] for key, item in base["base"]["Trace"]["Frames"][0]["Field"]["A"].items()},
                    {key: item["V"] for key, item in row["activation"]["A"].items()}) > 1e-10
                count["support_changed"] += before.get("pattern_credit") != after.get("pattern_credit")
                count["assessment_changed"] += assessment != row["assessment"]
                count["action_changed"] += actual["Choice"] != row["actual"]["Choice"]
                count["physical_result_changed"] += actual["Result"] != row["actual"]["Result"]
            else:
                operands[kind]["interventions"] += 1
                operands[kind]["assessment_changed"] += assessment != row["assessment"]
                operands[kind]["identity_changed"] += (
                    assessment.get("node_ids") != row["assessment"].get("node_ids"))
    assert len(bases) == 12, paths
    return {
        "cases": len(bases),
        "support_counts": dict(Counter(str(len(row["base"]["Assessment"].get("alternatives", []))) for row in bases.values())),
        "ack_population_sizes": dict(Counter(str(len(row["legacy_emission"] or [])) for row in bases.values())),
        "action_counts": dict(Counter(str(row["base"]["Actual"]["Choice"]) for row in bases.values())),
        "cuts": dict(cuts),
        "operand_interventions": dict(operands),
    }


def summarize_operands(path):
    counts = defaultdict(Counter)
    reference = {}
    gains = defaultdict(Counter)
    for row in json_lines(path):
        if "binding_probe" in row:
            for key in ("original_gain", "different_numeric_gain", "different_context_gain"):
                gains[key][str(row[key])] += 1
            continue
        kind, i = row["probe"], row["case"]
        if kind == "original":
            reference[i] = row
            counts[kind]["curiosity_changed_assessment"] += row["assessment"] != row["after_native_curiosity"]
        base = reference[i]
        counts[kind]["probes"] += 1
        counts[kind]["assessment_changed"] += row["assessment"] != base["assessment"]
        counts[kind]["choice_changed"] += row["choice"] != base["choice"]
        counts[kind]["abstained"] += row["choice"] < 0
    return dict(probes=counts, gains=gains)


def summarize_apparatus(path):
    cases = defaultdict(dict)
    for row in json_lines(path):
        cases[row["case"]][row["variant"]] = row
    assert len(cases) == 12
    stats = defaultdict(Counter)
    for case in cases.values():
        a = case["original"]
        for variant in ("altered-apparatus", "irrelevant-observation"):
            b = case[variant]
            result = stats[variant]
            result["cases"] += 1
            result["minimal_reference_changed"] += a["reference"] != b["reference"]
            result["reference_actions_disjoint"] += not set(a["reference"] or []).intersection(b["reference"] or [])
            result["choice_changed"] += a["executed"]["Choice"] != b["executed"]["Choice"]
            result["assessment_changed"] += a["executed"]["Assessment"] != b["executed"]["Assessment"]
            result["physical_result_changed"] += a["executed"]["Result"] != b["executed"]["Result"]
    return stats


def action_inventory(grounded, ports):
    brain, ports = load(grounded)["brain"], load(ports)
    wanted = {tuple(sorted(ports[key])): key for key in ("Order", "Distance", "Both", "Stop")}
    actions = Counter(dict.fromkeys(wanted.values(), 0))
    antecedents = defaultdict(set)
    for pattern in brain["temporal_patterns"]:
        observation = pattern.get("ordered_observation") or {}
        stimulus = observation.get("stimulus", [])
        if len(stimulus) < 2:
            continue
        name = wanted.get(tuple(sorted(stimulus[-1])))
        if name:
            actions[name] += 1
            key = json.dumps([stimulus[:-1], observation.get("context"), observation.get("data")])
            antecedents[key].add(name)
    return {
        "stored_action_pattern_rows": actions,
        "distinct_antecedents": len(antecedents),
        "matched_multiple_action_destinations": sum(len(actions) > 1 for actions in antecedents.values()),
        "experience_traces": len(brain.get("experience_traces") or []),
    }


def summarize_stored_signal(path):
    data = load(path)
    projections = Counter(str(v) for row in data["stored"] for v in row["local_projection"])
    novel = Counter(str(r["gain_with_all_groups_ready"]) for r in data["novel_probes"])
    learned = Counter(str(r["gain_with_all_groups_ready"]) for r in data["stored"])
    return dict(receipts=data["receipts"], projections=projections, novel_gains=novel,
                learned_gains=learned, patterns_with_conductance=data["patterns_with_conductance"])


def feedback_digest(record):
    return json.dumps(record["after_encoding"], sort_keys=True, separators=(",", ":"))


def summarize_condition(directory):
    completed = load(directory / "complete.json")
    records = list(json_lines(directory / "experiences.jsonl"))
    assert len(records) == completed["experiences"] == 100
    assert [r["n"] for r in records] == list(range(1, 101))
    measures = defaultdict(dict)
    growth = {}
    for row in json_lines(directory / "measurements.jsonl"):
        n, phase = row["n"], row["phase"]
        if row.get("resource"):
            growth[phase, n] = row
            continue
        panel = row["rows"]
        measures[phase, n][row["panel"]] = {
            "correct": sum(r["correct"] for r in panel),
            "physical_success": sum(r["physical_success"] for r in panel),
            "total": len(panel),
            "choices": count_recorded_choices(panel),
            "both_required": sum(r["minimal_reads"] == 2 for r in panel),
        }
    assert all(set(measures["immediate", n]) == {"primary", "held"} for n in EXPOSURES)
    baseline, end = growth["immediate", 0], growth["immediate", 100]
    assert all(measures[phase, 100]["held"]["total"] == 32 for phase in ("24h", "after-other-context"))
    summary = {
        "choices_executed": dict(sorted(Counter(str(r["actual"]["Choice"]) for r in records).items())),
        "legacy_pending": sum(r["has_pending"] for r in records),
        "acknowledgements_matching_pending": sum(r["reception_matches"] for r in records),
        "binding_requested": sum(r["requested_binding"] for r in records),
        "receipts": sum(r["receipt"] is not None for r in records),
        "episodes_with_selection_sensitive_group": sum(bool(r["capture"].get("AssessmentSelectionGroups")) for r in records),
        "eligible_populations": dict(sorted(Counter(str(r["capture"].get("AssessedPopulations", 0)) for r in records).items())),
        "measures": {f"{phase}/{n}": v for (phase, n), v in measures.items()},
        "growth": {k: [baseline[k], end[k]] for k in ("brain_bytes", "receipts", "receipt_bytes", "patterns", "pending")},
    }
    assert all(summary[k] <= 100 for k in ("legacy_pending", "receipts"))
    return summary, [feedback_digest(r) for r in records]


def summarize_circuit(root):
    scores = defaultdict(lambda: [0, 0])
    for row in json_lines(root / "measurements.jsonl"):
        if row["n"] == 100 and "correct" in row:
            group = scores[f'{row["arm"]}/{row["panel"]}']
            group[0] += row["correct"]
            group[1] += len(row["decisions"])
    projection = [
        {k: row[k] for k in ("correct", "total", "projection_removed")}
        for row in json_lines(root / "common-projection-intervention.jsonl") if row["n"] == 100
    ]
    return dict(scores=scores, common_projection_intervention=projection)


def summarize_retention(reference, candidate):
    readers_before, readers_after = [load(path / "readers.json") for path in (reference, candidate)]
    historical, now = [load(path / "ae.json") for path in (reference, candidate)]
    integrated = load(candidate / "integrated.json")
    c = now["ad"]["C"]["Probes"]
    e = now["e1"]["Probes"]
    return {
        "identical_readers": sum(row == old for row, old in zip(readers_after, readers_before, strict=True)),
        "reader_count": len(readers_before),
        "l1": sum(row["matchingRoute"] for row in integrated),
        "stop": sum(row["result"]["Why"] == "learned-stop" for row in integrated),
        "l1_stop_count": len(integrated),
        "C": [sum(row["Greedy"] == row["Optimal"] for row in c), len(c)],
        "E1": [sum(row["Action"] == row["Optimal"] for row in e), len(e)],
        "positive_margins": {key: sum(x > 0 for x in now["ad"][key]) for key in ("A", "B", "D")},
        "max_margin_delta": max(abs(a - b) for key in ("A", "B", "D")
                                for a, b in zip(historical["ad"][key], now["ad"][key], strict=True)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--complete", action="store_true", help="require all seeds and restart checks")
    args = parser.parse_args()
    root, runs = args.workspace, args.workspace / "runs"
    results = {"baseline_circuit": summarize_circuit(runs / "circuit-base")}
    lab = load(runs / "causal-lab/selection-contrasts.json")
    results["native_controlled_trace"] = {
        key: lab[key] for key in ("tp", "fp", "tn", "fn")
    } | {"max_score_error": max(x["ScoreAbsoluteError"] for x in lab["rows"])}
    summary = {}
    for kind in KINDS:
        setup = root / "evidence" / ("authentic-raw-setup" if kind == "raw" else "authentic-edge-setup-corrected")
        data = dict(
            operands=summarize_operands(runs / f"operands-{kind}/information-operands.jsonl"),
            stored_signal=summarize_stored_signal(runs / f"signal-base-{kind}/stored-signal-use.json"),
            action_inventory=action_inventory(setup / "grounded.json", setup / "ports.json"),
            runs={},
        )
        paths = sorted((runs / f"path-{kind}").rglob("causal-path.jsonl"))
        if kind == "raw" or all((p.parent / "resources.json").is_file() for p in paths):
            data["path"] = summarize_path(paths)
        for seed in range(3):
            conditions, feedback = {}, {}
            for arm in ARMS:
                stage = runs / f"confirmed-{kind}/{seed}/run-{seed}-{arm}"
                if (stage / "complete.json").is_file():
                    conditions[arm], feedback[arm] = summarize_condition(stage)
                elif args.complete:
                    raise FileNotFoundError(stage / "complete.json")
            if not conditions:
                continue
            marks = {}
            for a, b in (("D", "G"), ("D", "H"), ("D", "E")):
                if a in feedback and b in feedback:
                    marks[f"{a}/{b}"] = (Counter(feedback[a]) == Counter(feedback[b]) if b == "E"
                                          else feedback[a] == feedback[b])
            data["runs"][str(seed)] = dict(conditions=conditions, feedback_controls=marks)
        ret = runs / f"retention-{kind}"
        if (ret / "ae.json").is_file():
            data["retention"] = summarize_retention(root / f"evidence/retention/{kind}/grounded", ret)
        trace = runs / f"trace-{kind}/native-assessment-summary.json"
        if trace.is_file():
            data["native_trace"] = load(trace)
        apparatus = runs / f"apparatus-{kind}/apparatus-shifts.jsonl"
        if apparatus.is_file():
            data["apparatus"] = summarize_apparatus(apparatus)
        if args.complete:
            assert all(key in data for key in ("path", "retention", "native_trace", "apparatus"))
            assert all(load(runs / f"confirmed-{kind}/{seed}/resources.json")["exit"] == 0 for seed in range(3))
            assert all(set(row["feedback_controls"]) == {"D/G", "D/H", "D/E"} for row in data["runs"].values())
        summary[kind] = data
    results["authentic"] = summary
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({"complete_conditions": sum(len(run["conditions"]) for d in summary.values() for run in d["runs"].values())}))


if __name__ == "__main__":
    main()

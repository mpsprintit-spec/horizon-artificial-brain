#!/usr/bin/env python3
"""Compare the frozen probes stage by stage and require every intended arm."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import median

TOL = 1e-10
ARMS = ("A", "B", "C")
ACTIONS = {-1: "abstain", 0: "stop", 1: "ordering", 2: "distance", 3: "joint"}


def json_at(path):
    return json.loads(path.read_bytes())


def distance(left, right):
    return max((abs((left or {}).get(key, 0) - (right or {}).get(key, 0))
                for key in set(left or {}) | set(right or {})), default=0)


def changed_values(left, right):
    return len(left or []) != len(right or []) or any(abs(a - b) > TOL for a, b in zip(left or [], right or []))


def coordinates(row):
    return (row["Composition"] or {}).get("coordinates", [])


def resolution(row):
    return (row["Composition"] or {}).get("n_resolution") or {}


def alternatives(row):
    return [item["node_ids"] for item in row["Assessment"].get("alternatives", [])]


def physical(row):
    return row["Actual"]["Result"]["Steps"]


def compare(x, y):
    return {
        "neural_input": x["Cue"] != y["Cue"],
        "numeric_scalar": abs(resolution(x).get("value", 0) - resolution(y).get("value", 0)) > TOL,
        "numeric_codes": distance(code(x), code(y)) > TOL,
        "composition_activity": distance(x["CompActivity"], y["CompActivity"]) > TOL,
        "injected_activity": distance(x["Injected"], y["Injected"]) > TOL,
        "activation": distance(x["Activation"], y["Activation"]) > TOL,
        "internal_confidence": distance(x["Confidence"], y["Confidence"]) > TOL,
        "forecast": distance(x["Forecast"].get("prediction"), y["Forecast"].get("prediction")) > TOL,
        "support": distance(x["Support"], y["Support"]) > TOL,
        "transmission": distance(x["Transmission"], y["Transmission"]) > TOL,
        "credit": distance(x["Credit"], y["Credit"]) > TOL,
        "alternatives": alternatives(x) != alternatives(y),
        "scores": changed_values(x["Scores"], y["Scores"]),
        "confidence": abs(x["Assessment"]["confidence"] - y["Assessment"]["confidence"]) > TOL,
        "assessment": x["Assessment"] != y["Assessment"],
        "choice": x["Actual"]["Choice"] != y["Actual"]["Choice"],
        "executed": x["Actual"]["Executed"] != y["Actual"]["Executed"],
        "physical": physical(x) != physical(y),
        "correct": x["Minimum"] != y["Minimum"],
    }


def code(row):
    return {str(unit["node"]): unit["code"] for unit in resolution(row).get("units", [])}


def counts(changes):
    output = Counter()
    for comparison in changes:
        output.update(key for key, different in comparison.items() if different)
    return dict(output)


def score(row):
    if row.get("Error"):
        raise ValueError(f"Refusal passed into score for {row['ID']}/{row['Arm']}")
    actual = row["Actual"]
    return {
        "n": 1,
        "release": int(actual["Choice"] >= 0),
        "minimum": int(row["Minimum"]),
        "reachable_minimum": int(row["Feasible"]),
        "physical_within": int(actual["Result"]["Within"]),
        "joint": int(actual["Choice"] == 3),
        f"choice_{ACTIONS[actual['Choice']]}": 1,
    }


def pulse_counts(row, port):
    trace = row["DC"]
    origins = {int(key) for key in (row["Injected"] or {})}
    feature_ids = {int(key) for key in code(row)}
    summary = Counter(records=1, complete=int(trace["Complete"]),
                      advances=row["NativeAdvances"], recorded_pulses=trace["Count"])
    for pulse in trace["Events"] or []:
        edge = pulse["Address"]["Edge"]
        if edge["source"] not in origins or not (pulse["Signed"]["V"] or pulse["Confidence"]["V"]):
            continue
        summary["nonzero_composition_pulses"] += 1
        if edge["source"] in feature_ids:
            summary["nonzero_feature_pulses"] += 1
        if edge.get("inhibitory", False):
            summary["recorded_inhibitory_composition_pulses"] += 1
        if pulse["Signed"]["V"]:
            for target in ("Order", "Distance", "Stop"):
                if edge["target"] in port[target]:
                    summary[f"nonzero_amplitude_at_{target.lower()}"] += 1
    return summary


def per_arm_stats(rows):
    result = Counter()
    for row in rows:
        result.update(score(row))
    return dict(result)


def summarize_panel(panel_dir, cohort, shards, inventory):
    cases = json_at(panel_dir / f"panel-{cohort}.json")["Cases"]
    frozen = {case["ID"]: case for case in cases}
    records = {}
    pulse = defaultdict(Counter)
    for part in range(shards):
        with gzip.open(panel_dir / f"{cohort}-{part}-of-{shards}.jsonl.gz", "rt") as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["ID"], row["Arm"])
                if key in records:
                    raise ValueError(f"Repeated trial {key}")
                if row.get("DC"):
                    pulse[row["Arm"]].update(pulse_counts(row, inventory["port_ids"]))
                    del row["DC"]
                records[key] = row
    expected = {(case["ID"], arm) for case in cases for arm in [*ARMS, *(case["Variants"] or [])]}
    if set(records) != expected:
        raise ValueError(f"Frozen panel differs from observed runs: {expected ^ records.keys()}")
    by_group = defaultdict(list)
    by_need = defaultdict(list)
    by_pair = defaultdict(dict)
    for case in cases:
        by_group[case["Group"]].append(case)
        ideal = case["State"]["Ideal"] or []
        by_need["+".join(ACTIONS[action] for action in ideal) or "unreachable"].append(case)
        if case["Pair"] and case["Side"]:
            by_pair[case["Pair"]][case["Side"]] = case
    report = {"observations": len(records), "cases": len(cases), "groups": {}, "paired": {},
              "controlled": {}, "cycle": {}, "pulse": {arm: dict(m) for arm, m in pulse.items()}}
    report["physical_requirements"] = {
        kind: {
            "eligible_cases": sum(bool(c["State"]["NativeFeasible"]) for c in subset),
            **{arm: per_arm_stats(records[c["ID"], arm] for c in subset) for arm in ARMS},
        }
        for kind, subset in by_need.items()
    }
    for group, subset in by_group.items():
        report["groups"][group] = {
            **{arm: per_arm_stats(records[c["ID"], arm] for c in subset) for arm in ARMS},
            "eligible_cases": sum(bool(c["State"]["NativeFeasible"]) for c in subset),
            "B_minus_C": counts(compare(records[c["ID"], "B"], records[c["ID"], "C"]) for c in subset),
        }
    for pair in by_pair.values():
        left, right = pair["L"], pair["R"]
        if left["Group"] != right["Group"]:
            raise ValueError("unexpected mismatch in frozen pair")
        entry = report["paired"].setdefault(left["Group"], {arm: {"trials": [], "double_correct": 0} for arm in ARMS})
        for arm in ARMS:
            x, y = records[left["ID"], arm], records[right["ID"], arm]
            diff = compare(x, y)
            diff["numeric_stream"] = x["Input"]["sequence"] != y["Input"]["sequence"]
            diff["feature_activity"] = distance(
                {key: x["CompActivity"][key] for key in code(x)},
                {key: y["CompActivity"][key] for key in code(y)}) > TOL
            diff["coordinate_activity"] = changed_values(coordinates(x), coordinates(y))
            entry[arm]["trials"].append(diff)
            entry[arm]["double_correct"] += bool(x["Minimum"] and y["Minimum"] and diff["choice"])
    for group in report["paired"].values():
        for arm, entry in group.items():
            trials = entry.pop("trials")
            entry.update(total=len(trials), changed=counts(trials))

    for arm in sorted({mode for _, mode in records} - set(ARMS)):
        matched = [(records[cid, "B" if arm != "legacy-before-perception" else "A"], row)
                   for (cid, mode), row in records.items() if mode == arm]
        report["controlled"][arm] = {
            "n": len(matched),
            "changed": counts(compare(x, y) for x, y in matched if not y.get("Error")),
            "statuses": dict(Counter((y["Composition"] or {}).get("status", y.get("Error", "")) for _, y in matched)),
            "scalar_values": sorted({round(resolution(y).get("value", 0), 12) for _, y in matched if not y.get("Error")}),
            "sequence_equals_actual_time": sum(y["ContinuationSequence"] == y["At"] for _, y in matched),
            "scene_equals_actual_time": sum(y["ContinuationScene"] == y["At"] for _, y in matched),
            "refused_without_cognition": sum(y["PresentedRevision"] == y["DecisionRevision"] for _, y in matched),
        }

    for arm in ARMS:
        observations = [row for (_, a), row in records.items() if a == arm]
        report["cycle"][arm] = {
            "all": per_arm_stats(observations),
            "status": dict(Counter(row["Composition"]["status"] for row in observations)),
            "activation_current_read": sum(row["NativeComposition"] is not None and
                                           row["NativeComposition"]["status"] != "missing-scene" for row in observations),
            "accepted": sum(row["Composition"].get("accepted", False) for row in observations),
            "source_time_equals_actual": sum(row["ContinuationSequence"] == row["At"] == row["ContinuationScene"] for row in observations),
            "active_coordinate_trials": sum(bool(row["Injected"]) for row in observations),
            "feature_cells_at_numeric_endpoint": sum(
                row["CompActivity"][node] in (0, 1) for row in observations for node in code(row)),
            "feature_cells_total": sum(len(code(row)) for row in observations),
            "feature_formula_max_error": max((
                abs(row["CompActivity"][node] - .5 * (1 + math.tanh(value)))
                for row in observations for node, value in code(row).items()), default=0),
            "feature_schema_match": all(set(map(int, code(row))) == set(inventory["metric_features"]) for row in observations),
            "bank_schema_match": all(set(map(int, row["CompActivity"])) - set(map(int, code(row))) ==
                                     set(inventory["coordinate_activity_nodes"]) for row in observations),
            "max_code": max((abs(z) for row in observations for z in code(row).values()), default=0),
            "median_ms_untraced": {
                ns: median(row[ns] for row in observations
                           if row["NativeAdvances"] == 0) / 1e6
                for ns in ("PerceptionNS", "ReadNS", "ActivityNS", "ProcessNS", "AssessmentNS", "SupportNS", "PhysicalNS")
            },
        }
    report["B_minus_A"] = counts(compare(records[cid, "B"], records[cid, "A"]) for cid in frozen)
    report["B_minus_C"] = counts(compare(records[cid, "B"], records[cid, "C"]) for cid in frozen)
    report["A_minus_C"] = counts(compare(records[cid, "A"], records[cid, "C"]) for cid in frozen)
    report["degeneration"] = {}
    for arm in ARMS:
        correct_seen = [row for row in by_group.get("seen", []) if records[row["ID"], arm]["Minimum"]]
        report["degeneration"][arm] = {
            "otherwise_correct": len(correct_seen),
            "still_correct": {pos: sum(records[f"{row['Pair']}-{pos}", arm]["Minimum"] for row in correct_seen)
                              for pos in ("front", "middle", "end")},
        }
    report["max_deltas_B_C"] = {
        "activity": max(distance(records[id_, "B"]["Activation"], records[id_, "C"]["Activation"]) for id_ in frozen),
        "forecast": max(distance(records[id_, "B"]["Forecast"]["prediction"], records[id_, "C"]["Forecast"]["prediction"]) for id_ in frozen),
        "score": max((abs(b - c) for id_ in frozen
                      for b, c in zip(records[id_, "B"]["Scores"] or [], records[id_, "C"]["Scores"] or [])),
                     default=0),
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shards", type=int, default=3)
    args = parser.parse_args()
    base = args.experiment
    final = {}
    for brain in ("raw", "edge"):
        folder = base / "outputs" / f"{brain}-v2"
        check = json_at(base / "outputs" / brain / "inventory.json")
        check["port_ids"] = json_at(base / "checkpoints" / brain / "ports.json")
        final[brain] = {}
        for cohort in ("parent", "observed-action"):
            final[brain][cohort] = summarize_panel(folder, cohort, args.shards, check)
    args.output.write_text(json.dumps(final, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

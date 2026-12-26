#!/usr/bin/env python3
"""Condense measured results and keep pending comparisons absent."""
import argparse
import collections
import json
from pathlib import Path
from statistics import median

from audit_archive import inventory, read


def question_score(rows):
    relevant = released = required = multiple = 0
    types = set()
    for row in rows:
        expected = set(row.get("Expected") or ())
        entity = row.get("Scene", row.get("Observed", {})).get("Entity")
        questions = row["Questions"] or ()
        matches = [
            q["Relation"] for q in questions
            if q["Entity"] == entity and q["Relation"] in expected
        ]
        required += len(expected)
        released += len(questions)
        relevant += len(set(matches))
        multiple += len(set(matches)) >= 2
        types.update(matches)
    forecasts = [row.get("Assessment") or {} for row in rows]
    return {
        "rows": len(rows), "correct": relevant, "required": required,
        "released": released, "multiple": multiple, "types": len(types),
        "forecast_above_receipt_threshold": sum(
            bool(a.get("node_ids")) and a.get("confidence", 0) > .5 for a in forecasts
        ),
    }


def instrument_score(arm, parents, path):
    snapshots = read(path / "final.json")
    original = parents["brain"]
    old_units = {node["id"] for node in original["neural_units"]}
    old_patterns = {pattern["id"] for pattern in original["temporal_patterns"]}
    traces = [json.loads(line) for line in (path / "education.jsonl").read_text().splitlines()]
    counts = collections.Counter()
    controls = {}
    for row in traces:
        counts["bound_outcomes"] += row["feedback_attached"]
        counts["new_receipt_patterns"] += len(row["new_bindings"])
        counts["receipt_eligible"] += row["readable_receipt"]
    for label, result in read(path / "panels.json").items():
        panel = result["panel"]
        case_results = collections.defaultdict(list)
        for row in panel:
            case_results[row["ID"].split("/")[1]].append(row["Predicted"])
        controls[label] = {
            "correct": sum(row["Predicted"] == row["Expected"] for row in panel),
            "total": len(panel),
            "cut": result["patterns_cut"],
            "outputs": case_results,
            "input_old_units": len({node for row in panel for node in row["Cue"]} & old_units),
            "active_old_units": len({int(node) for row in panel for node in row["Activations"]} & old_units),
            "selected_old_units": len({node for row in panel for node in row["Output"] or ()} & old_units),
            "median_ms": median(row["LatencyNS"] for row in panel) / 1e6,
        }
    observations = {
        int(pattern)
        for row in traces
        for pattern in (row.get("forecast") or {}).get("pattern_credit", {})
    }
    return {
        "arm": arm, "checkpoint": read(path / "inventory.json"), "growth": inventory(parents, snapshots),
        "episodes": len(traces), "receipts": counts, "historical_patterns_matched": len(observations & old_patterns),
        "panel": controls, "replay": read(path / "replay.json"),
    }


def numerical_score(path):
    measures = read(path / "retention.json")
    cap = measures["capability"]
    a, e1 = measures["ae"]["ad"], measures["ae"]["e1"]
    historical = read(path / "one-cycle.json")
    return {
        "numeric_and_meter": cap["numeric_and_meter"],
        "phase3_single_composition": cap["phase3_single_composition"],
        "historical_composition": cap["historical_composition"],
        "phase3_single_selection": {key: cap["phase3_single_selection"][key] for key in ("Correct", "Total")},
        "historical_selection": {key: cap["historical_selection"][key] for key in ("Correct", "Total")},
        "structural": {key: v for key, v in cap["structural"].items() if key == "native"},
        "heat_compensation": measures["heat_compensation"],
        "credit_selection": {key: measures["credit_selection"][key] for key in ("Correct", "Total")},
        "C": a["C"]["Accuracy"],
        "E1": {key: value for key, value in e1.items() if isinstance(value, (int, float, bool))},
        "one_cycle_rows": len(historical),
        "reader_rows": len(read(path / "readers.json")),
    }


def summarize(root, brain):
    work = root / "work" / brain
    start = read(work / "parent.json")
    result = {
        "scoped_relay": {arm: instrument_score(arm, start, work / "results-v2" / arm) for arm in "ABCDE"},
        "differentiation": {},
        "historical_numerical": {},
        "question_retention": {},
    }
    for phase, path in [
        ("baseline", root / "evidence" / brain / "historical-baseline" / "retention" / "baseline"),
        *((name, work / "numeric-retention" / "retention" / name) for name in ("immediate", "context", "delayed")),
    ]:
        if (path / "retention.json").exists():
            result["historical_numerical"][phase] = numerical_score(path)
        difference = work / "differentiation" / phase / "historical-000.json"
        if difference.exists():
            observed = read(difference)
            result["differentiation"][phase] = {
                "combinations": observed["combinations"]["new-combination"]["Correct"],
                "goal_pairs_correct": observed["goal_pairs_correct"],
            }
    for name, path in (
        ("baseline", root / "evidence" / brain / "E"),
        ("immediate", work / "question-retention-held"),
        ("context", work / "question-retention"),
        ("24h", work / "question-retention"),
    ):
        suffix = "" if name in ("baseline", "immediate") else f"retained-{name}"
        phase1 = path / (f"retained-phase-one-{name}.json" if suffix else "phase-one-held.json")
        phase2 = path / (f"{suffix}.json" if suffix else "held.json")
        if phase1.exists() and phase2.exists():
            result["question_retention"][name] = {
                "phase1": question_score(read(phase1)), "phase2": question_score(read(phase2)),
            }
    result["feedback_only"] = {}
    for name, control in read(work / "second" / "feedback-only-controls.json").items():
        result["feedback_only"][name] = {
            "receipt_count": sum(row["feedback_attached"] for row in control["exposures"]),
            "probes": {
                label: {
                    "prediction": row["probe"]["Predicted"], "confidence": row["probe"]["Assessment"]["confidence"],
                    "removed_refs": row["removed_refs"],
                }
                for label, row in control["results"].items()
            },
        }
    result["inquiry_pilot"] = {}
    for arm in ("detached", "bound"):
        path = work / "inquiry-pilot" / arm / "interactions.json"
        if path.exists():
            rows = read(path)
            result["inquiry_pilot"][arm] = {
                "episodes": len(rows), "answers": sum(len(row["answers"] or ()) for row in rows),
                "receipts": sum(row["feedback_bound"] for row in rows),
                "recalled": sum(row["recalled"] for row in rows), "repeated": sum(row["repeated"] for row in rows),
                "followup_correct": sum(
                    len({q["Relation"] for q in row["immediate_followup"] or ()} & set(row["followup_reference"] or ()))
                    for row in rows
                ),
            }
    path = work / "interference" / "goal-interference.json"
    if path.exists():
        result["interference"] = {
            name: {"correct_pairs": row["pairs_correct"], "patterns_cut": row["patterns_cut"],
                   "patterns_restored": row.get("patterns_restored")}
            for name, row in read(path).items()
        }
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("recovered", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = {brain: summarize(args.recovered, brain) for brain in ("raw", "edge")}
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

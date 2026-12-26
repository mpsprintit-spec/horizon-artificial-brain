"""Compute study decisions from archived per-case traces."""
import argparse
import json
import statistics
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def score(rows, tolerance):
    released = [case for case in rows if case["Predicted"] is not None]
    errors = [abs(case["Predicted"] - case["Expected"]) for case in released]
    return {
        "n": len(rows), "released": len(released),
        "correct": sum(error <= tolerance for error in errors),
        "mae_on_releases": statistics.mean(errors) if errors else None,
        "unknown_probability_mean": statistics.mean(case["Unknown"] for case in rows),
        "median_inference_us": statistics.median(case["LatencyNS"] for case in rows) / 1000,
        "mean_inference_allocated_bytes": statistics.mean(case["AllocatedBytes"] for case in rows),
        "microsteps": sorted({case.get("Microsteps", 0) for case in rows}),
        "external_cycles": sorted({case["CognitiveCycles"] for case in rows}),
        "revision_delta": sorted({case["RevisionDelta"] for case in rows}),
        "pattern_witnesses": sorted({case.get("AssociationWitnesses", 0) for case in rows}),
        "v6_candidate_readouts": sorted({case["V6ReadCalls"] for case in rows}),
    }


def response(rows, before, tolerance, causal):
    matched = 0
    released = 0
    for i, case in enumerate(rows):
        anchor = before[i % len(before)]
        if case["Predicted"] is None or anchor["Predicted"] is None:
            continue
        released += 1
        actual = case["Expected"] - anchor["Expected"]
        predicted = case["Predicted"] - anchor["Predicted"]
        if causal:
            if abs(actual) > tolerance and actual * predicted > 0 and abs(actual-predicted) <= tolerance:
                matched += 1
        elif abs(predicted) <= tolerance:
            matched += 1
    return {"n": len(rows), "released_pairs": released, "correct": matched}


def brain_summary(root, protocol):
    tol = protocol["tolerance"]
    arms = {}
    panel = {}
    held_groups = set(protocol["held_main_groups"])
    for path in sorted(root.glob("evaluation-*.json")):
        label = path.stem.removeprefix("evaluation-")
        rows = read(path)
        panel[label] = rows
        arms[label] = {"held": score([case for case in rows if case["Group"] in held_groups], tol)}
        for group in sorted({case["Group"] for case in rows}):
            arms[label][group] = score([case for case in rows if case["Group"] == group], tol)

    positives = root / "E" / "held.json"
    if positives.is_file():
        rows = read(positives)
        arms["E"] = {"held": score([case for case in rows if case["Group"] in held_groups], tol)}
        arms["E"]["closed-valve"] = score([case for case in rows if case["Group"] == "closed-valve"], tol)
        del arms["E"]["held"]["unknown_probability_mean"]
        del arms["E"]["closed-valve"]["unknown_probability_mean"]

    native = panel["C"]
    anchors = [case for case in native if case["Group"] == "seen"]
    nuisance = response([case for case in native if case["Group"] == "nuisance"], anchors, tol, False)
    causal = response([case for case in native if case["Group"] == "causal"], anchors, tol, True)
    baseline = max(arms[label]["held"]["correct"] for label in ("A", "B", "D"))
    held = arms["C"]["held"]
    f_cut = arms["F-all"]["held"]["correct"]
    decisions = {
        "A": held["correct"] >= protocol["minimum_held_accuracy"] * held["n"]
        and held["correct"] - baseline >= protocol["minimum_accuracy_advantage"] * held["n"]
        and held["correct"] - f_cut >= protocol["minimum_ablation_drop"] * held["n"],
        "B": nuisance["correct"] >= protocol["minimum_meter_invariance"] * nuisance["n"]
        and causal["correct"] >= protocol["minimum_relevant_response"] * causal["n"],
        "C": False,
        "D": False,
    }
    return {"score_groups": arms, "paired_sensor_interventions": {"G": nuisance, "H": causal},
            "targets_met": decisions,
            "adaptation": {
                key: score(rows, tol) for key, rows in read(root / "reversal" / "results.json").items()
                if isinstance(rows, list)
            }}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("evidence", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    protocol = read(Path(__file__).with_name("protocol.json"))
    summary = {brain: brain_summary(args.evidence / brain, protocol) for brain in ("raw", "edge")}
    summary["shared_lineage"] = True
    args.output.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()

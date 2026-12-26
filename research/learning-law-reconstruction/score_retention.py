"""Recompute historical panel scores from runs on individual checkpoints."""
import argparse
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def tally(condition, rows):
    return [sum(condition(row) for row in rows), len(rows)]


def panel(directory):
    base = directory / "retention/baseline"
    if not (base / "retention.json").is_file():
        return None
    result = load(base / "retention.json")
    capability = result["capability"]
    numeric = capability["numeric_and_meter"]
    ae = result["ae"]
    cycles = load(base / "integrated.json")
    policy_c = len(ae["ad"]["C"]["Probes"])
    policy_e1 = len(ae["e1"]["Probes"])
    return {
        "thermal_1_2": [[score, 64] for score in numeric["thermal"]],
        "fluid_1": [numeric["fluid-1"], 96],
        "fluid_2": [numeric["fluid-2"], 96],
        "composition": [capability["phase3_single_composition"]["Correct"], 96],
        "historical_composition": [capability["historical_composition"]["Correct"], 64],
        "heat_compensation": [result["heat_compensation"]["Correct"], result["heat_compensation"]["Total"]],
        "utility_selection": [result["credit_selection"]["Correct"], result["credit_selection"]["Total"]],
        "historical_selection": [capability["historical_selection"]["Correct"], 64],
        "structural": [capability["structural"]["native"]["Correct"], 48],
        "numeric_readers": tally(lambda row: row["supported"], load(base / "readers.json")),
        "L1": tally(lambda row: row["matchingRoute"], cycles),
        "STOP": tally(lambda row: row["result"]["Why"] == "learned-stop", cycles),
        "L1_final": tally(lambda row: row["result"]["Why"] == "learned-stop" and abs(row["result"]["Last"] - row["target"]) <= .025, cycles),
        "one_cycle": tally(lambda row: row["Correct"], load(base / "one-cycle.json")),
        "C": [round(ae["ad"]["C"]["Accuracy"] * policy_c), policy_c],
        "E1": [round(ae["e1"]["Accuracy"] * policy_e1), policy_e1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    summary = {}
    for branch in ("retention", "retention-stage2", "retention-scoped"):
        root = args.evidence / branch
        summary[branch] = {directory.name: score for directory in sorted(root.glob("*")) if (score := panel(directory))}
    summary["goals"] = {
        path.parent.name: [value["both_correct"], value["pairs"]]
        for path in sorted((args.evidence / "goal").glob("*/goal.json"))
        if (value := load(path))
    }
    args.output.write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()

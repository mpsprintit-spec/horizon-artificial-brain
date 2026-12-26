"""Read archived transactions and score detached experiment results."""
import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def legacy(parent_path, final_path, wal):
    parent = read(parent_path)["brain"]
    final = read(final_path)["brain"]
    old = {unit["id"] for unit in parent["neural_units"]}
    new = {unit["id"] for unit in final["neural_units"]} - old
    edges = lambda graph: {(s["source_id"], s["target_id"]) for s in graph["synapses"] if not s["inhibitory"]}
    edge_delta = edges(final) - edges(parent)
    counter = Counter()
    all_sources, learned_sources, calculated_edges = set(), set(), set()
    for row in lines(wal):
        if row["type"] != "learn":
            continue
        counter["learn"] += 1
        exp = row["experience"]
        counter["context"] += bool(exp.get("neural_context"))
        counter["data"] += bool(exp.get("neural_data"))
        sequence = [sorted(set(frame)) for frame in exp["neural_sequence"]]
        for i, frame in enumerate(sequence[1:], 1):
            previous = sequence[i - 1]
            all_sources.update(previous)
            learned_sources.add(previous[0])
            targets = frame if i == len(sequence) - 1 else frame[:1]
            calculated_edges.update((previous[0], target) for target in targets)
    return dict(counter, sources_exposed=len(all_sources), positive_sources=len(learned_sources),
                neurons_added=len(new), new_pairwise_edges=len(edge_delta),
                direct_learn_edges=len(calculated_edges & edge_delta),
                donor_new_edges=sum((s in old) != (t in old) for s, t in edge_delta))


def bench(path):
    if not path.exists():
        return None
    records = [tuple(map(int, match)) for match in re.findall(
        r"^BenchmarkHorizonReconstructionLearn.*?\s+\d+\s+(\d+) ns/op\s+(\d+) B/op\s+(\d+) allocs/op",
        path.read_text(), re.M)]
    if not records:
        return None
    return dict(zip(("ns_per_op", "bytes_per_op", "allocations_per_op"), map(statistics.median, zip(*records))))


def experiment(path):
    record = read(path / "results.json")
    labels = {tuple(sorted(v)): key for key, v in record["labels"].items()}
    def stage(data):
        return {name: {"winner": labels.get(tuple(sorted((value or {}).get("node_ids") or []))),
                       "confidence": (value or {}).get("confidence")}
                for name, value in data.items() if not name.endswith("-forecast")}
    delta = record["delta_final"]
    causal = record["causal"]
    return {
        "nodes": len(delta["nodes"] or []), "edges": len(delta["new_edges"] or []),
        "source_cells": len({row["Source"] for row in delta["new_edges"] or []}),
        "bridges": len(delta["historical_crossings"] or []),
        "received": record["receipt"]["received"],
        "historical_witnesses": record["receipt"]["pending"].get("group", {}).get("patterns", []),
        "formation_control": {key: len(causal[key + "_delta"]["historical_crossings"] or [])
                              for key in ("intact", "cut", "unbound")},
        "before_correction": stage(record["before_correction"]),
        "after_correction": stage(record["after_correction"]),
        "benchmark_median": bench(path / "benchmark.log"),
        "replay": record["replay"],
    }


def inquiry(path, kind):
    if not path.exists():
        return None
    needed = correct = outputs = 0
    for row in read(path):
        scene = row["Observed"] if kind == "one" else row["Scene"]
        expected = {(relation, scene["Entity"]) for relation in row["Expected"]}
        selected = {(item["Relation"], item["Entity"]) for item in (row["Questions"] or [])}
        needed += len(expected)
        correct += len(expected & selected)
        outputs += len(selected)
    return {"correct": correct, "needs": needed, "outputs": outputs}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("parent", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm-d", type=Path)
    args = parser.parse_args()
    summary = {}
    for brain in ("raw", "edge"):
        parent = args.parent / "history" / brain / "results-v2" / "D" / "final.json"
        run = args.runs / brain
        base = args.parent / "work" / brain
        summary[brain] = {
            "legacy": {arm: legacy(parent, base / arm / "stage-200.json", base / arm / "education.wal")
                       for arm in "DE"},
            "arms": {arm: experiment((args.arm_d / brain if arm == "D" and args.arm_d else run) / arm)
                     for arm in "ABCDE"
                     if (((args.arm_d / brain if arm == "D" and args.arm_d else run) / arm / "results.json").is_file())},
            "same_checkpoint": {},
        }
        for stage in ("before", "immediate", "context", "delayed"):
            path = run / "same-checkpoint" / stage
            if (path / "goal.json").is_file():
                summary[brain]["same_checkpoint"][stage] = {
                    "goal_switch": read(path / "goal.json")["both_correct"],
                    **{f"inquiry_{key}": inquiry(path / f"inquiry-{key}.json", key) for key in ("one", "two")},
                }
        ablation = run / "diagnostic" / "bridge-ablation.json"
        if ablation.is_file():
            summary[brain]["bridge_ablation"] = {
                name: value["measured_population_prediction_mean"] for name, value in read(ablation).items()
            }
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()

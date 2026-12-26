"""Report topology and numerical weight changes in replayable checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path


def load(path):
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), json.loads(data)


def weights(brain):
    return {(s["source_id"], s["target_id"], s.get("inhibitory", False)):
            s["dynamic"].get("weight", 0) for s in brain["synapses"]}


def weight_summary(base, final):
    old, new = weights(base), weights(final)
    common = old.keys() & new.keys()
    deltas = [abs(new[key] - old[key]) for key in common]
    return {
        "old_weights_changed_bitwise": sum(delta > 0 for delta in deltas),
        "old_weights_changed_above_1e-9": sum(delta > 1e-9 for delta in deltas),
        "largest_old_weight_delta": max(deltas, default=0),
        "added_synapses": len(new.keys() - old.keys()),
        "removed_synapses": len(old.keys() - new.keys()),
    }


def novel_query(brain):
    address = [-.875, 49157/65536, 0, .25, 0, 0, .1/3600, -.625]
    candidates = [item for item in brain["populations"]
                  if item.get("prototype", [])[:8] == address]
    query_populations = {tuple(unit["node_id"] for unit in item["units"]) for item in candidates}
    return {
        "population_count": len(query_populations),
        "trained_head_count": sum(tuple(head["query"]) in query_populations
                                  for head in brain["n_resolution"]["heads"]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base_hash, base = load(args.parent)
    final_hash, final = load(args.candidate)
    ancestor, candidate = base["brain"], final["brain"]
    report = {
        "checkpoint_sha256": [base_hash, final_hash],
        "sequence": [base["sequence"], final["sequence"]],
        "weights": weight_summary(ancestor, candidate),
        "same_v6_state": ancestor["n_resolution"] == candidate["n_resolution"],
        "same_native_control_state": ancestor["native_control"] == candidate["native_control"],
        "explicit_query_before": novel_query(ancestor),
        "explicit_query_after": novel_query(candidate),
        "last_sensor_trace_count": len(candidate.get("experience_traces") or []),
        "last_sensory_populations": [len(ancestor["populations"]), len(candidate["populations"])],
        "same_pattern_book": ancestor["temporal_patterns"] == candidate["temporal_patterns"],
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

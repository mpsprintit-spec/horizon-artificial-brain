#!/usr/bin/env python3
"""Inventory persisted populations and routes before interpreting live DCCT pulses."""

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def members(population):
    return {row["node_id"] for row in population["units"]}


def reachability(starts, goals, edges):
    graph = defaultdict(set)
    for edge in edges:
        graph[edge["source_id"]].add(edge["target_id"])
    queue = deque((address, 0) for address in sorted(starts))
    distances = dict.fromkeys(starts, 0)
    while queue:
        address, distance = queue.popleft()
        for neighbor in graph[address]:
            if neighbor not in distances:
                distances[neighbor] = distance + 1
                queue.append((neighbor, distance + 1))
    return {str(address): distances.get(address) for address in sorted(goals)}


def inventory(path, ports_path):
    checkpoint = json.loads(path.read_bytes())
    ports = json.loads(ports_path.read_bytes())
    state = checkpoint["brain"]
    n = state["n_resolution"]
    features = {x["node"] for x in n["features"]}
    continuation = checkpoint["composition"]
    query = next(members(p) for p in state["populations"]
                 if p.get("projection_scope", {}).get("field") == "written-neural-v2"
                 and p["prototype"] == continuation["words"][0])
    banks = {round(p["prototype"][0] * 64): members(p) for p in state["populations"]
             if p.get("projection_scope", {}).get("field") == "synaptic-composition-v1"}
    emitted = set().union(*(banks[i] for i in range(12, 18)))
    actions = {key: set(ports[key]) for key in ("Stop", "Order", "Distance", "Both")}
    action_nodes = set.union(*actions.values())
    selectors = {tuple(sorted(v)): key for key, v in actions.items()}
    control = state["native_control"]
    reserved = {control["bias"], *control["features"], *(x for row in control["outputs"] for x in row)}
    assert len(banks) == 28 and all(len(part) == 4 for part in banks.values())
    assert len(emitted) == 24 and not emitted & features
    assert any(query == set(head["query"]) for head in n["heads"])

    types = Counter()
    example = defaultdict(list)
    for row in state["temporal_patterns"]:
        trace = row.get("ordered_observation")
        if not trace or len(trace["stimulus"]) < 2:
            continue
        destination = selectors.get(tuple(sorted(trace["stimulus"][-1])))
        if destination is None:
            continue
        types[destination] += 1
        prefix = trace["stimulus"][:-1] + trace.get("context", []) + trace.get("data", [])
        for label, sources in (("feature", features), ("coordinate_bank", emitted), ("continuation_query", query)):
            if sources.intersection(x for frame in prefix for x in frame):
                example[label].append(row["id"])

    edges = state["synapses"]
    propagation = [s for s in edges
                   if s["weight"] > 0 and s["confidence"] > 0
                   and s["source_id"] not in reserved and s["target_id"] not in reserved]
    excitatory = [s for s in propagation if not s["inhibitory"]]
    data_origins = {v for pair in ports["Bits"] for v in pair}
    data_origins.update(v for register in ports["Demand"] for frame in register for v in frame)
    fields = {
        "feature": features,
        "coordinate_bank": emitted,
        "continuation_query": query,
        "sensor": data_origins,
        "ordering": actions["Order"],
        "distance": actions["Distance"],
    }
    routes = {}
    for label, starts in fields.items():
        relevant = [s for s in edges if s["source_id"] in starts and s["target_id"] in action_nodes]
        conducted = [s for s in propagation if s["source_id"] in starts and s["target_id"] in action_nodes]
        routes[label] = {
            "static_graph": reachability(starts, action_nodes - starts, excitatory),
            "parameter_edges_by_action": {
                key: sum(s["target_id"] in nodes and s["dynamic"]["weight"] > 0 for s in relevant)
                for key, nodes in actions.items()
            },
            "conducting_edges_by_action": {
                key: sum(s["target_id"] in nodes for s in conducted) for key, nodes in actions.items()
            },
            "parameter_edges": relevant,
        }

    return {
        "checkpoint_sha256": file_digest(path), "sequence": checkpoint["sequence"],
        "checkpoint_time": checkpoint["timestamp"], "last_observation_at": checkpoint["last_observation_at"],
        "identity": checkpoint["brain_identity"], "composition_config": continuation["config"],
        "old_sequence_observed_at": continuation["sequence_observed_at"],
        "old_sequence_source": continuation["sequence_source"], "old_input_frames": len(continuation["sequence"]),
        "old_query": sorted(query), "neurons": len(state["neural_units"]), "synapses": len(edges),
        "ordered_pattern_total": len(state["temporal_patterns"]), "experience_traces": len(state["experience_traces"] or []),
        "metric_features": sorted(features), "coordinate_activity_nodes": sorted(emitted),
        "output_coord_populations": {i: sorted(banks[i]) for i in range(12, 18)},
        "heads": n["heads"], "sources": len(n["sources"]), "native_reserved_overlap": sorted(reserved & (features | emitted)),
        "routes": routes, "action_rows_by_output": types, "action_prefixes_with_readout_ids": example,
        "initial_internal_state": checkpoint["activation"]["internal_state"],
        "initial_internal_confidence": checkpoint["activation"]["internal_confidence"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("ports", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(inventory(args.checkpoint, args.ports), indent=2) + "\n")

#!/usr/bin/env python3
"""Audit the recovered Phase II start, trained Brain and held traces."""
import argparse
import collections
import datetime
import json
from pathlib import Path


def read(path):
    with path.open() as stream:
        return json.load(stream)


def timestamp(value):
    return datetime.datetime.fromisoformat(value.replace("Z", "+00:00"))


def scope_inventory(state):
    scope_counts = collections.Counter()
    for population in state["brain"]["populations"]:
        scope = population.get("projection_scope")
        key = (scope["modality"], scope["field"], scope["temporal_scale_ns"]) if scope else ("", "", 0)
        scope_counts[key] += 1
    return [
        {"modality": modality, "field": field, "temporal_scale_ns": scale, "populations": count}
        for (modality, field, scale), count in sorted(scope_counts.items())
    ]


def inventory(start, trained):
    parent = start["brain"]
    final = trained["brain"]
    old_units = {row["id"] for row in parent["neural_units"]}
    old_patterns = {row["id"] for row in parent["temporal_patterns"]}
    def synapse_key(row):
        return row["source_id"], row["target_id"], row.get("kind"), row["inhibitory"]
    old_synapses = {synapse_key(row): row for row in parent["synapses"]}
    final_synapses = {synapse_key(row): row for row in final["synapses"]}
    created = collections.Counter()
    changed = collections.Counter()
    for key, synapse in final_synapses.items():
        direction = "-".join("old" if endpoint in old_units else "new" for endpoint in key[:2])
        if key not in old_synapses:
            created[direction] += 1
        elif synapse["dynamic"]["weight"] != old_synapses[key]["dynamic"]["weight"]:
            changed[direction] += 1
    return {
        "units": len(final["neural_units"]), "new_units": len({row["id"] for row in final["neural_units"]} - old_units),
        "patterns": len(final["temporal_patterns"]), "new_patterns": len({row["id"] for row in final["temporal_patterns"]} - old_patterns),
        "synapses": len(final_synapses), "new_synapses": dict(created), "changed_weights": dict(changed),
        "removed_synapses": len(old_synapses.keys() - final_synapses.keys()),
    }


def audit(parent, trained, panel):
    old_units = {row["id"] for row in parent["brain"]["neural_units"]}
    old_patterns = {row["id"] for row in parent["brain"]["temporal_patterns"]}
    fields = [field for row in panel for field in row["Bindings"]]
    inputs = {node for field in fields for node in field["population"]}
    selected = {node for row in panel for node in row["Selected"] or []}
    forecast = {int(pattern) for row in panel for pattern in row["Forecast"] or {}}
    scene = parent["composition"]["scene"]
    return {
        "parent_sequence": parent["sequence"], "educated_sequence": trained["sequence"],
        "parent_units": len(old_units), "parent_patterns": len(old_patterns),
        "panel_rows": len(panel), "field_reads": len(fields), "input_unique": len(inputs),
        "old_input_ids": sorted(inputs & old_units), "old_selected_ids": sorted(selected & old_units),
        "old_forecast_pattern_ids": sorted(forecast & old_patterns),
        "composition_pointer_count": sum(row["CompositionReads"] for row in panel),
        "parent_scene_age_seconds": (timestamp(parent["timestamp"]) - timestamp(scene["observed_at"])).total_seconds(),
        "scene_limit_ns": parent["composition"]["config"]["max_scene_age_ns"],
        "scene_unchanged_after_education": scene == trained["composition"]["scene"],
        "parent_scopes": scope_inventory(parent), "educated_scopes": scope_inventory(trained),
        "education_inventory": inventory(parent, trained),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recovered", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = {}
    for label in ("raw", "edge"):
        base = args.recovered / "work" / label
        result[label] = audit(
            read(base / "parent.json"), read(base / "archive-E.json"),
            read(args.recovered / "evidence" / label / "E" / "held.json"),
        )
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

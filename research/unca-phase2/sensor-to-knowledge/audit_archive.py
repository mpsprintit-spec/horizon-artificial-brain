"""Audit archived operational experience and neural relationship inventories."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile


def load(path):
    return json.loads(path.read_text())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def group(index, key):
    return {k: row for row in index for k in [row[key]]}


def frame_key(frame):
    return tuple(sorted(frame))


def action_ports(ports):
    return {frame_key(ports[action]): action for action in ("Stop", "Order", "Distance", "Both")}


def frames_nodes(frames):
    return {node for frame in frames or [] for node in frame}


def inventory(path, ports):
    actions = action_ports(ports)
    state = load(path)["brain"]
    rows = state["temporal_patterns"]
    active = {n for p in actions for n in p}
    sensor = set(sum(ports["Bits"], []))
    hardware = {node for channel in ports["Demand"] for reading in channel for node in reading[1:]}
    local = {x for nodes in ports["Local"] for x in nodes}
    cue = set(ports["Cue"][1:])
    exact = defaultdict(set)
    learned_rows = []
    composition = []
    other_data = []
    for row in rows:
        obs = row.get("ordered_observation") or {}
        stimulus = obs.get("stimulus") or []
        if len(stimulus) < 2:
            continue
        out = frame_key(stimulus[-1])
        ante = {name: obs.get(name, []) for name in ("context", "data")}
        ante["stimulus"] = stimulus[:-1]
        memberships = {name: sorted(frames_nodes(stream) & (sensor | hardware | local | cue))
                       for name, stream in ante.items()}
        if any(memberships.values()):
            other_data.append({"id": row["id"], "outcome": out, "sensor_membership": memberships})
        if out in actions:
            action = actions[out]
            exact[canonical(ante)].add(action)
            learned_rows.append({"action": action, "sensor_membership": memberships, "pattern": row})
        step_actions = [actions.get(frame_key(frame)) for frame in stimulus]
        if "Order" in step_actions and "Distance" in step_actions or "Both" in step_actions:
            composition.append(row)
    synapses = state["synapses"]
    exits = defaultdict(set)
    for edge in synapses:
        if not edge.get("inhibitory") and edge["weight"] > 0 and edge["confidence"] > 0:
            exits[edge["source_id"]].add(edge["target_id"])
    physical = sensor | hardware | local | cue
    direct = [e for e in synapses if e["source_id"] in physical and e["target_id"] in active]
    two_step = {s: sorted({(hop, out) for hop in exits[s] for out in exits[hop] & active})
                for s in sorted(physical)}
    two_step = {n: via for n, via in two_step.items() if via}
    links_readers = [e for e in synapses if (
        e["source_id"] in ports["Order"] and e["target_id"] in ports["Distance"] or
        e["source_id"] in ports["Distance"] and e["target_id"] in ports["Order"]
    )]
    return dict(
        total_patterns=len(rows), action_counts=dict(Counter(r["action"] for r in learned_rows)),
        distinct_antecedents=len(exact), multiple_action_antecedents=sum(len(v) > 1 for v in exact.values()),
        action_rows_with_sensor={name: sum(bool(r["sensor_membership"][name]) for r in learned_rows)
                                 for name in ("context", "data", "stimulus")},
        action_rows_with_data=sum(bool(r["pattern"]["ordered_observation"].get("data")) for r in learned_rows),
        all_rows_with_unique_sensor=other_data, action_rows=learned_rows,
        composition_rows=composition, direct_sensor_edges_to_action=direct,
        positive_two_step_sensor_paths=two_step, direct_reader_links=links_readers,
        transition_traces=len(state.get("experience_traces") or []),
        synapse_count=len(synapses),
    )


def sync_diff(before, after):
    x, y = (load(p)["brain"] for p in (before, after))
    edge_key = lambda e: (e["source_id"], e["target_id"], e["inhibitory"], e.get("kind"))
    ex = {edge_key(e): e for e in x["synapses"]}
    ey = {edge_key(e): e for e in y["synapses"]}
    both = ex.keys() & ey.keys()
    common = [(ex[e], ey[e]) for e in both]
    weights = sum(a["weight"] != b["weight"] for a, b in common)
    confidence = sum(a["confidence"] != b["confidence"] for a, b in common)
    bound = sum((a.get("dynamic") or {}).get("conductance") != (b.get("dynamic") or {}).get("conductance")
                for a, b in common)
    px, py = (group(brain["temporal_patterns"], "id") for brain in (x, y))
    return dict(new_synapses=len(ey.keys()-ex.keys()), removed_synapses=len(ex.keys()-ey.keys()),
                synapses_weight_changed=weights, synapses_confidence_changed=confidence,
                synapses_binding_changed=bound, added_pattern_ids=sorted(py.keys()-px.keys()),
                removed_pattern_ids=sorted(px.keys()-py.keys()),
                changed_pattern_ids=sorted(i for i in px.keys() & py.keys() if px[i] != py[i]))


def count_experience(counter, row, ports, previous=False):
    actual = row.get("actual")
    if actual is None:
        counter["unrecognized_record_schema"] += 1
        return
    counter["n"] += 1
    choice = actual["Choice"]
    counter[f"choice_{choice}"] += 1
    counter["physical_success"] += bool(actual["Result"]["Within"])
    counter["pending"] += bool(row.get("has_pending"))
    counter["reported_matched"] += bool(row.get("reception_matches"))
    counter["receipt"] += row.get("receipt") is not None
    counter["binding_requested"] += bool(row.get("requested_binding"))
    assess = actual.get("Assessment") or {}
    counter[f"alternatives_{len(assess.get('alternatives') or [])}"] += 1
    counter["actual_read_count"] += len(actual.get("Reads") or [])
    pending = (row.get("pending") or {}).get("output") or []
    seen = assess.get("node_ids") if choice >= 0 else []
    counter["exact_executed_endpoint"] += bool(pending) and pending == seen
    cue = row.get("input") or {}
    obs = cue.get("data") or []
    counter[f"pre_data_frames_{len(obs)}"] += 1
    feedback = row.get("after_encoding") or {}
    counter[f"post_data_frames_{len(feedback.get('data') or [])}"] += 1
    counter["delivery_matches_execution"] += row.get("delivered") == actual
    if len(obs) == 6:
        world = actual["World"]
        sensors = [world["Pair"]["X"]["A"], world["Pair"]["X"]["B"], world["Initial"], world["Goal"]]
        max_errors = []
        for values, frame in zip(sensors, obs):
            b = 0
            for bit, (no, yes) in enumerate(ports["Bits"]):
                if (no in frame) == (yes in frame):
                    break
                if yes in frame:
                    b |= 1 << bit
            else:
                if b >= 32768:
                    b -= 65536
                max_errors.append(abs(b / 1000 - values))
        flags = [ports["Demand"][0][world["Mask"] & 1], ports["Demand"][1][world["Mask"] >> 1]]
        counter["adc_all_decode_to_half_lsb"] += len(max_errors) == 4 and max(max_errors) <= .000500000001
        counter["calibration_flags_roundtrip"] += [frame_key(f) for f in obs[4:]] == [frame_key(f) for f in flags]
    if previous:
        counter["binder_used_pending_identity"] += bool(row.get("requested_binding")) and pending != seen


def wal_history(path, relation_ids, ports, target):
    counts = Counter()
    related = set()
    endpoints = action_ports(ports)
    with gzip.open(target, "wt") as out, path.open() as src:
        for line in src:
            item = json.loads(line)
            counts[item["type"]] += 1
            event = item.get("experience") or {}
            eid = event.get("experience_id")
            sequence = event.get("neural_sequence") or []
            if not (eid in relation_ids or (sequence and frame_key(sequence[-1]) in endpoints)):
                continue
            if eid:
                related.add(eid)
            out.write(line)
    return dict(total=sum(counts.values()), counts=dict(counts), matching_experience_ids=sorted(related),
                relation_evidence_missing_from_wal=sorted(relation_ids-related))


def archive_rows(path, ports):
    expected_hash = "96dcbd15b941c11c587b56627643bd4bc4f725672ed1fb8aca92193474528fd4"
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected_hash
    process = subprocess.Popen(["zstd", "-qdc", "--long=29", str(path)], stdout=subprocess.PIPE)
    summaries = {}
    sinks = ("evidence/authentic-raw/", "evidence/authentic-edge-corrected/", "evidence/boundary-raw/", "evidence/boundary-edge/")
    with process.stdout, tarfile.open(fileobj=process.stdout, mode="r|") as archive:
        for member in archive:
            if member.name.startswith(sinks) and member.name.endswith("/experiences.jsonl"):
                kind = "edge" if "edge" in member.name.split("/")[1] else "raw"
                cnt = Counter()
                with archive.extractfile(member) as stream:
                    for line in stream:
                        count_experience(cnt, json.loads(line), ports[kind], previous=True)
                summaries[member.name] = dict(cnt)
        while process.stdout.read(1 << 20):
            pass
    if process.wait():
        raise RuntimeError("could not decompress the verified parent archive")
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--parent-archive", type=Path)
    parser.add_argument("--parent-only", action="store_true")
    args = parser.parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=True)
    port_sets = {}
    counts = {}
    for kind, setup in (("raw", "authentic-raw-setup"), ("edge", "authentic-edge-setup-corrected")):
        fixture = root / "restored/evidence" / setup
        input_parent = fixture / "grounded.json"
        ports = load(fixture / "ports.json")
        port_sets[kind] = ports
        if args.parent_only:
            continue
        corrected = root / f"baseline/runs/confirmed-{kind}/0/run-0-D/checkpoint-100-after-other-context.json"
        legacy = root / f"restored/evidence/delayed-{kind}/separate/candidate.json"
        start = inventory(input_parent, ports)
        comparisons = {"grounded": start, "a3d7643_D": inventory(corrected, ports),
                       "legacy_bound": inventory(legacy, ports),
                       "grounded_to_a3d7643_D": sync_diff(input_parent, corrected),
                       "grounded_to_legacy_bound": sync_diff(input_parent, legacy)}
        dump(out / f"{kind}-knowledge.json", comparisons)
        episode_counts = {}
        panels = {}
        for path in sorted((root / f"restored/runs/confirmed-{kind}").glob("*/*/experiences.jsonl")):
            run = path.parent.name
            counter = Counter()
            with path.open() as f:
                for line in f:
                    count_experience(counter, json.loads(line), ports)
            assert counter["n"] == 100, run
            episode_counts[run] = dict(counter)
            with path.with_name("measurements.jsonl").open() as f:
                panels[run] = {}
                for line in f:
                    measurement = json.loads(line)
                    if measurement.get("resource"):
                        continue
                    key = (measurement["n"], measurement["phase"], measurement["panel"])
                    rows = measurement["rows"]
                    panels[run][str(key)] = [sum(r["correct"] for r in rows), len(rows)]
        assert len(episode_counts) == 24, kind
        counts[kind] = {"counts": episode_counts, "panels": panels,
                        "total": dict(sum((Counter(x) for x in episode_counts.values()), Counter()))}
        ids = {e["experience_id"] for row in start["action_rows"] for e in row["pattern"].get("evidence") or []
               if e.get("experience_id")}
        counts[kind]["source_wal"] = wal_history(root / "baseline/fixtures/source-81138.wal", ids, ports,
                                                 out / f"{kind}-education-wal.jsonl.gz")
    if not args.parent_only:
        dump(out / "archives-a3d7643.json", counts)
    if args.parent_archive is not None:
        dump(out / "archives-9380220.json", archive_rows(args.parent_archive, port_sets))


if __name__ == "__main__":
    main()

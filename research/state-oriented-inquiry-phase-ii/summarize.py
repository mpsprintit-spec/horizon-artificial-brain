"""Score selected native addresses against the frozen evaluation labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

VARIANTS = ("raw", "edge")
STAGES = (0, 32, 64, 128, 256)

def read(path):
    return json.loads(path.read_text())

def questions(row):
    return {(q["Entity"], q["Relation"]) for q in row["Questions"] or []}

def as_question(q):
    return q["Entity"], q["Relation"]

def divide(a, b):
    return a / b if b else None

def p95(data):
    return sorted(data)[(95 * len(data) - 1) // 100] if data else None

def neural_panel(rows, old=False):
    s = Counter()
    valid_types = Counter()
    emitted_types = Counter()
    form_histogram = Counter()
    latency = []
    for r in rows:
        scene = r["Observed" if old else "Scene"]
        ent = scene["Entity"]
        expected = {(ent, relation) for relation in (r["Expected"] or [])}
        presented = {(ent, item["Relation"]) for item in (scene["Observed"] or [])}
        emitted = questions(r)
        optional = {(ent, 16 + scene["Family"])} if old and scene["Family"] < 8 else set()
        valid = emitted & ((expected | optional) - presented)
        hit = emitted & expected
        s.update({
            "cases": 1, "target_cases": bool(expected), "target_needs": len(expected),
            "hits": len(hit), "all_needs_cases": bool(expected) and hit == expected,
            "valid": len(valid), "emitted": len(emitted), "multi_valid": len(valid) > 1,
            "multi_target_cases": len(expected) > 1,
            "visible_repeat": len(emitted & presented),
            "wrong_entity": sum(e != ent for e, _ in emitted),
            "released_cases": bool(emitted), "quiet_no_need_cases": not expected and not emitted,
            "no_need_cases": not expected, "native_forecast_cases": bool(r["Selected"]),
            "cycles": r["ExternalCycles"], "steps": r["Microsteps"],
            "associations": r["MatchedAssociations"],
            "composition_reads": r.get("V6Reads" if old else "CompositionReads", 0),
            "facts": len(scene["Observed"] or []),
        })
        valid_types.update(rel for _, rel in valid)
        emitted_types.update(rel for _, rel in emitted)
        form_histogram.update(r.get("Words") or [])
        latency.append(r["LatencyNS"] / 1e6)
    return dict(s) | {
        "relevance": divide(s["valid"], s["emitted"]),
        "coverage": divide(s["hits"], s["target_needs"]),
        "usable_types": len(valid_types), "relation_histogram": dict(valid_types),
        "emitted_types": dict(emitted_types), "emitted_forms": dict(form_histogram),
        "latency_ms_median": statistics.median(latency) if latency else None, "latency_ms_p95": p95(latency),
    }

def groups(rows):
    return {g: neural_panel([r for r in rows if r["Group"] == g]) for g in sorted({r["Group"] for r in rows})}

def training_stats(path, n):
    unique = set()
    entities = set()
    types = set()
    tasks = set()
    taught_types = set()
    addresses = set()
    missing_masks = set()
    raw_values = {}
    stats = Counter()
    for line in path.read_text().splitlines()[:n]:
        record = json.loads(line)
        frames = record.get("frames", record.get("observations"))
        first = frames[0]
        fields = first["fields"]
        stats["experiences"] += 1
        stats["observations"] += len(frames)
        stats["explicit_transactions"] += len(record["explicit_pairs"]) if record.get("explicit_pairs") else record.get("explicit_updates", 0)
        relevant = [x for x in fields if x["kind"].startswith("reading/")]
        entity = next(x["kind"] for x in fields if x["kind"].startswith("entity/"))
        goal = next((x["kind"] for x in fields if x["kind"].startswith("observed-goal/")), "")
        family = next(x["kind"] for x in fields if x["kind"].startswith("environment/"))
        tasks.add((family, goal))
        missing_masks.add((family, goal, tuple(sorted(x["kind"] for x in relevant))))
        entities.add(entity)
        types.update(x["kind"] for x in relevant)
        unique.add(tuple(sorted((x["kind"], tuple(x["values"])) for x in fields)))
        for f in relevant:
            raw_values.setdefault(f["kind"], set()).update(f["values"])
        stats["facts_initial"] += len(relevant)
        stats["facts_all_observations"] += sum(f["kind"].startswith("reading/") for fr in frames for f in fr["fields"])
        stats["facts_in_response_frames"] += sum(f["kind"].startswith("reading/") for f in frames[2]["fields"])
        if record.get("row"):
            if record.get("explicit_pairs"):
                stats["measured_answer_values_observed"] += len(record["row"]["Answers"] or [])
            if (record.get("explicit_pairs") or [])[1:2] == [[1, 2]]:
                stats["answer_values_paired_to_requests"] += len(record["row"]["Answers"] or [])
            if not record.get("explicit_pairs"):
                stats["measured_answer_values_observed"] += len(record["row"]["Answers"] or [])
        for frame in (frames[1], frames[3]):
            for f in frame["fields"]:
                kind = f["kind"]
                if kind.startswith("request/"):
                    relation, ent = map(int, kind.split("/")[1:])
                    taught_types.add(relation)
                    addresses.add((ent, relation))
                    stats["demonstrated_requests"] += 1
    return dict(stats) | {"unique_configurations": len(unique), "unique_presence_combinations": len(missing_masks),
                          "entities": len(entities), "state_tasks": len(tasks), "observed_types": len(types),
                          "request_types": len(taught_types), "request_addresses": len(addresses),
                          "taught_types": sorted(taught_types),
                          "distinct_values_by_channel": {k: len(v) for k, v in sorted(raw_values.items())}}

def answer_stats(rows):
    s = Counter()
    for row in rows:
        target = as_question(row["target"])
        before, reply, return_to = (questions(row[key]) for key in ("before", "after", "revisit"))
        asked = target in before
        s["trials"] += 1
        s["initially_asked"] += asked
        s["asked_on_return"] += target in return_to
        s["initially_asked_and_asked_on_return"] += asked and target in return_to
        s["initially_asked_and_asked_after"] += asked and target in reply
        if row["delivered"]:
            s["delivered_trials"] += 1
            s["after_repeated_visible"] += target in reply
            expected_follow = {(target[0], rel) for rel in row["expected_follow"] or []}
            s["follow_target_trials"] += bool(expected_follow)
            s["follow_target_needs"] += len(expected_follow)
            s["follow_hits"] += len(reply & expected_follow)
            s["follow_trials_with_hit"] += bool(reply & expected_follow)
        if len(row["delivered"] or []) == 1:
            s["single_fact_trials"] += 1
            s["natural_recall"] += bool(row.get("natural_recall"))
            s["recall_and_no_repeat"] += bool(row.get("natural_recall")) and target not in return_to
    return dict(s)

def paired_answers(rows):
    a, b, missing = (rows[x] for x in ("observed-a", "observed-b", "no-answer"))
    s = Counter()
    for first, second, control in zip(a, b, missing, strict=True):
        target = as_question(first["target"])
        left, right = questions(first["after"]), questions(second["after"])
        p = {(target[0], rel) for rel in first["expected_follow"] or []}
        q = {(target[0], rel) for rel in second["expected_follow"] or []}
        s["contrasts"] += 1
        s["different_values"] += first["delivered"][0]["Value"] != second["delivered"][0]["Value"]
        s["different_follow_labels"] += p != q
        s["different_selected"] += left != right
        s["correct_different_follow_sets"] += p != q and left == p and right == q
        s["asked_without_answer"] += target in questions(control["revisit"])
        s["answer_suppressed_when_control_asked"] += target in questions(control["revisit"]) and target not in questions(first["revisit"])
        s["answer_caused_question_on_return"] += target not in questions(control["revisit"]) and target in questions(first["revisit"])
    return dict(s)

def diagnostics(d):
    baseline = d["before"]
    return {
        "cut_patterns": d["cut"][0], "cut_edges": d["cut"][1],
        "baseline": neural_panel(baseline), "after_cut": neural_panel(d["after_cut"]),
        "changed_question_sets": {key: sum(questions(a) != questions(b) for a, b in zip(baseline, v, strict=True))
                                  for key, v in d["changes"].items()},
        "recall_trials": len(d["recall"]),
        "reactivation": {mode: {
            "native_recall": sum(bool(row[mode]["recalled"]) for row in d["recall"]),
            "changed_from_initial": sum({as_question(x) for x in row[mode]["revisit"] or []}
                                        != {as_question(x) for x in row["initial"] or []} for row in d["recall"])
        } for mode in ("request", "fact", "unrelated")},
        "agenda_actions": dict(Counter(x["request"]["Action"] for x in d["agenda"])),
    }

def artifact_hash(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()

def summary(root, stop="full"):
    result = {}
    for variant in VARIANTS:
        per_brain = {}
        for arm in "ABCDEFG":
            base = root / variant / arm
            record = {"development": {}, "training": {}}
            for stage in STAGES:
                tag = f"{stage:03d}"
                f = base / f"development-{tag}.json"
                if f.is_file():
                    record["development"][stage] = neural_panel(read(f))
                train = base / "education.jsonl"
                if train.is_file() and stage and f.is_file():
                    record["training"][stage] = training_stats(train, stage)
            if stop == "full":
                f = base / "held.json"
                if f.is_file():
                    data = read(f)
                    record["held"] = neural_panel(data)
                    record["groups"] = groups(data)
                old = base / "phase-one-held.json"
                if old.is_file():
                    record["phase_one"] = neural_panel(read(old), old=True)
                answers = {f.stem.removeprefix("answers-"): read(f) for f in base.glob("answers-*.json")
                           if "replay" not in f.stem and "final" not in f.stem}
                if answers:
                    record["answers"] = {key: answer_stats(rows) for key, rows in answers.items()}
                    if {"observed-a", "observed-b", "no-answer"} <= answers.keys():
                        record["paired_answers"] = paired_answers(answers)
                diagnostic = base / "diagnostic.json"
                if diagnostic.is_file():
                    record["diagnostic"] = diagnostics(read(diagnostic))
                adaptation = base / "adaptation.json"
                if adaptation.is_file():
                    record["adaptation"] = {key: neural_panel(rows) for key, rows in read(adaptation).items()}
                retained = {}
                for name in ("immediate", "context", "24h"):
                    f = base / f"retained-{name}.json"
                    if f.is_file():
                        retained[name] = neural_panel(read(f))
                if retained:
                    record["retained"] = retained
            for key in ("replay", "answers-replay", "retention-delay-replay", "adaptation-replay"):
                f = base / f"{key}.json"
                if f.is_file():
                    record[key] = read(f)
            language = base / "language-audit.json"
            if language.is_file():
                audit = read(language)
                record["language"] = {
                    "tested_populations": audit["tested_populations"],
                    "language_annotations": audit["language_annotations"],
                    "native_spellings": sorted({x["Text"] for x in audit["native_spelling"] or []}),
                    "accepted_historical_heads": sum(sum(x["Accepted"]) for x in audit["historical_lexical_heads"]),
                    "historic_head_trials": sum(len(x["Accepted"]) for x in audit["historical_lexical_heads"]),
                    "question_forms": audit["question_form_populations"],
                    "form_only": audit["form_only"],
                    "dialogue_meaning": [x["output"]["meaning_valid"] for x in audit["dialogue"]],
                }
            per_brain[arm] = record
        if stop == "full":
            for arm in ("phase1-D64", "phase1-D256"):
                base = root / variant / arm
                if (base / "held.json").is_file():
                    per_brain[arm] = {"wide": neural_panel(read(base / "held.json")),
                                      "phase_one": neural_panel(read(base / "phase-one-held.json"), old=True)}
        result[variant] = per_brain
    return result

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--development-only", action="store_true")
    args = p.parse_args()
    args.output.write_text(json.dumps(summary(args.runs, "development" if args.development_only else "full"),
                                      indent=2, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()

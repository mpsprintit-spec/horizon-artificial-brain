"""Read frozen evaluation traces. Outputs are counted at the native boundary."""
import argparse
import collections
import json
import statistics
from pathlib import Path


def load(path):
    return json.loads(path.read_text())


def question_set(row):
    return {(q["Entity"], q["Relation"]) for q in row["Questions"] or []}


def counts(rows):
    stats = collections.Counter()
    actions = collections.Counter()
    latencies = []
    for row in rows:
        scene = row["Observed"]
        entity, family = scene["Entity"], scene["Family"]
        target = {(entity, role) for role in row["Expected"] or []}
        observed = {(entity, item["Relation"]) for item in scene["Observed"] or []}
        q = question_set(row)
        follow_up = {(entity, 16 + family)} if 0 <= family < 8 else set()
        relevant = (target | follow_up) - observed
        stats["cases"] += 1
        stats["questions"] += len(q)
        stats["relevant"] += len(q & relevant)
        stats["correct_needs"] += len(q & target)
        stats["expected_needs"] += len(target)
        stats["case_all_needs"] += bool(target) and target <= q
        stats["cases_with_needs"] += bool(target)
        stats["unnecessary_questions"] += len(q & observed)
        stats["cases_with_unnecessary_questions"] += bool(q & observed)
        stats["multi_relevant_cases"] += len(q & relevant) > 1
        stats["released_cases"] += bool(q)
        stats["native_selection_cases"] += bool(row["Selected"])
        stats["wrong_entity_questions"] += sum(e != entity for e, _ in q)
        stats["cycle_count"] += row["ExternalCycles"]
        stats["microsteps"] += row["Microsteps"]
        stats["v6_exposed_readouts"] += row["V6Reads"]
        stats["association_witnesses"] += row["MatchedAssociations"]
        actions.update(role for _, role in q)
        latencies.append(row["LatencyNS"] / 1e6)
    return {**stats, "relation_histogram": dict(sorted(actions.items())),
            "median_ms": statistics.median(latencies) if latencies else None,
            "p95_ms": sorted(latencies)[(95 * len(latencies) - 1) // 100] if latencies else None}


def answer_stats(rows):
    stats = collections.Counter()
    for trace in rows:
        stats["offered_cases"] += 1
        if not trace.get("delivered"):
            continue
        stats["answer_delivered_cases"] += 1
        before, after, revisit = (trace[k] for k in ("before", "after", "revisit"))
        entity = before["Observed"]["Entity"]
        delivered = {(entity, item["Relation"]) for item in trace["delivered"]}
        follow_up = {(entity, role) for role in trace["expected_follow_up"]}
        after_questions = question_set(after)
        revisit_questions = question_set(revisit)
        stats["delivered_needs"] += len(delivered)
        stats["still_asked_in_answer_frame"] += len(after_questions & delivered)
        stats["repeated_without_resending_fact"] += len(revisit_questions & delivered)
        stats["follow_up_cases"] += bool(after_questions & follow_up)
        stats["follow_up_released_questions"] += len(after_questions)
        stats["follow_up_relevant_questions"] += len(after_questions & follow_up)
    return stats


def diagnostics(data):
    result = {
        "cut_patterns": data["cut_patterns"], "cut_synapses": data["cut_synapses"],
        "base": counts(data["original"]), "after_cut": counts(data["after_cut"]),
        "legacy_actions": collections.Counter(item["request"]["Action"]
                                              for item in data["legacy_inquiry"]),
    }
    original = data["original"]
    for intervention in data["interventions"]:
        rows = intervention["traces"]
        result[intervention["change"]] = {
            **counts(rows),
            "cases_changed": sum(question_set(before) != question_set(after)
                                 for before, after in zip(original, rows, strict=True)),
        }
    return result


def summarize(root):
    results = {}
    for brain in ("raw", "edge"):
        folder = root / brain
        summary = results.setdefault(brain, {})
        for arm in "ABCDEF":
            stage = {}
            for file in sorted((folder / arm).glob("development-*.json")):
                stage[file.stem.rsplit("-", 1)[-1]] = counts(load(file))
            info = summary.setdefault(arm, {"development": stage})
            held = folder / arm / "held.json"
            if held.is_file():
                rows = load(held)
                groups = list(dict.fromkeys(row["Group"] for row in rows))
                info["held"] = {g: counts([r for r in rows if r["Group"] == g]) for g in groups}
                info["held"]["all"] = counts(rows)
        if (folder / "D/answer-loop.json").is_file():
            summary["answer_loop"] = answer_stats(load(folder / "D/answer-loop.json"))
        if (folder / "diagnostics.json").is_file():
            summary["diagnostics"] = diagnostics(load(folder / "diagnostics.json"))
        quality = folder / "answer-quality.json"
        if quality.is_file():
            summary["answer_quality"] = {}
            for mode, records in load(quality).items():
                response = collections.Counter()
                for record in records:
                    response["cases"] += 1
                    if "frame" not in record:
                        continue
                    response["exchanged"] += 1
                    before = record["before"]
                    target = (before["Observed"]["Entity"], before["Expected"][0])
                    asked = {(q["Entity"], q["Relation"]) for q in record["after"] or []}
                    response["target_reasked"] += target in asked
                    response["answered_population_recalled"] += bool(record.get("recall_includes_answer_population"))
                summary["answer_quality"][mode] = response
        summary["historical_full"] = {
            file.stem.removeprefix("historical-full-"): load(file)["summary"]
            for file in sorted(folder.glob("historical-full-*.json"))
        }
        summary["historical"] = {}
        for file in sorted(folder.glob("historical-[0-9][0-9][0-9].json")):
            info = load(file)
            summary["historical"][file.stem.rsplit("-", 1)[-1]] = {
                key: info[key] for key in ("combinations", "goals", "goal_pairs_correct")}
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("results", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(json.dumps(summarize(args.results), indent=2, sort_keys=True) + "\n")

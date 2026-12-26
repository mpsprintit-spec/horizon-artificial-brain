"""Seal the development, curriculum and blind test sets before any inference."""
import argparse
import hashlib
import json
import random
from pathlib import Path

STAGES = (8, 16, 25, 50, 100)


def sample(rng, levels, count, warm_warm, used, name):
    rows = []
    while len(rows) < count:
        a, b = rng.choice(levels), rng.choice(levels)
        if (a > 0 and b > 0) != warm_warm or abs(a - b) < 0.095:
            continue
        key = (a, b)
        if key in used:
            continue
        used.add(key)
        rows.append(
            {"id": f"{name}-{len(rows):03}", "start": [a, b], "meter": rng.randint(-70, 70) / 100}
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rng = random.Random(409031)
    used = set()
    train = sample(rng, [v / 100 for v in range(-60, 61, 4)], 100, False, used, "lesson")
    # Fit and internal Check stay independent across every cumulative stage.
    fit_targets = (4, 10, 16, 34, 64)
    start = previous_fit = 0
    for count, fit_count in zip(STAGES, fit_targets):
        for i, row in enumerate(train[start:count]):
            row["role"] = "fit" if i < fit_count - previous_fit else "check"
        start, previous_fit = count, fit_count
    development = sample(rng, [v / 100 for v in range(-59, 60, 4)], 24, False, used, "development")
    held = sample(rng, [v / 100 for v in range(-62, 63, 4)], 32, False, used, "new-numbers")
    held += sample(rng, [v / 100 for v in range(6, 63, 4)], 32, True, used, "warm-warm")
    assert len({tuple(row["start"]) for row in train + development + held}) == 188
    assert all(round(v * 100) % 4 != 0 for row in held for v in row["start"])

    args.output.mkdir(parents=True, exist_ok=True)
    documents = {
        "design.json": {
            "domain_id": 51073, "step_ms": 50, "stages": STAGES, "tolerance": 0.025,
            "rollout_read_tolerance": 0.07, "rollout_score_tolerance": 0.04,
            "nuisance_tolerance": 0.01, "cross_difference_tolerance": 0.02,
            "minimum_development": 0.9, "minimum_held": 0.8, "minimum_gain": 0.1,
            "minimum_ablated_drop": 0.1, "meter_challenge": [-0.85, 0.85],
            "qualification": "earliest stage whose factual development score reaches 90%; otherwise stage with highest factual development score, ties earlier",
            "halt_when": "both heads reject two successive stages with no development gain after both have had a commit opportunity, or a qualification, or the 100-state cap",
        },
        "curriculum.json": train,
        "development.json": development,
        "held.json": held,
    }
    names = [*documents, "protocol.md"]
    for name, value in documents.items():
        (args.output / name).write_text(json.dumps(value, indent=2) + "\n")
    with (args.output / "FROZEN.sha256").open("w") as manifest:
        for name in names:
            digest = hashlib.sha256((args.output / name).read_bytes()).hexdigest()
            manifest.write(f"{digest}  {name}\n")


if __name__ == "__main__":
    main()

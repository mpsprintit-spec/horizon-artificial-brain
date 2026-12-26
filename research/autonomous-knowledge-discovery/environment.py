"""Virtual two-reservoir heat exchanger. The Brain runner consumes JSON only."""
import argparse
import json
import random
from pathlib import Path


def row(name, group, x):
    # Normalized transfer during one metering interval. Fixed volumes affect
    # reservoir temperature drift outside this brief metering interval.
    left, right, aperture, *_ = x
    return dict(id=name, group=group, before=x,
                after=[round(0.65 * aperture * (left - right), 8)])


def random_frame(rng, lo=-.72, hi=.72):
    return [
        round(rng.uniform(lo, hi), 5), round(rng.uniform(lo, hi), 5),
        round(rng.uniform(.15, .77), 5),
        *[round(rng.uniform(.1, .9), 5) for _ in range(2)],
        round(rng.uniform(-1, 1), 5),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    target = parser.parse_args().output
    target.mkdir(parents=True, exist_ok=True)
    training_rng = random.Random(792161)
    development_rng = random.Random(405377)
    held_rng = random.Random(719629)
    anchor = [random_frame(training_rng) for _ in range(8)]
    data = []
    for i in range(400):
        # A small repeated set isolates familiarity from generalization.
        # The blocked temperature quadrant is entirely absent in training.
        if i % 3 == 0:
            x = anchor[(i // 3) % len(anchor)]
            while x[0] > .2 and x[1] < -.2:
                x = random_frame(training_rng)
                anchor[(i // 3) % len(anchor)] = x
        else:
            x = random_frame(training_rng)
            while x[0] > .2 and x[1] < -.2:
                x = random_frame(training_rng)
        data.append(row(f"train-{i:03}", "training", x))

    development = [row(f"develop-{i:02}", "development", random_frame(development_rng)) for i in range(24)]
    held = [row(f"novel-{i:02}", "novel", random_frame(held_rng)) for i in range(16)]
    found = set()
    training_keys = {tuple(r["before"]) for r in data}
    for i in range(16):
        x = [data[(i * 13 + j * 17) % 400]["before"][j] for j in range(6)]
        held.append(row(f"recombined-{i:02}", "recombined", x))
        x = random_frame(held_rng)
        x[:2] = [round(held_rng.uniform(.30, .69), 5), round(held_rng.uniform(-.69, -.30), 5)]
        held.append(row(f"region-{i:02}", "region", x))
        x = random_frame(held_rng)
        x[2] = round(held_rng.uniform(.81, .94), 5)
        held.append(row(f"extra-{i:02}", "extrapolation", x))
        x = random_frame(held_rng)
        x[2] = 0
        held.append(row(f"off-{i:02}", "closed-valve", x))
    assert len(held) == 80
    for item in held:
        key = tuple(item["before"])
        assert key not in found and key not in training_keys
        found.add(key)
    pairs = []
    reversal = []
    for i in range(24):
        x = anchor[i % len(anchor)][:]
        changed = x[:]
        changed[5] = -.97 if x[5] > 0 else .97
        pairs.append(row(f"meter-{i:02}", "nuisance", changed))
        changed = x[:]
        changed[2] = .91
        pairs.append(row(f"valve-{i:02}", "causal", changed))
        # The flow meter is reversed after a wiring change; the measured
        # quantity changes sign. Only the post-event sensor stream goes in.
        altered = row(f"reversal-{i:02}", "reversal", x)
        altered["after"][0] *= -1
        reversal.append(altered)
    for label, values in {
        "training": data,
        "development": development,
        "held": held,
        "observed-anchors": [row(f"anchor-{i:02}", "seen", x) for i, x in enumerate(anchor)],
        "interventions": pairs,
        "reversal": reversal,
    }.items():
        (target / f"{label}.json").write_text(json.dumps(values, indent=2) + "\n")


if __name__ == "__main__":
    main()

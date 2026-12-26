"""Generate independent simulator inputs and seal them before education."""

import hashlib
import itertools
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = (0, 8, 16, 25, 50, 100)
FIT = (0, 4, 10, 16, 34, 64)


def assignments():
    previous_count, previous_fit = 0, 0
    for count, fit in zip(STAGES, FIT):
        yield from ("fit",) * (fit - previous_fit)
        yield from ("check",) * (count - previous_count - fit + previous_fit)
        previous_count, previous_fit = count, fit


def fluid_data(rng):
    used = set()

    def sample(group, level, stroke, dwell, i):
        while True:
            x, y = [rng.choice(level) / 1000 for _ in range(2)]
            if group == "combination":
                x, y = abs(x), abs(y)
                if min(x, y) < .087:
                    continue
            elif x > 0 and y > 0:
                continue
            if group == "extrapolation":
                x = rng.choice((-1, 1)) * rng.randrange(624, 731, 11) / 1000
                if x > 0:
                    y = -abs(y)
            u = rng.choice(stroke) / 1000
            w = rng.choice(dwell) / 1000
            if (x, y) not in used:
                used.add((x, y))
                return {"id": f"{group}-{i:03}", "group": group, "start": [x, y],
                        "stroke": u, "dwell": w, "meter": rng.randrange(-670, 671) / 1000}

    train = []
    pending = {}
    for i, role in enumerate(assignments()):
        if role not in pending:
            row = sample("education", range(-560, 561, 20), range(-700, 701, 35),
                         range(-700, 701, 35), i)
            m = rng.randrange(510, 831) / 1000
            pending[role] = dict(row, meter=m)
            row["meter"] = -m
        else:
            row = pending.pop(role)
        train.append(dict(row, id=f"education-{i:03}", role=role))
    development = [sample("development", range(-555, 556, 20), range(-693, 701, 29),
                          range(-685, 701, 31), i) for i in range(24)]
    held = [sample(group, range(-551, 551, 17), range(-683, 701, 29),
                   [w for w in range(-692, 701, 23) if w % 35], i)
            for group in ("interpolation", "combination", "extrapolation") for i in range(32)]
    assert not {tuple(x["start"]) for x in train} & {tuple(x["start"]) for x in held}
    assert not {x["dwell"] for x in train} & {x["dwell"] for x in held}
    return train, development, held


def selection_data(rng):
    withheld = {(-1, -1, -1, -1), (-1, 1, 1, 1), (1, -1, 1, 1), (1, 1, -1, -1)}
    combinations = list(itertools.product((-1, 1), repeat=4))

    def row(combination, panel, i):
        a, b, ga, gb = combination
        return {"id": f"{panel}-{i:03}", "group": panel,
                "heat": [a * rng.uniform(.28, .52), rng.uniform(-.48, .48)],
                "fluid": [b * rng.uniform(.28, .51), rng.uniform(-.48, .48)],
                "goal": [ga * rng.uniform(.32, .49), gb * rng.uniform(.32, .49)],
                "meter": rng.uniform(-.82, .82), "stroke": rng.uniform(-.6, .6),
                "dwell": rng.uniform(-.64, .64), "history": rng.choice((-1, 1))}

    train = [row(c, "demonstration", j)
             for j, c in enumerate([c for c in combinations if c not in withheld] * 4)]
    # Sixteen physical worlds crossed with two independently presented goals.
    held = []
    allowed = [c for c in combinations if c not in withheld]
    for c in (allowed * 2)[:16]:
        a, b, ga, gb = c
        other = next(g for g in ((-ga, -gb), (-ga, gb), (ga, -gb)) if (a, b, *g) in allowed)
        base = row(c, "goal-pair", len(held))
        partner = dict(base, id=f"goal-pair-{len(held)+1:03}",
                       goal=[abs(v) * sign for v, sign in zip(base["goal"], other)])
        held.extend((base, partner))
    held.extend(row(c, "held-combination", j)
                for j, c in enumerate([c for c in combinations if c in withheld] * 8))
    assert len({x["id"] for x in held}) == 64
    return train, held


def coupled_data(rng, fluids):
    def pack(pool, group, count):
        rows = []
        for i in range(count):
            fluid = pool[i]
            # Only the combination of temperatures and volumes is constrained
            # in the blind composition block.
            a = rng.randrange(-540, 541, 12) / 1000
            b = rng.randrange(-540, 541, 13) / 1000
            if group == "train" and fluid["start"][0] > 0 and a > 0:
                a = -a
            if group == "held-pairing":
                a, b = abs(a) + .025, abs(b) + .025
            rows.append({"id": f"coupled-{group}-{i:03}", "group": group,
                         "heat": [a, b], "fluid": fluid})
        return rows

    train, development, held = fluids
    return (pack(train, "train", 100), pack(development, "development", 24),
            pack(held[:32], "held-values", 32) + pack(held[32:64], "held-pairing", 32))


def meter_data(rng):
    pairs = []
    used = set()
    while len(pairs) < 50:
        a, b = [rng.randrange(-582, 584, 9) / 1000 for _ in range(2)]
        if a > 0 and b > 0 or (a, b) in used:
            continue
        used.add((a, b))
        pairs.append((a, b))
    train = []
    for i, (a, b) in enumerate(pairs):
        role = "fit" if i % 5 < 3 else "check"
        m = rng.randrange(680, 836) / 1000
        for signal in (-m, m):
            train.append({"id": f"heat-meter-{len(train):03}", "start": [a, b],
                          "meter": signal, "role": role})
    held = []
    for i in range(64):
        a, b = [rng.randrange(-571, 577, 11) / 1000 for _ in range(2)]
        magnitude = rng.randrange(851, 995) / 1000
        held.append({"id": f"heat-new-meter-{i:03}", "start": [a, b], "meter": magnitude})
    return train, held


def main():
    flu = fluid_data(random.Random(258933))
    sel = selection_data(random.Random(812915))
    cou = coupled_data(random.Random(489153), flu)
    met = meter_data(random.Random(634668))
    documents = {
        "design.json": {"stages": STAGES, "fluid_domain": 51817, "coupled_domain": 54239,
                        "step_ms": 50, "tolerance": .025, "rollout_read": .07,
                        "rollout_score": .04, "meter_shift": .01, "relevant_shift": .02,
                        "meter_pair": [-.85, .85], "minimum_development": .9,
                        "minimum_held": .8, "minimum_gain": .1, "minimum_drop": .1,
                        "minimum_selection": .8, "minimum_composition": .8,
                        "minimum_meter": .9, "coupled_read": .09, "coupled_score": .035},
        **{f"fluid-{s}.json": v for s, v in zip(("training", "development", "held"), flu)},
        **{f"selection-{s}.json": v for s, v in zip(("training", "held"), sel)},
        **{f"coupled-{s}.json": v for s, v in zip(("training", "development", "held"), cou)},
        **{f"meter-{s}.json": v for s, v in zip(("training", "held"), met)},
    }
    for name, content in documents.items():
        (ROOT / name).write_text(json.dumps(content, indent=2) + "\n")
    inputs = ["protocol.md", "freeze.py", *documents]
    (ROOT / "FROZEN.sha256").write_text("".join(
        f"{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  {name}\n" for name in inputs
    ))


if __name__ == "__main__":
    main()

"""Seal physical contrasts without using any candidate or score."""

import hashlib
import json
from pathlib import Path
import random
import runpy

root = Path(__file__).resolve().parent
base = root.parent
prior = runpy.run_path(str(base / "freeze.py"))
rng = random.Random(9941891)
used = set()


def coupled(i, group, role, signs, held_structural=False):
    heat_sign, volume_sign = signs
    while True:
        mid = heat_sign * rng.uniform(.13, .53)
        odd = rng.uniform(-.11, .11)
        a, b = mid + odd, mid - odd
        x = volume_sign * rng.uniform(.12, .57)
        y = rng.uniform(-.48, .53)
        stroke = rng.uniform(-.68, .68)
        dwell = rng.uniform(-.67, .67)
        if held_structural:
            a, b = abs(a), abs(b)
            x, y = abs(x), abs(y)
            stroke = -abs(stroke)
        elif a > 0 and b > 0 and x > 0 and y > 0 and stroke < 0:
            continue
        key = tuple(round(v, 4) for v in (a, b, x, y, stroke, dwell))
        if key in used:
            continue
        used.add(key)
        a, b, x, y, stroke, dwell = key
        name = f"contrast-{group}-{i:03}"
        return {"id": name, "group": group, "heat": [a, b], "fluid": {
            "id": name + "-flow", "start": [x, y], "stroke": stroke, "dwell": dwell,
            "meter": rng.randint(-884, 884) / 1000, "group": group, "role": role,
        }}


patterns = ((-1, -1), (1, 1), (1, -1), (-1, 1))
indices = {"fit": 0, "check": 0}
training = []
for i, role in enumerate(prior["assignments"]()):
    training.append(coupled(i, "train", role, patterns[indices[role] % 4]))
    indices[role] += 1
development = [coupled(i, "development", "", patterns[i % 4]) for i in range(24)]
held = [coupled(i, "held-values", "", patterns[i % 4]) for i in range(32)]
held += [coupled(i, "held-pairing", "", (1, 1), True) for i in range(32)]

meter_train, meter_held = prior["meter_data"](random.Random(7134509))
for i in range(0, len(meter_train), 2):
    m = rng.randrange(840, 971) / 1000
    meter_train[i]["meter"], meter_train[i+1]["meter"] = -m, m

design = json.loads((base / "design.json").read_text())
design["meter_lesson_precision"] = .004
docs = {"design.json": design, "coupled-training.json": training,
        "coupled-development.json": development, "coupled-held.json": held,
        "meter-training.json": meter_train, "meter-held.json": meter_held}
for name, body in docs.items():
    (root / name).write_text(json.dumps(body, indent=2) + "\n")
names = ["Protocol.md", "freeze_contrasts.py", *docs]
(root / "FROZEN.sha256").write_text("".join(
    f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n" for name in names
))

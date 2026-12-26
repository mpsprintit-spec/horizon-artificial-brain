"""Seal a new independent panel and increase physical coverage per exposure."""

import hashlib
import random
import runpy
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent
base = runpy.run_path(str(BASE / "freeze.py"))
rng = random.Random(5110694)
_, dev, held = base["fluid_data"](rng)
training = []
seen = {tuple(x["start"]) for x in dev + held}
# Full independence of physical states. Stratification depends on observation
# number and instrument range, never outcome, model weights or dev/held scores.
meters = [v / 100 for v in range(-79, 80, 7)]
rng.shuffle(meters)
for i, role in enumerate(base["assignments"]()):
    while True:
        x, y = (rng.randrange(-560, 561, 4) / 1000 for _ in range(2))
        if (x, y) not in seen and (x <= 0 or y <= 0):
            seen.add((x, y))
            break
    w = rng.choice([v for v in range(-700, 701, 35)]) / 1000
    training.append({"id": f"coverage-{i:03}", "group": "coverage", "start": [x, y],
                     "stroke": rng.randrange(-700, 701, 7) / 1000, "dwell": w,
                     "meter": meters[i % len(meters)], "role": role})
# Keep the original commitments for selection, coupled and meter protocols.
data = {"design.json": json.loads((BASE / "design.json").read_text()),
        "fluid-training.json": training, "fluid-development.json": dev, "fluid-held.json": held}
for name, v in data.items():
    (ROOT / name).write_text(json.dumps(v, indent=2) + "\n")
files = ["Protocol.md", "freeze_coverage.py", *data]
(ROOT / "FROZEN.sha256").write_text("".join(
    f"{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  {name}\n" for name in files
))

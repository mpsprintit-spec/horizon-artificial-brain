"""Seal Phase III cases without a checkpoint, simulator answer, or runtime score."""
import hashlib
import itertools
import json
from pathlib import Path
import random

root = Path(__file__).resolve().parent
rng = random.Random(36810937)


def draw(low, high):
    return round(rng.uniform(low, high), 7)


def selection(s, group, index):
    h, v, gh, gv = s
    return dict(id=f"{group}-{index:03}", group=group,
                heat=[h * draw(.29, .51), draw(-.47, .47)],
                fluid=[v * draw(.28, .51), draw(-.47, .47)],
                goal=[gh * draw(.32, .51), gv * draw(.32, .51)],
                meter=draw(-.86, .86), history=rng.choice((-1, 1)),
                stroke=draw(-.61, .61), dwell=draw(-.66, .66))


classes = list(itertools.product((-1, 1), repeat=4))
class_names = ["goal", "order", "meter", "context", "relevant", "range", "calibration-edge", "combined"]
selection_held = []
for group in class_names:
    for i, signs in enumerate(classes):
        row = selection(signs, group, i)
        if group == "relevant":
            row["heat"][1] = -.73 * row["heat"][0]
            row["fluid"][1] = -.91 * row["fluid"][0]
        if group == "range":
            row["heat"][0] *= 1.11
            row["fluid"][0] *= 1.09
        if group == "calibration-edge":
            row["goal"][0] = round(-.075 * signs[0], 7)
            row["heat"][0] = round(.079 * signs[0], 7)
        selection_held.append(row)

composition_held = []
for i in range(96):
    paired = i >= 48
    h, v = ((1, 1) if paired else classes[i % 16][:2])
    group = "withheld-pairing" if paired else "fresh-values"
    mid, delta = h * draw(.13, .53), draw(-.11, .11)
    case_id = f"{group}-{i:03}"
    fluid = dict(id=case_id + "-flow", start=[v * draw(.12, .57), draw(-.48, .53)],
                 stroke=draw(-.68, .68), dwell=draw(-.67, .67), meter=draw(-.882, .882))
    if paired:
        fluid["start"][1] = abs(fluid["start"][1])
        fluid["stroke"] = -abs(fluid["stroke"])
    elif h > 0 and v > 0 and fluid["start"][1] > 0 and fluid["stroke"] < 0:
        fluid["stroke"] = abs(fluid["stroke"])
    composition_held.append(dict(id=case_id, group=group, heat=[round(mid + delta, 7),
                                 round(mid - delta, 7)], fluid=fluid))

structural_held = [[draw(-.76, .76) for _ in range(4)] for _ in range(48)]
for name, panel in (("selection-held.json", selection_held),
                    ("composition-held.json", composition_held),
                    ("structural-held.json", structural_held)):
    (root / name).write_text(json.dumps(panel, indent=2) + "\n")

names = ("Protocol.md", "freeze_panel.py", "selection-held.json", "composition-held.json", "structural-held.json")
(root / "FROZEN.sha256").write_text("".join(
    f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n" for name in names))

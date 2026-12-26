"""Freeze a new confirmation panel while keeping the exact coverage evidence."""
import hashlib
import json
import random
import runpy
from pathlib import Path

root = Path(__file__).resolve().parent
base = root.parent
old = base / "coverage"
training = json.loads((old / "fluid-training.json").read_text())
used = {tuple(r["start"]) for r in training}
rng = random.Random(93477391)
generate = runpy.run_path(str(base / "freeze.py"))["fluid_data"]
while True:
    _, dev, held = generate(rng)
    if not used.intersection(tuple(r["start"]) for r in dev + held):
        break
documents = {
    "design.json": json.loads((base / "design.json").read_text()),
    "fluid-training.json": training, "fluid-development.json": dev, "fluid-held.json": held,
}
for name, data in documents.items():
    (root / name).write_text(json.dumps(data, indent=2) + "\n")
files = ["Protocol.md", "freeze_precision.py", *documents]
(root / "FROZEN.sha256").write_text("".join(
    f"{hashlib.sha256((root / name).read_bytes()).hexdigest()}  {name}\n" for name in files
))

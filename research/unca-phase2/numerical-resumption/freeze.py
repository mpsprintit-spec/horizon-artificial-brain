"""Generate non-overlapping physical episodes without consulting Brain outputs."""
from pathlib import Path
import json
import random

root = Path(__file__).parent


def panel(name, seed, size):
    rng = random.Random(seed)
    rows = []
    for i in range(size):
        # Balance the four quadrants of the two reservoirs. For the held
        # panel, use the other meter polarity in each two-row pair.
        sign_t = 1 if i & 1 else -1
        sign_v = 1 if i & 2 else -1
        sign_m = (-1 if name == "held" else 1) * (1 if i & 4 else -1)
        case = f"unca-{name}-{i:03d}"
        sample = lambda low, high: round(rng.uniform(low, high), 8)
        rows.append({
            "ID": case,
            "Group": ("large-gradient" if i & 8 else "moderate-gradient"),
            "Heat": [sign_t * sample(.20, .63), -sign_t * sample(.06, .62) if i & 8 else sample(-.47, .47)],
            "Fluid": {
                "ID": case + "-volume",
                "Start": [sign_v * sample(.20, .62), sample(-.52, .52)],
                "Stroke": sample(-.64, .64), "Dwell": sample(-.66, .66),
                "Meter": sign_m * sample(.067, .73),
            },
        })
    return rows


for name, seed, size in (("train", 76261, 100), ("development", 29639, 48), ("held", 78731, 64)):
    (root / (name + ".json")).write_text(json.dumps(panel(name, seed, size), indent=2) + "\n")

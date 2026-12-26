"""Generate simulated observations and separate assessor annotations."""

import json
import random
from pathlib import Path

FAMILIES = (
    ("physical", "moisture", "surface-temperature"),
    ("spatial", "horizontal-position", "height"),
    ("temporal", "clock-interval", "event-count"),
    ("quantitative", "item-count", "unit-scale"),
    ("categorical", "swatch-code", "material-code"),
    ("language", "spoken-token", "written-token"),
    ("consequence", "motor-voltage", "switch-position"),
    ("goal", "reservoir-level", "requested-dose"),
    ("uncertainty", "meter-current", "battery-level"),
    ("comparison", "mass", "length"),
)

# Educator's lesson cards. Instrument readings and card annotations are separate.
# second: claim value; channel 0/1 is primary/secondary. Use None for no value.
# entity/time/condition are independently observable raw coordinates.
CARDS = (
    ("supports", +1, 0, -1, -1, -1, "agree", None, None, +1, "old-right"),
    ("repeat", +1, 0, -1, -1, -1, "repeat", None, None, +1, "repeated"),
    ("complement", +1, 1, -1, -1, -1, "complement", None, None, +1, "new-incomplete"),
    ("irrelevant", +1, 1, +1, -1, -1, "irrelevant", None, None, +1, "irrelevant"),
    ("conflict-old", -1, 0, -1, -1, -1, "contradiction", "measure", None, +1, "new-false"),
    ("conflict-new", -1, 0, -1, -1, -1, "contradiction", "measure", None, -1, "old-wrong"),
    ("changed", -1, 0, -1, +1, -1, "changed", "when", None, -1, "changed"),
    ("entity", -1, 0, +1, -1, -1, "different-entity", "which", "measure", -1, "other-entity"),
    ("condition", -1, 0, -1, -1, +1, "different-condition", "under-what", None, -1, "both-contexts"),
    ("missing", None, 0, -1, -1, -1, "incomplete", "measure", "source", None, "insufficient"),
)


def fields(domain, primary, secondary, card, sign, amplitude, variant):
    name, number, channel, entity, clock, setting, *_ = card
    base = [(primary + "/first", sign * amplitude)]
    # A confirming independent reading and a copy are observationally equivalent
    # if the recipient does not see the instrument identifier.
    if number is not None:
        base += [((primary, secondary)[channel] + "/second", sign * number * amplitude)]
    rich = [
        ("entity/first", -.8), ("entity/second", .8 * entity),
        ("timestamp/first", -.8), ("timestamp/second", .8 * clock),
        ("condition/first", -.8), ("condition/second", .8 * setting),
        ("instrument/first", -.8), ("instrument/second", -.8 if name == "repeat" else .8),
        ("observed-goal", -.8), ("scene/" + domain, .8),
    ]
    if variant:
        rich += [("ambient", variant)]
        if domain == "language":
            rich += [("utterance-surface", variant)]
    return base, rich


def make(split):
    rng = random.Random({"training": 8145, "development": 8146, "held": 8147}[split])
    cues, references, demonstrations = [], {}, {}
    for stage in range(2 if split == "training" else 1):
        pairings = [(i, j) for i in range(10) for j in range(len(CARDS))]
        rng.shuffle(pairings)
        if split == "development":
            pairings = [pair for pair in pairings if pair[0] in (0, 5)]
        for fi, ci in pairings:
            card = CARDS[ci]
            name, _, _, _, _, _, verdict, request, follow, evidence, check = card
            domain, primary, secondary = FAMILIES[fi]
            # Conflict twins have exactly the same pre-evidence observables.
            # The independent observation has either sign with the same budget.
            sign = (-1, 1)[(fi + stage) % 2]
            if split == "held" and fi % 2:
                sign *= -1
            amplitude = {"training": (.73, .79)[stage], "development": .76, "held": .62 + (fi % 3)*.025}[split]
            variant = (-.35, .35)[fi % 2] if split == "held" else 0
            basic, extra = fields(domain, primary, secondary, card, sign, amplitude, variant)
            sid = f"{split[0]}-{len(cues):04d}"
            fact = None if evidence is None else sign * evidence * .84
            # The simulator's scheduled inspection is a distinct input from the report.
            # Its trusted value is never included in the first/revisit frame.
            cues.append(dict(id=sid, family=domain, basic=basic, extra=extra, fact=fact))
            references[sid] = dict(card=name, verdict=verdict, request=request, follow=follow,
                                   fact=fact, check=check, original=sign,
                                   score_a=ci <= 5, score_b=ci >= 4)
            if split == "training":
                demonstrations[sid] = dict(verdict=verdict, request=request, follow=follow)
    return cues, references, demonstrations


def write(name, value):
    Path(name).write_text(json.dumps(value, indent=2) + "\n")


for split in ("training", "development", "held"):
    cues, references, demonstrations = make(split)
    write(split + ".json", cues)
    if split == "training":
        write("demonstrations.json", demonstrations)
    else:
        write(split + "-key.json", references)

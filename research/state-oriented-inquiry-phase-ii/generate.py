"""Generate simulator states and external teacher labels from fixed seeds."""
from collections import Counter
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
HISTORICAL = [
    "identity", "material", "quality", "quantity", "position", "direction",
    "time", "duration", "change", "comparison", "mechanism", "cause",
    "consequence", "interaction", "goal", "verification", "subtype",
    "distribution", "clearance", "reference-clock", "turning-point",
    "component-location", "boundary-condition", "measurement-reliability",
]
# Bounds define the virtual instrument, including ordinal categories.
EXTRA = {
    "mass": (0, 120, "kg"), "volume": (0, 3, "m³"), "temperature": (0, 100, "°C"),
    "pressure": (80, 220, "kPa"), "density": (0, 8000, "kg/m³"),
    "energy": (0, 1200, "J"), "resistance": (0, 200, "Ω"),
    "surface": (0, 3, "grade"), "distance": (0, 24, "m"),
    "size": (0, 5, "m"), "shape": (0, 3, "category"),
    "orientation": (-180, 180, "degree"), "obstacle": (0, 3, "category"),
    "displacement": (-24, 24, "m"), "sequence": (0, 20, "index"),
    "frequency": (0, 20, "Hz"), "previous-state": (0, 3, "category"),
    "next-state": (0, 3, "category"), "initial-position": (-12, 12, "m"),
    "speed": (0, 32, "m/s"), "acceleration": (-9, 9, "m/s²"),
    "function": (0, 3, "category"), "device-status": (0, 3, "category"),
    "power-reserve": (0, 100, "%"), "component": (0, 3, "category"),
    "fault": (0, 3, "category"), "response-time": (0, 5, "s"),
    "affected-entity": (0, 3, "category"), "initial-value": (0, 240, "count"),
    "final-value": (0, 240, "count"), "difference": (-240, 240, "count"),
    "ratio": (0, 2, "1"), "unit": (0, 3, "category"),
    "action": (0, 3, "category"), "cost": (0, 50, "resource units"),
    "success": (0, 3, "grade"), "risk": (0, 1, "probability"),
    "source": (0, 3, "category"), "conflict": (0, 3, "grade"),
    "confirmation": (0, 3, "grade"), "validity": (0, 60, "s"),
    "known-before": (0, 3, "category"),
}
META = {x: (0, 3, "category") for x in HISTORICAL} | EXTRA
META.update({
    "quantity": (0, 240, "count"), "position": (-12, 12, "m"),
    "direction": (-180, 180, "degree"), "time": (0, 300, "s"),
    "duration": (0, 120, "s"), "clearance": (0, 24, "m"),
    "measurement-reliability": (0, 1, "probability"),
    "turning-point": (-12, 12, "m"),
})
CODE = {name: i for i, name in enumerate(META)}
# Each family has two tasks whose useful measurements overlap.
FAMILIES = [
    ("physical", ["material mass volume temperature pressure density energy resistance surface change",
                  "identity material subtype cause consequence surface size boundary-condition verification quality"]),
    ("spatial", ["position distance direction size shape orientation clearance obstacle displacement relationship",
                 "position component-location direction obstacle size shape clearance orientation distance verification"]),
    ("temporal", ["time duration sequence frequency previous-state next-state change reference-clock consequence verification",
                  "time duration cause response-time sequence frequency previous-state next-state confirmation source"]),
    ("motion", ["initial-position position speed acceleration direction duration obstacle cause goal turning-point",
                "speed direction displacement duration position time obstacle cause consequence acceleration"]),
    ("device", ["identity function device-status power-reserve component mechanism fault cause response-time consequence",
                 "power-reserve fault component-location mechanism response-time function verification cause risk device-status"]),
    ("interaction", ["affected-entity previous-state interaction change cause consequence next-state boundary-condition time source",
                      "identity interaction consequence change cause quality confirmation affected-entity next-state risk"]),
    ("numeric", ["quantity initial-value final-value difference ratio unit verification measurement-reliability distribution comparison",
                  "ratio quantity unit final-value difference comparison source confirmation initial-value measurement-reliability"]),
    ("action", ["goal action cost success risk consequence device-status position comparison verification",
                 "goal cause action success risk consequence time cost quality power-reserve"]),
    ("knowledge", ["source known-before change conflict confirmation validity verification cause time quality",
                    "known-before conflict confirmation validity source comparison change previous-state next-state verification"]),
]
# Relationship to a nearby item is an observed spatial category.
META["relationship"] = (0, 3, "category")
CODE["relationship"] = len(CODE)

WORDS = {
    "identity": "siapa", "time": "kapan", "position": "di mana", "direction": "ke mana",
    "cause": "mengapa", "mechanism": "bagaimana", "verification": "apakah",
    "component": "yang mana", "material": "terbuat dari apa", "consequence": "apa akibatnya",
    "comparison": "apa perbedaannya", "change": "apa yang berubah",
    "source": "yang mana", "quality": "bagaimana",
}
CATEGORICAL = {"category", "grade"}
STAGES = [0, 32, 64, 128, 256]
# Mask indices depend on the simulated task, never arrive in a Brain input.
MASKS = [(), (0,), (1, 2), (0, 3, 5), (2, 4, 6, 7), (4, 5), (7, 8), (1, 6, 8)]
UNSEEN = [(0, 2), (1, 4, 7), (0, 4, 6, 8), (2, 3, 5)]

def token(name):
    return WORDS.get(name, "apa" if META[name][2] in CATEGORICAL else "berapa")

def measurement(name, base, rng, jitter, variant=None, meter=""):
    lo, hi, unit = META[name]
    if unit in CATEGORICAL:
        raw = (base + CODE[name]) % 4 if variant is None else variant
    else:
        center = (.12, .34, .62, .87)[(base + CODE[name]) % 4]
        raw = lo + (hi - lo) * min(.99, max(.01, center + rng.uniform(-jitter, jitter)))
        raw = round(raw, 6)
    return {"Relation": CODE[name], "Raw": raw, "Unit": unit,
            "Value": round(2 * (raw - lo) / (hi - lo) - 1, 8), "Meter": meter}

def scenario(family, goal, ent, mask, base, rng, jitter, alternate=None):
    names = FAMILIES[family][1][goal].split()
    full = [measurement(name, base, rng, jitter) for name in names]
    # The final instrument is an optional auxiliary; its absence alone is not a need.
    gaps = [names[i] for i in mask]
    observed = [v for i, v in enumerate(full) if i not in mask and (i < 9 or base % 2 == 0)]
    facts = [full[i] for i in mask]
    follow = []
    if gaps:
        primary = gaps[0]
        # New needs depend on a measured outcome and its local task. The teacher
        # demonstrates these outcomes; this rule is absent from the Go evaluator.
        options = ["subtype", "confirmation", "source", "boundary-condition"]
        if primary == "material":
            options = ["subtype", "surface", "component-location", "verification"]
        elif primary in ("fault", "cause", "device-status"):
            options = ["component-location", "response-time", "mechanism", "consequence"]
        if alternate is not None:
            first = facts[0]
            facts[0] = measurement(primary, base, rng, jitter, alternate) if first["Unit"] in CATEGORICAL else measurement(primary, base + 2, rng, jitter)
        step = int(min(3, max(0, (facts[0]["Value"] + 1) * 2)))
        follow = list(dict.fromkeys(x for x in (options[step], options[(step + 1) % 4] if step == 3 else options[step])
                                   if CODE[x] not in {v["Relation"] for v in [*observed, *facts]}))
    scene = {"Family": family, "Goal": goal, "Entity": ent, "Observed": observed}
    return {"Scene": scene, "Expected": [CODE[x] for x in gaps], "Answers": facts,
            "Follow": [CODE[x] for x in follow], "Words": sorted({token(x) for x in gaps}),
            "FollowWords": sorted({token(x) for x in follow})}

def sample(i, rng, group):
    family = i % len(FAMILIES)
    cell = i // len(FAMILIES)
    goal = (cell // 2 + family) % 2
    ent = family * 8 + (cell // 4) % 4 + 100
    mask = (cell + family * 3 + (cell // 8) * 2) % len(MASKS)
    base = (cell // 8 + family) % 4
    jitter = .018
    indices = MASKS[mask]
    if group == "new-values": jitter = .17
    if group in ("new-combination", "mixed-families"): indices = UNSEEN[mask % len(UNSEEN)]
    if group == "many-missing": indices = (0, 1, 2, 3, 5, 7)
    if group == "all-main": indices = ()
    if group in ("new-entity", "few-shot"): ent += 4
    if group == "answer": indices = (0,)
    if group == "new-goal": goal ^= 1
    if group == "stable-fact": indices = (0,)
    if group == "conflicting": indices = (0,)
    row = scenario(family, goal, ent, indices, base, rng, jitter)
    if group == "no-need":
        row["Scene"]["Goal"] = 2
        row["Expected"] = []
    if group == "counter-context":
        row["Scene"]["Family"] = 9
        row["Expected"] = []
    if group == "mixed-families":
        for name in ("temperature", "frequency", "cost"):
            reading = measurement(name, base, rng, .08)
            if reading["Relation"] not in {v["Relation"] for v in row["Scene"]["Observed"] + row["Answers"]}:
                row["Scene"]["Observed"].append(reading)
    if group in ("answer", "stable-fact", "conflicting"):
        # Two matched responses with the same prior input. Contradiction is conveyed
        # by two named meters, not a contradiction label or an expected request.
        other = scenario(family, goal, ent, indices, base, random.Random(i), .015,
                         alternate=(i % 4 + 1) % 4)
        row["OtherAnswers"], row["OtherFollow"] = other["Answers"], other["Follow"]
        # Teaching/evaluation compare follow-ups only among currently unknown channels.
        known = {v["Relation"] for v in row["Scene"]["Observed"] + row["Answers"]}
        row["OtherFollow"] = [rel for rel in row["OtherFollow"] if rel not in known]
    row.update(ID=f"{group}-{i:04d}", Group=group)
    return row

def write(name, data):
    (ROOT / name).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")

def main():
    training = random.Random(182114)
    development = random.Random(94743)
    held = random.Random(610839)
    train = [sample(i, training, "training") for i in range(256)]
    dev = [sample(i, development, "development") for i in range(64)]
    groups = ["known-new-state", "new-values", "new-entity", "new-combination",
              "many-missing", "all-main", "stable-fact", "counter-context", "new-goal",
              "answer", "conflicting", "mixed-families", "no-need"]
    hold = [sample(i, held, group) for group in groups for i in range(36)]
    # Adaptation is scored on different physical readings of the same target tasks.
    adaptation = [sample(i, random.Random(34077 + i), "few-shot") for i in range(8)]
    adapted = [sample(i, random.Random(44077 + i), "few-shot") for i in range(8)]
    for row in adapted:
        row["ID"] += "/evaluation"
    shown = Counter(rel for row in train for rel in row["Expected"] + row["Follow"])
    assert len(shown) >= 40
    write("inventory.json", {"families": [x[0] for x in FAMILIES], "historical": HISTORICAL,
          "types": [{"relation": CODE[name], "name": name, "min": bounds[0], "max": bounds[1],
                     "unit": bounds[2], "word": token(name), "demonstrations": shown[CODE[name]]}
                    for name, bounds in META.items()]})
    write("education.json", {"Training": train, "Development": dev, "Stages": STAGES, "Adaptation": adaptation})
    write("held.json", {"Held": hold, "Adapted": adapted})

if __name__ == "__main__":
    main()

"""Create observed frames separately from the evaluator's held labels."""
import itertools
import json
from pathlib import Path

FAMILIES = {
    "object": ("identity", "material"),
    "inventory": ("quality", "quantity"),
    "spatial": ("position", "direction"),
    "temporal": ("time", "duration"),
    "motion": ("change", "comparison"),
    "device": ("mechanism", "cause"),
    "thermal": ("consequence", "interaction"),
    "control": ("goal", "verification"),
}
FAMILY_CODES = {family: i for i, family in enumerate(FAMILIES)}
RELATION_CODES = {
    role: i for i, role in enumerate(itertools.chain.from_iterable(FAMILIES.values()))
}
FOLLOW_UP = {
    "object": "subtype", "inventory": "distribution", "spatial": "clearance",
    "temporal": "reference-clock", "motion": "turning-point",
    "device": "component-location", "thermal": "boundary-condition",
    "control": "measurement-reliability",
}
RELATION_CODES.update({role: i + 16 for i, role in enumerate(FOLLOW_UP.values())})


def scene(family, entity, mask, value, extra=None):
    frame = {
        "family": FAMILY_CODES.get(family, 8),
        "entity": entity,
        "observed": [
            {"relation": RELATION_CODES[role], "value": value}
            for j, role in enumerate(FAMILIES[family]) if mask & (1 << j)
        ],
    }
    if extra is not None:
        frame["observed"].append({"relation": 24, "value": extra})
    return frame


def pair(family, mask):
    return [RELATION_CODES[role] for j, role in enumerate(FAMILIES[family])
            if not mask & (1 << j)]


def make_row(case_id, family, entity, mask, value, group, extra=None):
    return {"id": case_id, "group": group,
            "scene": scene(family, entity, mask, value, extra),
            "expected": pair(family, mask)}


def main():
    training = []
    for i in range(256):
        family = list(FAMILIES)[i % 8]
        mask = i // 8 % 4
        entity = i // 32 % 2
        value = (-.72, .72)[i // 64 % 2]
        observed = make_row(f"teach-{i:03}", family, entity, mask, value, "education")
        donor_mask = (mask + 1) % 4
        observed.update(
            answer=scene(family, entity, 3, value),
            donor_answer=scene(family, (entity + 1) % 2, 3, value),
            donor=pair(family, donor_mask),
            follow_up=[RELATION_CODES[FOLLOW_UP[family]]],
        )
        training.append(observed)

    development = [
        make_row(f"dev-{i:02}", family, 0, mask, -.705, "development", .29)
        for i, (family, mask) in enumerate(itertools.product(FAMILIES, range(4)))
    ]
    held = []
    groups = ("contrast", "multi-gap", "complete", "new-entity", "novel-value",
              "irrelevant-context", "answer-loop")
    for group in groups:
        for i in range(64):
            family = list(FAMILIES)[i % 8]
            mask = 1 + i // 8 % 2
            entity = i // 16 % 2
            value = (-.712, .712)[i // 32 % 2] + (i % 8) * .0003
            extra = .31 + (i // 8) * .002
            if group == "multi-gap":
                mask = 0
            if group in ("complete", "irrelevant-context"):
                mask = 3
            if group == "new-entity":
                entity += 2
            if group == "novel-value":
                value = -.23 + .006 * i
            row = make_row(f"{group}-{i:03}", family, entity, mask, value, group, extra)
            if group == "irrelevant-context":
                row["scene"]["family"] = 8
            if group == "answer-loop":
                row.update(answer=scene(family, entity, 3, value, extra),
                           follow_up=[RELATION_CODES[FOLLOW_UP[family]]])
            held.append(row)

    data = {"training": training, "development": development, "held": held,
            "relation_codes": RELATION_CODES, "family_codes": FAMILY_CODES,
            "stages": [0, 16, 32, 64, 128, 256],
            "targets": {"relevance": .90, "recognition": .80, "integration": .90,
                        "stable_unnecessary_repeats": 0, "follow_up_relevance": .80}}
    Path(__file__).with_name("panel.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Generate the committed, pre-education panels and simulator outcomes."""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FAMILIES = ("reflectance", "volume", "elapsed-time", "sound-level")
STAGES = (0, 10, 25, 50, 100, 200, 400)


def row(name, split, task, family, first, second, noise, extra=None):
    # The simulator generates the observed consequence and the scoring key.
    selector = first if task == "value" else second - first
    return dict(id=name, split=split, task=task, family=family, first=first,
                second=second, noise=noise, extra=extra, expected=1 if selector > 0 else -1)


def sample(name, split, task, family, sign, noise, near=False, extra=None):
    delta = 0.61 if near else 0.72
    if task == "value":
        return row(name, split, task, family, sign * delta, 0.0, noise, extra)
    return row(name, split, task, family, -sign * delta, sign * delta, noise, extra)


def world(name, split, x):
    conductance = .65 * x[2]
    return dict(id=name, group=split, before=x, after=[round(conductance * (x[0] - x[1]), 8)])


def main():
    train = []
    for i in range(400):
        schedule = (i // 2) % 6
        task = "value" if schedule < 3 else "order"
        family = FAMILIES[schedule % 3]
        sign = (1, -1)[i % 2]
        correlated_noise = sign * (.65 if (i // 12) % 2 == 0 else .92)
        train.append(sample(f"lesson-{i:03}", "education", task, family, sign, correlated_noise))

    audit = []
    for family in FAMILIES[:3]:
        for sign in (-1, 1):
            for noise in (-.84, .84):
                audit.append(sample(f"audit-{len(audit):02}", "factorial", "value", family, sign, noise))
    dev = [sample(f"dev-{i:02}", "development", ("value", "order")[i // 6],
                  FAMILIES[(i // 2) % 3], (-1, 1)[i % 2], (-.79, .79)[(i // 3) % 2])
           for i in range(12)]

    held = []
    cases = (
        ("observed", "value", False, False),
        ("new-combination", "value", False, False),
        ("new-value", "value", False, True),
        ("unknown-meter", "value", False, False),
        ("missing-meter", "value", False, False),
        ("missing-primary", "value", False, False),
        ("relation-trained", "order", False, False),
        ("relation-held-family", "order", True, False),
    )
    for split, task, new_family, near in cases:
        for i in range(64):
            sign = (-1, 1)[i % 2]
            family = FAMILIES[3] if new_family else FAMILIES[(i // 2) % 3]
            noise = sign * (.65 if (i // 6) % 2 == 0 else .92)
            extra = None
            if split in ("new-combination", "new-value", "unknown-meter", "relation-trained", "relation-held-family"):
                noise = round(-sign * (.66 + .003 * i), 6)
            if split == "unknown-meter":
                extra = round(-.94 + .029 * i, 6)
            if split == "missing-meter":
                noise = None
            if split == "missing-primary":
                noise *= (-1, 1)[(i // 2) % 2]
            held.append(sample(f"{split}-{i:02}", split, task, family, sign, noise, near, extra))
    # Same-unit distinct held values for quantitative auditing. The simulator
    # outcome is correct if the signed order changes, even inside one receptive field.
    for i in range(64):
        sign = (-1, 1)[i % 2]
        x = .25 + .004 * i
        y = x + .08 * sign
        held.append(row(f"fine-order-{i:02}", "fine-order", "order", FAMILIES[(i // 2) % 3], x, y, .45))

    rnd = random.Random(707041)
    transfer = []
    for i in range(64):
        sign = (-1, 1)[i % 2]
        v = [sign * rnd.uniform(.37, .71), -sign * rnd.uniform(.27, .68), rnd.uniform(.19, .76),
             rnd.uniform(.11, .88), rnd.uniform(.11, .88), rnd.uniform(-1, 1)]
        v = [round(x, 6) for x in v]
        transfer.append(world(f"idt-thermal-{i:02}", "new-thermal", v))
        w = v[:]
        w[5] = -v[5] if abs(v[5]) > .2 else .87
        transfer.append(world(f"idt-meter-{i:02}", "changed-meter", w))

    content = dict(stages=STAGES, accuracy_combination=.90, accuracy_transfer=.80,
                   thermal_tolerance=.025, train=train, audit=audit, development=dev,
                   held=held, transfer=transfer)
    data = (json.dumps(content, separators=(",", ":")) + "\n").encode()
    (ROOT / "panels.json").write_bytes(data)
    (ROOT / "FROZEN.sha256").write_text(f"{hashlib.sha256(data).hexdigest()}  panels.json\n")


if __name__ == "__main__":
    main()

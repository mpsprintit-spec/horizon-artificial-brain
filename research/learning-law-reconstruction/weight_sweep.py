"""Compare the published update laws on an exact 0.001 grid."""
import json
from pathlib import Path
import sys


def clamp(value, lo, hi):
    return max(lo, min(hi, value))


def bounded_monotone(w, delta, lo, hi):
    if delta > 0:
        return max(w, min(hi, w + delta))
    if delta < 0:
        return min(w, max(lo, w + delta))
    return w


laws = {
    "historical_feedback_nonzero": lambda w, d: clamp(w+d, 50, 950) if d else w,
    "historical_activity_nonzero": lambda w, d: clamp(w+d, 20, 950) if d else w,
    "unit_interval": lambda w, d: clamp(w+d, 0, 1000),
    "monotone_operational_feedback": lambda w, d: bounded_monotone(w, d, 50, 950),
    "monotone_operational_activity": lambda w, d: bounded_monotone(w, d, 20, 950),
}
results = {}
for name, update in laws.items():
    summary = {
        "updates": 0, "wrong_positive_direction": 0, "wrong_negative_direction": 0,
        "zero_delta_mutation": 0, "outside_unit_interval": 0,
        "held_at_old_weight_for_nonzero_delta": 0, "max_direction_violation": 0,
        "lower_endpoint": update(0, -200) / 1000,
        "upper_endpoint": update(1000, 200) / 1000,
        "observed_corner_w_004_delta_minus_001": update(40, -10) / 1000,
        "upper_corner_w_098_delta_plus_001": update(980, 10) / 1000,
    }
    for w in range(1001):
        for d in range(-200, 201):
            step = update(w, d)
            summary["updates"] += 1
            summary["outside_unit_interval"] += not 0 <= step <= 1000
            summary["wrong_positive_direction"] += d > 0 and step < w
            summary["wrong_negative_direction"] += d < 0 and step > w
            summary["zero_delta_mutation"] += d == 0 and step != w
            summary["held_at_old_weight_for_nonzero_delta"] += d != 0 and step == w
            if (d > 0 and step < w) or (d < 0 and step > w):
                summary["max_direction_violation"] = max(summary["max_direction_violation"], abs(step-w))
    summary["max_direction_violation"] /= 1000
    results[name] = summary
comparisons = {
    "unit_vs_operational_feedback": sum(
        laws["unit_interval"](w, d) != laws["monotone_operational_feedback"](w, d)
        for w in range(1001) for d in range(-200, 201)
    ),
    "unit_vs_operational_activity": sum(
        laws["unit_interval"](w, d) != laws["monotone_operational_activity"](w, d)
        for w in range(1001) for d in range(-200, 201)
    ),
}
Path(sys.argv[1]).write_text(json.dumps({"resolution": 0.001, "laws": results, "disagreements": comparisons}, indent=2)+"\n")

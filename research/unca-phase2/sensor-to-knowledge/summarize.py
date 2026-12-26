"""Compute exact categorical and tolerant numerical contrasts from native traces."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

ABS_TOL = 1e-10


def changed(before, after):
    keys = typed(before).keys() | typed(after).keys()
    return any(abs((before or {}).get(k, 0) - (after or {}).get(k, 0)) > ABS_TOL for k in keys)


def typed(value):
    return value or {}


def difference(left, right, key):
    a, b = left.get(key), right.get(key)
    if a is None:
        a = {}
    if b is None:
        b = {}
    return changed(a, b)


def decision(row):
    return row.get("node_ids") or []


def candidates(row):
    return [tuple(alt["node_ids"]) for alt in row.get("alternatives") or []]


def rank(probe):
    alt = candidates(probe["Assessment"])
    return sorted(alt, key=lambda p: -probe["Score"][alt.index(p)])


def collapse_pulses(pulses):
    base = {}
    for event in pulses or []:
        addr = event["Address"]
        phase = (addr["Phase"], addr["Step"], addr["Slot"], json.dumps(addr["Edge"], sort_keys=True))
        base[phase] = (event["Signed"]["V"], event["Confidence"]["V"])
    return base


def pulse_changed(left, right):
    x, y = collapse_pulses(left), collapse_pulses(right)
    if x.keys() != y.keys():
        return True
    return any(any(abs(a - b) > ABS_TOL for a, b in zip(x[key], y[key])) for key in x)


def audit(path):
    counts = defaultdict(Counter)
    with gzip.open(path, "rt") as rows:
        for line in rows:
            record = json.loads(line)
            pair, x, y = record["pair"], record["left"], record["right"]
            worldx, worldy = pair["Left"], pair["Right"]
            vx, vy = x["Forecast"], y["Forecast"]
            ax, ay = x["Actual"], y["Actual"]
            sx, sy = x["Assessment"], y["Assessment"]
            rx, ry = x["AfterModulation"], y["AfterModulation"]
            group = counts[pair["Kind"]]
            group["n"] += 1
            group["supported_pair_no_joint_required"] += (
                any(a < 3 for a in worldx["NativeFeasible"] or []) and
                any(a < 3 for a in worldy["NativeFeasible"] or [])
            )
            group["physically_solvable_pair"] += bool(worldx["NativeFeasible"] and worldy["NativeFeasible"])
            group["both_required_at_one_end"] += worldx["Ideal"] == [3] or worldy["Ideal"] == [3]
            group["left_correct"] += record["left_correct"]
            group["right_correct"] += record["right_correct"]
            group["both_correct"] += record["left_correct"] and record["right_correct"]
            group["change_and_both_correct"] += (record["left_correct"] and record["right_correct"] and
                                                  ax["Executed"] != ay["Executed"])
            group["same_correct_choice"] += (record["left_correct"] and record["right_correct"] and
                                             ax["Choice"] == ay["Choice"])
            group["assessment_identity_changes"] += decision(sx) != decision(sy)
            group["action_release_changes"] += ax["Choice"] != ay["Choice"]
            group["executed_action_changes"] += ax["Executed"] != ay["Executed"]
            group["physical_trajectory_changes"] += ax["Result"]["Steps"] != ay["Result"]["Steps"]
            group["left_released"] += ax["Choice"] >= 0
            group["right_released"] += ay["Choice"] >= 0
            group["left_single_alternative"] += len(candidates(sx)) == 1
            group["right_single_alternative"] += len(candidates(sy)) == 1
            group["left_alternative_total"] += len(candidates(sx))
            group["right_alternative_total"] += len(candidates(sy))
            group["eligibility_changes"] += candidates(sx) != candidates(sy)
            group["ranking_changes"] += rank(x) != rank(y)
            group["candidate_score_changes"] += (len(x["Score"] or []) != len(y["Score"] or []) or
                any(abs(a-b)>ABS_TOL for a,b in zip(x["Score"] or [],y["Score"] or [])))
            group["confidence_changes"] += abs(sx["confidence"] - sy["confidence"]) > ABS_TOL
            for stream in ("data","context","stimulus"):
                group[stream+"_identity_changes"] += (x["Trace"].get(stream) or []) != (y["Trace"].get(stream) or [])
            group["feedback_source_identity_changes"] += (x["Injected"] or {}).keys() != (y["Injected"] or {}).keys()
            group["activation_changes"] += difference(x,y,"Activation")
            group["activation_confidence_changes"] += difference(x,y,"ActivationConfidence")
            group["pulse_changes"] += pulse_changed(x["Pulses"], y["Pulses"])
            group["complete_trace_pairs"] += x["TraceComplete"] and y["TraceComplete"]
            group["prediction_changes"] += difference(vx, vy, "prediction")
            lx, ly = [r["ID"] for r in x["Rows"] or []], [r["ID"] for r in y["Rows"] or []]
            group["prepared_membership_changes"] += lx != ly
            matched = lambda z: {i:r["Match"] for i,r in (z["SupportVector"] or {}).items()}
            group["data_match_changes"] += changed(matched(x), matched(y))
            group["support_changes"] += difference(rx,ry,"Support")
            group["credit_changes"] += difference(rx,ry,"Credit")
            group["transmission_changes"] += difference(rx,ry,"Transmission")
            group["left_nonunit_modulation"] += x["BeforeModulation"] != rx
            group["right_nonunit_modulation"] += y["BeforeModulation"] != ry
    return counts


def education(path):
    counts = defaultdict(Counter)
    by_arm = defaultdict(dict)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            kind, arm, i = row["kind"],row["arm"],row["index"]
            probe = row["result"]
            assess, actual = probe["Assessment"], probe["Actual"]
            reference = row["state"]
            counter=counts[arm,kind]
            counter["n"] += 1
            counter["released"] += actual["Choice"] >= 0
            counter["correct"] += row["correct"]
            counter["physical_success"] += actual["Result"]["Within"]
            counter["at_least_one_alternative"] += bool(candidates(assess))
            counter["credit"] += bool(probe["Forecast"].get("pattern_credit"))
            counter["assessment_cut_changes_identity"] += decision(assess) != decision(row["read_without_witness"])
            counter["assessment_cut_changes_action"] += actual["Choice"] != row["action_from_cut_read"]["Choice"]
            counter["assessment_cut_changes_execution"] += actual["Executed"] != row["action_from_cut_read"]["Executed"]
            counter["minimum_native_feasible"] += bool(reference["NativeFeasible"])
            counter["exact_combination_required"] += reference["Ideal"] == [3]
            if kind == "seen":
                by_arm[arm][i] = row
            else:
                base = by_arm[arm][i]
                disjoint = bool(reference["Ideal"] and base["state"]["Ideal"] and
                                set(reference["Ideal"]).isdisjoint(base["state"]["Ideal"]))
                counter["need_changes"] += disjoint
                counter["correct_need_change"] += disjoint and row["correct"] and base["correct"]
                counter["decision_matches_seen"] += actual["Choice"] == base["result"]["Actual"]["Choice"]
    return {arm:{kind:counter for (name,kind),counter in counts.items() if name==arm} for arm in by_arm}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("audit","education"))
    parser.add_argument("trace",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    summarize=audit if args.mode == "audit" else education
    args.output.write_text(json.dumps(summarize(args.trace),indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    main()

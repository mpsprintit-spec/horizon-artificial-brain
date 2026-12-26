"""Compare independently restored thermal evidence without comparing latency."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def compare(left, right, path="root"):
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left) != set(right):
            raise AssertionError(path)
        return max((compare(left[k], right[k], f"{path}.{k}") for k in left), default=0)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            raise AssertionError(path)
        return max((compare(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(left, right))), default=0)
    if type(left) in (float, int) and type(right) in (float, int):
        if not math.isclose(left, right, rel_tol=0, abs_tol=1e-10):
            raise AssertionError((path, left, right))
        return abs(left - right)
    if left != right:
        raise AssertionError((path, left, right))
    return 0


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("rerun", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = {}
    for brain in ("raw", "edge"):
        original = args.original / f"thermal-{brain}"
        rerun = args.rerun / brain
        stage = read(original / "education.json")["Selected"]
        exact = {}
        for arm in ("factual", "exposure", "swapped"):
            for name in (f"{arm}-{stage:03}.json", f"{arm}.wal"):
                reference = digest(original / name)
                observed = digest(rerun / name)
                assert reference == observed, (brain, name, reference, observed)
                exact[name] = reference
        rows = {}
        filenames = (
            "education.json", "held-summary.json", "held-parent.json", "held-factual.json", "held-exposure.json",
            "held-swapped.json", "native-rollout-2.json", "native-rollout-4.json", "nuisance.json",
            "change-sensor-0.json", "change-sensor-1.json", "cut-both-readouts.json",
            "cut-left-readout.json", "cut-right-readout.json", "cut-product-readouts.json",
            "single-cognitive-port-factual.json", "single-cognitive-port-parent.json",
        )
        for name in filenames:
            rows[name] = compare(read(original / name), read(rerun / name), name)
        results[brain] = {"checkpoint_and_wal_sha256": exact, "max_delta_by_record": rows}
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

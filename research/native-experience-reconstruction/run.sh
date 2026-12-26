#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
output="$(realpath -m "${1:?fresh output directory}")"
parent="$(realpath "${2:?verified package history directory}")"
arm="${3:?A, B, C, D or E}"
case "$arm" in A|B|C|D|E) ;; *) exit 2 ;; esac
export TEMPORAL=0 JOINT=1 GOTOOLCHAIN=local GOMAXPROCS="${GOMAXPROCS:-2}"
mkdir -p "$output/bin/$arm"
binary="$output/bin/$arm/experiment.test"
overlay="$output/bin/$arm/overlay.json"
python3 - "$root" "$overlay" "$arm" <<'PY'
from pathlib import Path
import json
import sys

root, overlay = map(Path, sys.argv[1:3])
arm = sys.argv[3]
enabled = {
    "distributedExperience": arm in "BE",
    "contextualExperience": arm in "DE",
    "connectVerifiedConsequence": arm in "CE",
}
files = {}
for target, flags in [
    ("learning/ordered_experience.go", ("distributedExperience", "contextualExperience")),
    ("activation/contribution.go", ("connectVerifiedConsequence",)),
]:
    source = root / "services/ai" / target
    code = source.read_text()
    for flag in flags:
        original = f"const {flag} = true"
        assert original in code
        code = code.replace(original, f"const {flag} = {str(enabled[flag]).lower()}")
    substitute = overlay.parent / source.name
    substitute.write_text(code)
    files[str(source)] = str(substitute)
overlay.write_text(json.dumps({"Replace": files}))
PY
cd "$root"
tags='horizon_universal_credit_experiment horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_native_credit_integration'
"${HORIZON_GO:-go}" test -tags "$tags" -overlay "$overlay" -c -o "$binary" ./services/ai/runtime
cd "$root/services/ai/runtime"
for brain in raw edge; do
  export HORIZON_CONTINUITY_PARENT="$parent/$brain/results-v2/D/final.json"
  export HORIZON_CONTINUITY_OUT="$output/$brain/$arm"
  mkdir -p "$HORIZON_CONTINUITY_OUT"
  if [[ ! -s "$HORIZON_CONTINUITY_OUT/results.json" ]] || ! grep -qx PASS "$HORIZON_CONTINUITY_OUT/run.log"; then
    "$binary" -test.run '^TestHorizonReconstruction$' -test.v > "$HORIZON_CONTINUITY_OUT/run.log" 2>&1
  fi
  "$binary" -test.run '^$' -test.bench '^BenchmarkHorizonReconstructionLearn$' -test.benchtime=20x -test.count=3 -test.benchmem > "$HORIZON_CONTINUITY_OUT/benchmark.log" 2>&1
done

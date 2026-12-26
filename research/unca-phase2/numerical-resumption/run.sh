#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$repo"
brain="${2:-raw}"
stage="${1:?build/audit/attrib/learn/replay/retention/bench}"
go="${HORIZON_GO:-go}"
out="${UNCA_OUT:?set an absolute output root}"
phase2="${HORIZON_PHASE2_PACKAGE:?set the verified Phase III phase2-assets location}"
snapshots="${HORIZON_PHASE2_SNAPSHOTS:?set the restored Phase II checkpoint location}"
base="${HORIZON_PHASE3_WORK:?set the reproduced Phase III root}"
case "$brain" in raw|edge) ;; *) exit 2 ;; esac
export GOTOOLCHAIN=local GOMAXPROCS="${GOMAXPROCS:-1}" TEMPORAL=0 JOINT=1
export HORIZON_PHASE3_PROTOCOL="$repo/research/native-intelligence-phase3"
export HORIZON_PHASE2_SELECTION_PROTOCOL="$repo/research/native-intelligence-phase2"
export HORIZON_PHASE2_FLUID_PROTOCOL="$HORIZON_PHASE2_SELECTION_PROTOCOL/precision"
export HORIZON_PHASE2_PROTOCOL="$HORIZON_PHASE2_SELECTION_PROTOCOL/contrasts"
export HORIZON_PHASE2_THERMAL="$repo/research/native-intelligence"
export HORIZON_PHASE2_SELECTION_PORTS="$phase2/evidence/independent/latest-runs/integrated-$brain/selection-populations.json"
export HORIZON_PHASE2_CAPABILITY="$snapshots/contrasts-$brain/meter-trained.json"
export HORIZON_PHASE2_PARENT="$phase2/baseline/checkpoints/$brain/factual-050.json"
export P2_PORTS="$phase2/baseline/checkpoints/$brain/ports.json"
export DC_FIX="$phase2/baseline/historical/fixtures"
export HORIZON_PHASE3_EDUCATION="$base/$brain/education"
export UNCA_SINGLE="$base/$brain/single/single-050.json"
export UNCA_PROTOCOL="$repo/research/unca-phase2/numerical-resumption"
export UNCA_BRAIN_OUT="$out/$brain"
if [[ "$stage" == retention-historical && -n "${4:-}" ]]; then
  suffix="-$4"
fi
export HORIZON_PHASE2_OUT="$UNCA_BRAIN_OUT/$stage${suffix:-}"
mkdir -p "$out" "$HORIZON_PHASE2_OUT"
bin="$out/runtime.test"
tags='horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment'
if [[ "$stage" == build ]]; then
  exec "$go" test -c -vet=off -tags "$tags" ./services/ai/runtime -o "$bin"
fi
(cd "$UNCA_PROTOCOL" && sha256sum -c FROZEN.sha256) > "$HORIZON_PHASE2_OUT/panel-integrity.log"
measure="$repo/research/unca-phase2/sensor-to-knowledge/run_measured.py"
cd services/ai/runtime
case "$stage" in
audit) pattern='^TestUNCANumericalAudit$' ;;
attrib) pattern='^TestUNCANumerical(Receipts|Attribution)$' ;;
learn) pattern='^TestUNCANumericalLearning$' ;;
replay) pattern='^TestUNCANumerical(Replay|ReceiptEvidenceMatchesWAL)$' ;;
retention) pattern='^TestUNCANumerical(Retention|LearnedParameterIntervention)$' ;;
retention-historical)
   export DC_CHECK="${3:?set restored checkpoint}" DC_OUT="$HORIZON_PHASE2_OUT"
   pattern='^TestDC(Historical|AERetention)$'
   ;;
bench)
  exec python3 "$measure" "$HORIZON_PHASE2_OUT/go.log" "$bin" -test.run '^$' -test.bench '^BenchmarkUNCANumerical$' -test.benchmem -test.benchtime 25x -test.count 3 ;;
*) exit 2 ;;
esac
python3 "$measure" "$HORIZON_PHASE2_OUT/go.log" "$bin" -test.v -test.run "$pattern" -test.timeout 24m
rg -q '^=== RUN ' "$HORIZON_PHASE2_OUT/go.log"
if rg -q '^--- SKIP' "$HORIZON_PHASE2_OUT/go.log"; then
  cat "$HORIZON_PHASE2_OUT/go.log"
  exit 1
fi
tail -12 "$HORIZON_PHASE2_OUT/go.log"

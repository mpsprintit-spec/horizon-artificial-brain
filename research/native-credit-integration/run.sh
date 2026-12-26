#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
brain="${2:-raw}"
case "$brain" in raw|edge) ;; *) exit 2 ;; esac
stage="${1:?build, integrate, retain, audit, controls, replay, bench}"
export GOTOOLCHAIN=local GOMAXPROCS="${GOMAXPROCS:-1}" TEMPORAL=0 JOINT=1
phase2="${HORIZON_PHASE2_PACKAGE:?verified Phase III phase2-assets}"
snapshots="${HORIZON_PHASE2_SNAPSHOTS:?restored Phase II snapshots}"
base="${HORIZON_PHASE3_WORK:?recovered Phase III checkpoints}"
out="${HORIZON_CREDIT_OUT:?absolute output root}"
go="${HORIZON_GO:-go}"
export HORIZON_CREDIT_BASE="${HORIZON_CREDIT_STARTS:?directory holding raw.json and edge.json}/$brain.json"
export HORIZON_CREDIT_PROTOCOL="$repo/research/native-credit-integration"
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
export HORIZON_PHASE2_OUT="$UNCA_BRAIN_OUT/$stage"
mkdir -p "$HORIZON_PHASE2_OUT"
bin="$out/runtime.test"
cd "$repo"
if [[ "$stage" == build ]]; then
  tags='horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment horizon_native_credit_integration'
  exec "$go" test -c -vet=off -tags "$tags" ./services/ai/runtime -o "$bin"
fi
(cd "$HORIZON_CREDIT_PROTOCOL" && sha256sum -c FROZEN.sha256) > "$HORIZON_PHASE2_OUT/panel-integrity.log"
measure="$repo/research/unca-phase2/sensor-to-knowledge/run_measured.py"
cd services/ai/runtime
case "$stage" in
  integrate) pattern='^TestNativeCreditIntegration$' ;;
  retain) pattern='^TestNativeCreditRetention$' ;;
  audit) pattern='^TestNativeCreditAudit$' ;;
  replay) pattern='^TestNativeCreditReplay$' ;;
  controls) pattern='^TestNativeCreditControls$' ;;
  bench) exec python3 "$measure" "$HORIZON_PHASE2_OUT/go.log" "$bin" -test.run '^$' -test.bench '^BenchmarkNativeCredit$' -test.benchmem -test.benchtime 30x -test.count 3 ;;
  *) exit 2 ;;
esac
python3 "$measure" "$HORIZON_PHASE2_OUT/go.log" "$bin" -test.run "$pattern" -test.v -test.timeout 18m
rg -q '^--- PASS:' "$HORIZON_PHASE2_OUT/go.log"
tail -14 "$HORIZON_PHASE2_OUT/go.log"

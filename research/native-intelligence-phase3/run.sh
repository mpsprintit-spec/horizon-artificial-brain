#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
phase2="${HORIZON_PHASE2_PACKAGE:?set the extracted and verified Phase II package root}"
snapshots="${HORIZON_PHASE2_SNAPSHOTS:?set the directory with restored Phase II snapshots}"
work="${HORIZON_PHASE3_WORK:?set a new absolute output root}"
go="${HORIZON_GO:-go}"
stage="${1:?build, baseline, education, panel, retention, bench, or replay}"
brain="${2:-raw}"
case "$brain" in raw|edge) ;; *) exit 2 ;; esac
export GOTOOLCHAIN=local GOMAXPROCS="${GOMAXPROCS:-1}" TEMPORAL=0 JOINT=1
export HORIZON_PHASE3_PROTOCOL="$repo/research/native-intelligence-phase3"
export HORIZON_PHASE2_SELECTION_PROTOCOL="$repo/research/native-intelligence-phase2"
export HORIZON_PHASE2_FLUID_PROTOCOL="$HORIZON_PHASE2_SELECTION_PROTOCOL/precision"
export HORIZON_PHASE2_PROTOCOL="$HORIZON_PHASE2_SELECTION_PROTOCOL/contrasts"
export HORIZON_PHASE2_THERMAL="$repo/research/native-intelligence"
export HORIZON_PHASE2_SELECTION_PORTS="$phase2/evidence/independent/latest-runs/integrated-$brain/selection-populations.json"
export HORIZON_PHASE2_PARENT="$phase2/baseline/checkpoints/$brain/factual-050.json"
export HORIZON_PHASE2_CAPABILITY="$snapshots/contrasts-$brain/meter-trained.json"
export P2_PORTS="$phase2/baseline/checkpoints/$brain/ports.json"
export DC_FIX="$phase2/baseline/historical/fixtures"
export PHASE3_FLUID_SNAPSHOT="$snapshots/precision-$brain/fluid-factual-025.json"
export PHASE3_FLUID_WAL="$phase2/evidence/experiment/precision-$brain/fluid-factual.wal"
export HORIZON_PHASE2_OUT="$work/$brain/$stage"
export HORIZON_PHASE3_EDUCATION="$work/$brain/education"
mkdir -p "$work"
cd "$repo"
bin="$work/runtime.test"
tags='horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment'
if [[ "$stage" == build ]]; then
  "$go" test -c -vet=off -tags "$tags" ./services/ai/runtime -o "$bin"
  exit
fi
mkdir -p "$HORIZON_PHASE2_OUT"
(cd "$HORIZON_PHASE3_PROTOCOL" && sha256sum -c FROZEN.sha256) > "$HORIZON_PHASE2_OUT/panel-integrity.log"
measure="$repo/research/unca-phase2/sensor-to-knowledge/run_measured.py"
cd services/ai/runtime
case "$stage" in
 baseline) pattern='^TestHorizonPhase3Baseline$' ;;
 education) pattern='^TestHorizonPhase3Education$' ;;
 panel) pattern='^TestHorizonPhase3Panel$' ;;
 single) pattern='^TestHorizonPhase3SingleCycle$' ;;
 replay) pattern='^TestHorizonPhase3Replay$' ;;
 retention|retention-immediate|retention-delay|retention-single)
   export DC_CHECK="${3:?set checkpoint}" DC_OUT="$HORIZON_PHASE2_OUT"
   pattern='^TestDC(Historical|AERetention)$'
   ;;
 bench)
   python3 "$measure" "$HORIZON_PHASE2_OUT/bench.log" "$bin" -test.run '^$' -test.bench '^BenchmarkHorizonPhase3' -test.benchmem -test.benchtime 30x -test.count 3
   exit
   ;;
 *) exit 2 ;;
esac
python3 "$measure" "$HORIZON_PHASE2_OUT/go.log" "$bin" -test.v -test.run "$pattern" -test.timeout 24m
rg -q '^=== RUN ' "$HORIZON_PHASE2_OUT/go.log"
if rg -q '^--- SKIP' "$HORIZON_PHASE2_OUT/go.log"; then
  cat "$HORIZON_PHASE2_OUT/go.log"
  exit 1
fi
tail -12 "$HORIZON_PHASE2_OUT/go.log"

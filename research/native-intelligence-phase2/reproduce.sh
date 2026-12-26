#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
proto="$repo/research/native-intelligence-phase2"
work="${HORIZON_PHASE2_WORK:?set a new absolute output path}"
assets="${HORIZON_PHASE2_ASSETS:?set the absolute directory containing checkpoints and historical fixtures}"
mode="${1:?build, baseline, initial, coverage, full-refit, precision, integrated, contrasts, final, retention, bench}"
brain="${2:-raw}"
go_exec="${HORIZON_GO:-go}"
tags='horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment'
export GOTOOLCHAIN=local GOMAXPROCS="${GOMAXPROCS:-1}" TEMPORAL=0 JOINT=1
export HORIZON_PHASE2_THERMAL="$repo/research/native-intelligence"
export P2_PORTS="$assets/checkpoints/$brain/ports.json"
export HORIZON_PHASE2_PARENT="$assets/checkpoints/$brain/factual-050.json"
export HORIZON_PHASE2_SELECTION_PROTOCOL="$proto"
export HORIZON_PHASE2_SELECTION_PORTS="$work/integrated-$brain/selection-populations.json"
export HORIZON_PHASE2_FLUID_PROTOCOL="$proto/precision"
export DC_FIX="$assets/historical/fixtures"
mkdir -p "$work"
bin="$work/runtime.test"

cd "$repo"
if [[ "$mode" = build ]]; then
  "$go_exec" test -c -vet=off -tags "$tags" ./services/ai/runtime -o "$bin"
  exit
fi
case "$brain" in raw|edge) ;; *) exit 2 ;; esac

measure="$repo/research/unca-phase2/sensor-to-knowledge/run_measured.py"
cd services/ai/runtime
run() {
  python3 "$measure" "$HORIZON_PHASE2_OUT/$1.log" "$bin" -test.v -test.run "$2" -test.timeout 20m
  rg -q '^=== RUN ' "$HORIZON_PHASE2_OUT/$1.log"
  if rg -q '^--- SKIP' "$HORIZON_PHASE2_OUT/$1.log"; then
    cat "$HORIZON_PHASE2_OUT/$1.log"
    exit 1
  fi
}
stage() { run "$1" "^TestHorizonPhase2$1$"; }

export HORIZON_PHASE2_PROTOCOL="$proto"
export HORIZON_PHASE2_OUT="$work/$mode-$brain"
export HORIZON_PHASE2_REFIT=curriculum
case "$mode" in
  coverage|full-refit) export HORIZON_PHASE2_PROTOCOL="$proto/coverage" ;;
  precision|bench) export HORIZON_PHASE2_PROTOCOL="$proto/precision" ;;
  contrasts|final) export HORIZON_PHASE2_PROTOCOL="$proto/contrasts" ;;
esac
case "$mode" in
  full-refit) export HORIZON_PHASE2_REFIT=full-refit ;;
  precision|integrated|contrasts|final|bench) export HORIZON_PHASE2_REFIT=sparse-precision ;;
esac
mkdir -p "$HORIZON_PHASE2_OUT"
(cd "$HORIZON_PHASE2_PROTOCOL" && sha256sum -c FROZEN.sha256) > "$HORIZON_PHASE2_OUT/manifest.log"
selected() {
  python3 -c 'import json, sys; print("%03d" % json.load(open(sys.argv[1]))["Selected"])' "$1"
}
hydraulic="$work/precision-$brain/fluid-education.json"

case "$mode" in
  baseline) stage Baseline ;;
  initial|coverage|full-refit|precision)
    stage FluidEducation
    stage FluidHeld
    stage FluidRecovery
    ;;
  integrated)
    export HORIZON_PHASE2_CAPABILITY="$work/precision-$brain/fluid-factual-$(selected "$hydraulic").json"
    if [[ "${3:-all}" == selection ]]; then
      stage Selection
    else
      stage CoupledEducation
      stage CoupledHeld
      stage CoupledRecovery
      stage Meter
      stage Selection
    fi
    ;;
  contrasts)
    export HORIZON_PHASE2_CAPABILITY="$work/integrated-$brain/selection-local.json"
    stage CoupledEducation
    stage CoupledHeld
    stage CoupledRecovery
    relationship="$HORIZON_PHASE2_OUT/coupled-relationship-education.json"
    export HORIZON_PHASE2_CAPABILITY="$HORIZON_PHASE2_OUT/coupled-relationship-$(selected "$relationship").json"
    stage Meter
    ;;
  final)
    export HORIZON_PHASE2_CAPABILITY="${3:?exact cumulative snapshot}"
    stage Cumulative
    ;;
  retention)
    export DC_CHECK="${3:?absolute snapshot}" DC_OUT="$work/retention-$brain-${4:?output label}"
    export HORIZON_PHASE2_OUT="$DC_OUT"
    mkdir -p "$DC_OUT"
    run go '^TestDC(Historical|AERetention)$'
    ;;
  bench)
    export HORIZON_HEAT_PROTOCOL="$HORIZON_PHASE2_THERMAL" HORIZON_HEAT_OUT="$HORIZON_PHASE2_OUT"
    factual="$work/precision-$brain/fluid-factual-$(selected "$hydraulic").json"
    for state in baseline factual; do
      source="$HORIZON_PHASE2_PARENT"
      if [[ "$state" == factual ]]; then source="$factual"; fi
      HORIZON_PHASE2_PARENT="$source" HORIZON_HEAT_PARENT="$source"         python3 "$measure" "$HORIZON_PHASE2_OUT/$state.log" "$bin" -test.run '^$'         -test.bench '^BenchmarkHorizon(Phase2(Fluid|Cognitive|ThermalCognitive)|HeatNative)$'         -test.benchmem -test.benchtime 50x -test.count 3
    done
    stage_input="$work/precision-$brain/fluid-factual-016.json"
    HORIZON_PHASE2_PARENT="$stage_input" python3 "$measure" "$HORIZON_PHASE2_OUT/learning.log"       "$bin" -test.run '^$' -test.bench '^BenchmarkHorizonPhase2Learning$' -test.benchmem -test.benchtime 3x
    ;;
  *) exit 2 ;;
esac

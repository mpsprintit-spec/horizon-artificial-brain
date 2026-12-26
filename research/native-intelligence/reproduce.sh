#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/../.." && pwd)"
proto="$repo/research/native-intelligence"
work="${HORIZON_WORK:?use one new absolute output directory}"
brain="${2:-raw}"
mode="${1:?build, education, held, delay, recovery, retention, benchmark}"
go_exec="${HORIZON_GO:-go}"
tags='horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment'
export GOMAXPROCS="${GOMAXPROCS:-1}" TEMPORAL=0 JOINT=1 GOTOOLCHAIN=local
export HORIZON_HEAT_PROTOCOL="$proto"
mkdir -p "$work"
binary="$work/runtime.test"
(cd "$proto" && sha256sum -c FROZEN.sha256)

cd "$repo"
if [[ "$mode" == build ]]; then
  "$go_exec" test -c -vet=off -tags "$tags" ./services/ai/runtime -o "$binary"
  exit
fi

case "$brain" in raw|edge) ;; *) exit 2 ;; esac
original="${HORIZON_INPUT_ROOT:?absolute path of the verified 19bac022 files}"
export HORIZON_HEAT_PARENT="$original/checkpoints/$brain/parent.json"
export P2_PORTS="$original/checkpoints/$brain/ports.json"
export HORIZON_HEAT_OUT="$work/$brain"
export DC_FIX="${HORIZON_FIXTURES:?absolute path of the verified a3d7643 fixture directory}"
mkdir -p "$HORIZON_HEAT_OUT"
measure="$repo/research/unca-phase2/sensor-to-knowledge/run_measured.py"

run() {
  python3 "$measure" "$1" "$binary" -test.v -test.run "$2" -test.timeout 20m
  grep -q '^=== RUN ' "$1"
}

cd services/ai/runtime
case "$mode" in
  education)
    for arm in factual exposure swapped; do
      if [[ -e "$HORIZON_HEAT_OUT/$arm.wal" ]]; then
        echo "Use a fresh HORIZON_WORK to replay education." >&2
        exit 2
      fi
    done
    run "$HORIZON_HEAT_OUT/education.log" '^TestHorizonHeatEducation$'
    ;;
  held|delay|recovery)
    case "$mode" in
      held) selector='^TestHorizonHeatHeld$' ;;
      delay) selector='^TestHorizonHeatRestoreAndDelay$' ;;
      recovery) selector='^TestHorizonHeat(InputRoundtrip|JournalRecovery|RetentionAtNativeTime)$' ;;
    esac
    run "$HORIZON_HEAT_OUT/$mode.log" "$selector"
    ;;
  retention)
    selected="$(python3 -c 'import json, sys; print("%03d" % json.load(open(sys.argv[1]))["Selected"])' "$HORIZON_HEAT_OUT/education.json")"
    for state in parent factual delayed-parent delayed-factual; do
      export DC_OUT="$work/retention-$brain-$state"
      case "$state" in
        parent) export DC_CHECK="$HORIZON_HEAT_PARENT" ;;
        factual) export DC_CHECK="$HORIZON_HEAT_OUT/$state-$selected.json" ;;
        *) export DC_CHECK="$HORIZON_HEAT_OUT/$state.json" ;;
      esac
      mkdir -p "$DC_OUT"
      run "$DC_OUT/go.log" '^TestDC(Historical|AERetention)$'
    done
    ;;
  benchmark)
    selected="$(python3 -c 'import json, sys; print("%03d" % json.load(open(sys.argv[1]))["Selected"])' "$HORIZON_HEAT_OUT/education.json")"
    python3 "$measure" "$HORIZON_HEAT_OUT/bench-learning.log" "$binary" -test.run '^$' \
      -test.bench '^BenchmarkHorizonHeatLearning$' -test.benchmem -test.benchtime 3x
    for state in parent factual; do
      source="$HORIZON_HEAT_PARENT"
      if [[ "$state" == factual ]]; then source="$HORIZON_HEAT_OUT/$state-$selected.json"; fi
      HORIZON_HEAT_PARENT="$source" python3 "$measure" "$HORIZON_HEAT_OUT/bench-$state.log" "$binary" \
        -test.run '^$' -test.bench '^BenchmarkHorizonHeat(Native|CognitiveCycle)$' -test.benchmem -test.benchtime 50x -test.count 3
    done
    ;;
  *) exit 2 ;;
esac

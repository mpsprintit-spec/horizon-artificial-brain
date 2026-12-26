#!/usr/bin/env bash
set -euo pipefail

repository="$(cd "$(dirname "$0")/../.." && pwd)"
input="${HORIZON_INPUT_ROOT:?absolute path to the verified and unpacked 19bac022 archive}"
fixtures="${HORIZON_FIXTURES:?absolute path to the verified fixtures from a3d7643}"
runtime_go="${HORIZON_GO:-go}"
build="${HORIZON_BUILD_ROOT:?absolute path to a build and results directory}"
mode="${1:?build, history, freeze, main, exposure, calibrate, interference, retention, acknowledge, or measure}"
brain="${2:-raw}"
case "$brain" in raw|edge) ;; *) exit 2 ;; esac
tags='horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment'
export GOMAXPROCS="${GOMAXPROCS:-1}" TEMPORAL=0 JOINT=1 GOTOOLCHAIN=local
export DC_FIX="$fixtures" P2_GROUNDED="$input/checkpoints/$brain/parent.json"
export P2_PORTS="$input/checkpoints/$brain/ports.json"
export HORIZON_SENSOR_EDUCATION="$input/checkpoints/$brain"
export HORIZON_SENSOR_PANEL="$input/evidence/sensor-fast-$brain/panel.json"
export P2_NATIVE_OUT="$build/outputs/$brain-v2"
mkdir -p "$P2_NATIVE_OUT" "$build/outputs/$brain"
binary="$build/runtime.test"
measure="$repository/research/unca-phase2/sensor-to-knowledge/run_measured.py"
run_test() {
  local log="$1" filter="$2"
  python3 "$measure" "$log" "$binary" -test.v -test.run "$filter" -test.timeout 30m
  grep -q '^=== RUN ' "$log"
}

cd "$repository"
if [[ "$mode" == build ]]; then
  "$runtime_go" test -c -vet=off -tags "$tags" ./services/ai/runtime -o "$binary"
  exit
fi
if [[ "$mode" == history ]]; then
  dialogue="$build/isolated-dialogue"
  python3 scripts/prepare_grounded_dialogue.py --state "$dialogue"
  export HORIZON_DIALOGUE_MODEL="$dialogue" HORIZON_DIALOGUE_FINAL_CASES="$dialogue/evaluation.json"
  export HORIZON_DIALOGUE_RESULTS="$build/outputs/pr50"
  cd services/ai/runtime
  run_test "$build/outputs/pr49.log" '^TestNativeComposition(SealedCurriculum|ReplayRestoreAndNextThought|OrdinaryObservationsAndThoughtRetainSkill|AmbiguousStaleAndUnknownAreReadOnly)$'
  run_test "$build/outputs/pr50.log" '^TestGroundedDialogue(FreshEvaluation|PersistenceContextAndSynapticAblation|MeaningSynapticAblation)$'
  exit
fi
cd services/ai/runtime
case "$mode" in
  freeze)
    python3 "$repository/research/native-interaction/inventory.py" "$P2_GROUNDED" "$P2_PORTS" "$build/outputs/$brain/inventory.json"
    for HORIZON_INTERACTION_COHORT in parent observed-action; do
      export HORIZON_INTERACTION_COHORT
      run_test "$P2_NATIVE_OUT/freeze-$HORIZON_INTERACTION_COHORT.log" '^TestHorizonInteractionFreeze$'
    done
    (cd "$P2_NATIVE_OUT" && sha256sum panel-parent.json panel-observed-action.json > panel.sha256)
    ;;
  main|exposure)
    (cd "$P2_NATIVE_OUT" && sha256sum -c panel.sha256)
    export HORIZON_INTERACTION_COHORT=parent
    if [[ "$mode" == exposure ]]; then export HORIZON_INTERACTION_COHORT=observed-action; fi
    export HORIZON_INTERACTION_SHARD="${3:-0}" HORIZON_INTERACTION_SHARDS="${4:-3}"
    run_test "$P2_NATIVE_OUT/$mode-$HORIZON_INTERACTION_SHARD.log" '^TestHorizonInteractionActual$'
    ;;
  calibrate)
    run_test "$P2_NATIVE_OUT/calibration.log" '^TestHorizonInteraction(ActivityContract|ReaderCalibration|CheckpointCost)$'
    ;;
  interference)
    run_test "$P2_NATIVE_OUT/interference.log" '^TestHorizonInteractionInterference$'
    ;;
  retention)
    output="$P2_NATIVE_OUT"
    mkdir -p "$build/checkpoints"
    delayed="$build/checkpoints/$brain-delayed.json"
    gzip -cd "$HORIZON_SENSOR_EDUCATION/observed-action/post-delay.json.gz" > "$delayed"
    python3 - "$delayed" "$HORIZON_SENSOR_EDUCATION/observed-action/post-delay.manifest.json" <<'PY'
import hashlib, json, pathlib, sys
restored, manifest = map(pathlib.Path, sys.argv[1:])
raw = restored.read_bytes()
metadata = json.loads(manifest.read_bytes())
assert len(raw) == metadata["uncompressed_bytes"]
assert hashlib.sha256(raw).hexdigest() == metadata["uncompressed_sha256"]
PY
    for state in parent observed-action delayed; do
      export P2_NATIVE_OUT="$output/retention-$state"
      mkdir -p "$P2_NATIVE_OUT"
      case "$state" in
        parent) export P2_RETENTION="$P2_GROUNDED" ;;
        observed-action) export P2_RETENTION="$HORIZON_SENSOR_EDUCATION/observed-action/checkpoint.json" ;;
        delayed) export P2_RETENTION="$delayed" ;;
      esac
      export DC_OUT="$P2_NATIVE_OUT" DC_CHECK="$P2_RETENTION"
      run_test "$P2_NATIVE_OUT/go.log" '^TestDCHistorical$'
      if [[ "$state" == observed-action ]]; then
        run_test "$P2_NATIVE_OUT/ae-go.log" '^TestDCAERetention$'
      fi
    done
    export P2_NATIVE_OUT="$output"
    run_test "$P2_NATIVE_OUT/historical-apparatus.log" '^TestUNCASensorHistoricalPanels$'
    ;;
  acknowledge)
    run_test "$P2_NATIVE_OUT/acknowledge.log" '^(TestUNCASensor(Acknowledgements|PulseCuts)|TestHorizonInteractionConsumption)$'
    ;;
  measure)
    for arm in A_process B_cognitive B_cognitive_traced 'V6_read|V6_activation|Recurrent_support|Assessment'; do
      name="${arm%%|*}"
      python3 "$measure" "$P2_NATIVE_OUT/bench-$name.log" "$binary" -test.run '^$' \
        -test.bench "^BenchmarkHorizonInteraction$/^($arm)$" -test.benchmem -test.benchtime 20x -test.count 3
      grep -q '^BenchmarkHorizonInteraction/' "$P2_NATIVE_OUT/bench-$name.log"
    done
    ;;
  *) exit 2 ;;
esac

#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
protocol="$repo/research/autonomous-knowledge-discovery"
stage="${1:?build, train, held, positive-train, positive-held, reversal or retention}"
export GOTOOLCHAIN=local GOMAXPROCS="${GOMAXPROCS:-1}" TEMPORAL=0 JOINT=1
bin="${HORIZON_DISCOVERY_BIN:?absolute path to compiled runtime tests}"
go="${HORIZON_GO:-go}"
if [[ "$stage" == build ]]; then
  cd "$repo"
  tags='horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment horizon_native_credit_integration'
  if [[ "${HORIZON_EXPLICIT_CONTROL_BUILD:-0}" == 1 ]]; then tags="$tags horizon_discovery_explicit_control"; fi
  exec "$go" test -c -vet=off -tags "$tags" ./services/ai/runtime -o "$bin"
fi
export HORIZON_DISCOVERY_PROTOCOL="$protocol"
out="${HORIZON_DISCOVERY_OUT:?absolute result directory for one Brain}"
mkdir -p "$out"
(cd "$protocol" && sha256sum -c FROZEN.sha256) > "$out/panel-integrity-$stage.log"
case "$stage" in
  train) pattern='TestAutonomousKnowledgeDiscovery' ;;
  held) pattern='TestAutonomousKnowledgeDiscoveryHeld' ;;
  matched-control) pattern='TestAutonomousKnowledgeDiscoveryMatchedControl' ;;
  reproduce) pattern='TestAutonomousKnowledgeDiscoveryReproduce' ;;
  positive-train) pattern='TestAutonomousKnowledgeDiscoveryPositiveTrain' ;;
  positive-held) pattern='TestAutonomousKnowledgeDiscoveryPositiveHeld' ;;
  reversal) pattern='TestAutonomousKnowledgeDiscoveryNovelEvidence' ;;
  retention)
    pattern='TestAutonomousKnowledgeDiscoveryRetention'
    assets="${HORIZON_DISCOVERY_RETENTION_ASSETS:?prepared historical fixtures}"
    brain="${2:?raw or edge}"
    phase2="$assets/phase3/phase2-assets"
    export HORIZON_PHASE2_SELECTION_PROTOCOL="$repo/research/native-intelligence-phase2"
    export HORIZON_PHASE2_FLUID_PROTOCOL="$HORIZON_PHASE2_SELECTION_PROTOCOL/precision"
    export HORIZON_PHASE2_PROTOCOL="$HORIZON_PHASE2_SELECTION_PROTOCOL/contrasts"
    export HORIZON_PHASE2_THERMAL="$repo/research/native-intelligence"
    export HORIZON_PHASE2_SELECTION_PORTS="$phase2/evidence/independent/latest-runs/integrated-$brain/selection-populations.json"
    export HORIZON_PHASE2_CAPABILITY="$assets/phase2-restored/contrasts-$brain/meter-trained.json"
    export HORIZON_PHASE2_PARENT="$phase2/baseline/checkpoints/$brain/factual-050.json"
    export P2_PORTS="$phase2/baseline/checkpoints/$brain/ports.json"
    export DC_FIX="$phase2/baseline/historical/fixtures"
    export HORIZON_PHASE3_PROTOCOL="$repo/research/native-intelligence-phase3"
    export HORIZON_PHASE3_EDUCATION="$assets/phase3-work/$brain/education"
    export UNCA_SINGLE="$assets/phase3-work/$brain/single/single-050.json"
    export UNCA_PROTOCOL="$repo/research/unca-phase2/numerical-resumption"
    export UNCA_BRAIN_OUT="$out"
    export HORIZON_CREDIT_PROTOCOL="$repo/research/native-credit-integration"
    export HORIZON_PHASE2_OUT="$out/retention"
    (cd "$HORIZON_CREDIT_PROTOCOL" && sha256sum -c FROZEN.sha256) > "$out/historical-panel-integrity.log"
    ;;
  *) exit 2 ;;
esac
cd "$repo/services/ai/runtime"
mode="${HORIZON_DISCOVERY_RETENTION_MODE:-candidate}"
if [[ "$stage" != retention ]]; then mode=run; fi
measure="$repo/research/unca-phase2/sensor-to-knowledge/run_measured.py"
log="$out/$stage-$mode.log"
python3 "$measure" "$log" "$bin" -test.run "^$pattern\$" -test.v -test.timeout 30m
tail -n 15 "$log"

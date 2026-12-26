#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
step="${1:?build, initial, train, held, transfer, readers, context, reproduce, baseline, retention}"
export HORIZON_IDT_PANELS="$repo/research/information-differentiation/panels.json"
export HORIZON_DISCOVERY_PROTOCOL="$repo/research/autonomous-knowledge-discovery"
export GOTOOLCHAIN=local GOMAXPROCS="${GOMAXPROCS:-2}" TEMPORAL=0 JOINT=1
export HORIZON_DISCOVERY_BIN="${HORIZON_IDT_BIN:?absolute path for compiled runtime binary}"
(
  cd "$(dirname "$HORIZON_IDT_PANELS")"
  sha256sum -c FROZEN.sha256
)
discovery="$HORIZON_DISCOVERY_PROTOCOL/run.sh"
case "$step" in
  build) exec bash "$discovery" build ;;
  initial) pattern=Initial ;;
  train) pattern=Train ;;
  held) pattern=Held ;;
  transfer) pattern=Transfer ;;
  readers) pattern=HistoricalReaders ;;
  context) pattern=Context ;;
  reproduce) pattern=Reproduce ;;
  baseline|retention)
    output="${HORIZON_IDT_OUT:?result path}"
    export HORIZON_DISCOVERY_BASE="${HORIZON_IDT_PARENT:?phase I factual checkpoint}"
    export HORIZON_DISCOVERY_OUT="$output"
    export HORIZON_DISCOVERY_RETENTION_MODE=baseline
    if [[ "$step" == retention ]]; then
      mkdir -p "$output/C"
      ln -s "${HORIZON_IDT_EDUCATED:?absolute path for guided final checkpoint}" "$output/C/stage-400.json"
      printf '{"C":400}\n' > "$output/selected-stages.json"
      HORIZON_DISCOVERY_RETENTION_MODE=candidate exec bash "$discovery" retention "${2:?raw or edge}"
    fi
    exec bash "$discovery" retention "${2:?raw or edge}"
    ;;
  *) exit 2 ;;
esac
cd "$repo/services/ai/runtime"
exec "$HORIZON_IDT_BIN" -test.run "^TestHorizonInformation${pattern}\$" -test.v -test.timeout 25m

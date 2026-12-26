#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$root/../.." && pwd)"
export HORIZON_STATE_INQUIRY_PROTOCOL="$root"
export HORIZON_GAP_PANEL="$repo/research/knowledge-gap-phase-i/panel.json"
export HORIZON_IDT_PANELS="$repo/research/information-differentiation/panels.json"
export GOTOOLCHAIN=local TEMPORAL=0 JOINT=1 GOMAXPROCS="${GOMAXPROCS:-2}"
export HORIZON_IDT_BIN="${HORIZON_STATE_INQUIRY_BIN:?absolute path to Go test binary}"
step="${1:?build, education, held, replay, answers, diagnostic, adaptation, retention, language}"
if [[ "$step" == held || "$step" == answers || "$step" == diagnostic || "$step" == adaptation || "$step" == retention ]]; then
  (cd "$root" && sha256sum --status -c HELD.sha256)
fi
(cd "$root" && sha256sum --status -c FROZEN.sha256)
case "$step" in
  build) exec bash "$repo/research/information-differentiation/run.sh" build ;;
  education) test=Education ;;
  held) test=Held ;;
  replay) test=Replay ;;
  answers) test=Answers ;;
  diagnostic) test=Diagnostic ;;
  adaptation) test=Adaptation ;;
  retention) test=Retention ;;
  language) test=Language ;;
  *) exit 2 ;;
esac
cd "$repo/services/ai/runtime"
exec "$HORIZON_STATE_INQUIRY_BIN" -test.run "^TestHorizonStateInquiry$test\$" -test.v -test.timeout 45m

#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "$0")/../.." && pwd)"
phase="${1:?build, lineage, education, held, answer, diagnostics, replay, historical}"
export HORIZON_GAP_PANEL="$repo/research/knowledge-gap-phase-i/panel.json"
export HORIZON_IDT_PANELS="$repo/research/information-differentiation/panels.json"
export GOTOOLCHAIN=local TEMPORAL=0 JOINT=1 GOMAXPROCS="${GOMAXPROCS:-2}"
export HORIZON_IDT_BIN="${HORIZON_GAP_BIN:?absolute path to Go test binary}"
(cd "$(dirname "$HORIZON_GAP_PANEL")" && sha256sum -c FROZEN.sha256)
case "$phase" in
    build) exec bash "$repo/research/information-differentiation/run.sh" build ;;
    lineage) test=Lineage ;;
    education) test=Education ;;
    held) test=Held ;;
    answer) test=Answer ;;
    answer-quality) test=AnswerQuality ;;
    diagnostics) test=Diagnostics ;;
    replay) test=Replay ;;
    historical) test=Historical ;;
    historical-full) test=HistoricalFull ;;
    *) exit 2 ;;
esac
cd "$repo/services/ai/runtime"
exec "$HORIZON_GAP_BIN" -test.run "^TestHorizonKnowledgeGap$test\$" -test.v -test.timeout 30m

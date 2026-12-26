#!/usr/bin/env bash
set -euo pipefail
export CT_PROTOCOL
CT_PROTOCOL="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$CT_PROTOCOL/../.." && pwd)"
export TEMPORAL=0 JOINT=1 GOMAXPROCS="${GOMAXPROCS:-2}"
step="${1:?baseline, audit, education, replay, panel, or retention}"
(cd "$CT_PROTOCOL" && sha256sum --quiet -c FROZEN.sha256)
case "$step" in
 baseline|education|replay|panel|retention)
  case "$step" in
    baseline) name=Baseline ;;
    education) name=Education ;;
    replay) name=Replay ;;
    panel) name=Panel ;;
    retention) name=Retention ;;
  esac
  pattern="^TestHorizonCritical${name}\$"
  ;;
 audit)
  export HORIZON_CONTINUITY_PARENT="${CT_PARENT:?}"
  export HORIZON_CONTINUITY_OUT="${CT_OUT:?}/audit"
  pattern='^TestHorizonContinuity(Cognition|FeedbackOnly|ArchivedComposition)$'
  ;;
 *)
  exit 2
  ;;
esac
cd "$root/services/ai/runtime"
exec "${CT_BIN:?path to tagged runtime test binary}" -test.run "$pattern" -test.v -test.timeout 35m

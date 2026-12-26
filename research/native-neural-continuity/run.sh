#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
export TEMPORAL=0 JOINT=1 GOTOOLCHAIN=local GOMAXPROCS="${GOMAXPROCS:-2}"
export HORIZON_STATE_INQUIRY_BIN="${HORIZON_CONTINUITY_BIN:?absolute path of the Go test binary}"
export HORIZON_CONTINUITY_INQUIRY="$root/research/state-oriented-inquiry-phase-ii/education.json"
step="${1:?build, main, education-d, feedback-only, inquiry or interference}"
case "$step" in
  build) exec bash "$root/research/state-oriented-inquiry-phase-ii/run.sh" build ;;
  main) pattern='^TestHorizonContinuity(Education|Cognition|ArchivedComposition)$' ;;
  education-d) pattern='^TestHorizonContinuityEducation$/^D$' ;;
  feedback-only) pattern='^TestHorizonContinuityFeedbackOnly$' ;;
  inquiry) pattern='^TestHorizonContinuityInquiryPilot$' ;;
  interference) pattern='^TestHorizonContinuityInterference$' ;;
  *) exit 2 ;;
esac
cd "$root/services/ai/runtime"
exec "$HORIZON_CONTINUITY_BIN" -test.run "$pattern" -test.v -test.timeout 20m

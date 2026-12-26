#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: run-archived.sh INPUT_CHECKPOINT_DIRECTORY NEW_OUTPUT_DIRECTORY" >&2
    exit 2
fi
export UNCA_ARCHIVED_OUT
UNCA_ARCHIVED_OUT=$(realpath "$1")
mkdir "$2"
export UC_OUT
UC_OUT=$(realpath "$2")
for name in raw-calibration.json raw-arm-{0,1}.{json,wal} edge-calibration.json edge-arm-{0,1}.{json,wal}; do
    test -s "$UNCA_ARCHIVED_OUT/$name"
done
cd "$(dirname "$0")/../.."
exec "${GO:-go}" test -count=1 -vet=off -tags 'horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment' ./services/ai/runtime -run '^TestArchived(RawRetention|JointPaths|RawTransfer|EqualExposure)$' -v

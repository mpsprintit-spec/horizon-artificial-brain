#!/bin/bash
set -euo pipefail
W=$(realpath "$1")
D=$(realpath "$2")
export UC_OUT="$D/out" SINGLE_OUT="$D/out" CONT_OUT="$D/fixtures/cont" PROP_OUT="$D/fixtures/prop" RETSTREAM_PARENT="$D/fixtures/ret/grounded.json" HORIZON_LONG_ROOT="$D/fixtures/long"
export HORIZON_HISTORIC_S1="$W/l1-resume/sources/historical/source/source/source" HORIZON_HANDOFF_CORPUS="$W/l1-resume/l1-complete/dataset" GOCACHE="$D/cache"
export INPUT_PARENT="$CONT_OUT/contrast-candidate.json" BLOCK_CHECK="${BLOCK_CHECK:-$UC_OUT/factual.json}" BLOCK_OUT="$UC_OUT"
mkdir -p "$UC_OUT"
if [[ ! -f "$INPUT_PARENT" ]]; then
 mkdir -p "$D/fixtures"/{long,cont,prop,ret}
 cp -r "$W/network-audit/research/"{out,wide,source-81138.wal,source-81213.wal,source-81643.wal} "$D/fixtures/long/"
 cp "$W/horizon-propagation-consequence/out/benefit-candidate.json" "$PROP_OUT/"
 cp "$W/horizon-blind-link/out/grounded.json" "$RETSTREAM_PARENT"
 cp "$W/horizon-thought-continuation/out/contrast-candidate.json" "$INPUT_PARENT"
fi
cd "$(dirname "$0")/../.."
"$W/l1-resume/toolchain/go/bin/go" test -vet=off -count=1 -tags 'horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment' ./services/ai/runtime -run "$3" -v

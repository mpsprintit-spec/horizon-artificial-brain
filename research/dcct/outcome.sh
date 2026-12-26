#!/bin/bash
set -euo pipefail
export UNCA_ARCHIVED_OUT=$PWD/restore/inputs
export DC_ADAPTED=$PWD/artifacts/adaptation-v2
export DC_OUT=$PWD/artifacts/outcome
mkdir -p "$DC_OUT"
pids=()
for id in raw-parent raw-factual edge-parent edge-factual;do
  python3 support/measure.py "$DC_OUT/$id" tooling/dcct-runtime.test -test.v -test.run "^TestDCOutcome/$id$" & pids+=($!)
done
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
exit $rc

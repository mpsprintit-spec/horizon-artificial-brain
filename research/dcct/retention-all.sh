#!/bin/bash
set -euo pipefail
export DC_FIX=$PWD/fixtures
base=$PWD
rc=0
for arms in "parent factual swapped" "unbound unbound-swapped none wrong wrong-swapped"; do
  pids=()
  for kind in raw edge; do
    for arm in $arms; do
      export DC_CHECK=$base/artifacts/adaptation-v2/$kind/$arm.json
      if [[ "$arm" == parent ]]; then export DC_CHECK=$base/restore/inputs/$kind-calibration.json; fi
      export DC_OUT=$base/artifacts/retention-v2/$kind-$arm
      mkdir -p "$DC_OUT"
      (cd horizon/services/ai/runtime
       for test in Historical AERetention; do
          python3 "$base/support/measure.py" "$DC_OUT/$test" "$base/tooling/dcct-runtime.test" -test.v -test.run "^TestDC$test$"
       done) & pids+=($!)
    done
  done
  for pid in "${pids[@]}";do wait "$pid" || rc=1;done
done
exit $rc

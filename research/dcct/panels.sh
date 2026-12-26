#!/bin/bash
set -euo pipefail
export GO=$PWD/tooling/go/bin/go
export DC_FIX=$PWD/fixtures
export UNCA_ARCHIVED_OUT=$PWD/restore/inputs
export DC_OUT=$PWD/artifacts/$1
mkdir -p "$DC_OUT"
pids=()
case $1 in
  selection-v2|authentic-v2|adaptation-v2)
    for k in raw edge; do
      export DC_CHECK=$UNCA_ARCHIVED_OUT/$k-calibration.json
      pat="^TestDCAuthentic/$k$"
      if [[ $1 == adaptation-v2 ]];then pat="^TestDCAdapt/$k$";fi
      if [[ $1 == selection-v2 ]];then DC_OUT=$PWD/artifacts/$1/$k; mkdir -p "$DC_OUT"; pat='^TestDC(Selection|Cross)$'; fi
      python3 support/measure.py "$DC_OUT/$k" tooling/dcct-runtime.test -test.v -test.run "$pat" & pids+=($!)
    done;;
  regression)
    python3 support/measure.py "$DC_OUT/baseline-on-candidate" bash horizon/research/unca/run-archived.sh restore/inputs "$DC_OUT/exposure" & pids+=($!)
    (cd horizon; python3 ../support/measure.py "$DC_OUT/activation" "$GO" test ./services/ai/activation -count=1 -v) & pids+=($!)
    ;;
esac
rc=0
for pid in "${pids[@]}";do wait "$pid" || rc=1;done
exit $rc

#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
package="$(realpath "${1:?path to byte-verified package contents}")"
work="$(realpath -m "${2:?path to fresh results directory}")"
variant="${3:?raw or edge}"
[[ "$variant" == raw || "$variant" == edge ]]
mkdir -p "$work"
export CT_BIN="$work/critical.test"
export HORIZON_CONTINUITY_BIN="$CT_BIN"
export CT_HISTORY="$work/original-history"
mkdir -p "$CT_HISTORY/results-v2/D"
cp "$package/history/$variant/"{parent.json,archive-E.json} "$CT_HISTORY/"
cp "$package/history/$variant/results-v2/D/"{final.json,education.wal} "$CT_HISTORY/results-v2/D/"
export CT_PARENT="$CT_HISTORY/results-v2/D/final.json"
bash "$root/research/native-neural-continuity/run.sh" build
export CT_OUT="$work/baseline"
"$here/run.sh" baseline
"$here/run.sh" audit
for arm in A B C D E F comparison; do
  export CT_ARM="$arm" CT_OUT="$work/$arm"
  case "$arm" in
    A) export CT_CANDIDATE="$CT_PARENT" ;;
    comparison) export CT_CANDIDATE="$CT_HISTORY/archive-E.json" ;;
    *)
      "$here/run.sh" education
      export CT_CANDIDATE="$CT_OUT/stage-200.json"
      ;;
  esac
  arm_dir="$CT_OUT"
  export CT_OUT="$arm_dir/eval" CT_VIEW=rich CT_MODE=cold
  for split in development held; do
    export CT_SPLIT="$split"
    "$here/run.sh" panel
  done
  case "$arm" in
    A|D|E|F)
      for mode in answered no-answer verification unverified; do
        export CT_MODE="$mode"
        "$here/run.sh" panel
      done
      ;;
  esac
  if [[ "$arm" != comparison ]]; then
    export CT_OUT="$arm_dir/retention-check"
    "$here/run.sh" retention
  fi
  case "$arm" in
    C|D)
      export CT_OUT="$arm_dir/eval/basic" CT_VIEW=basic CT_MODE=cold
      "$here/run.sh" panel
      ;;
    E)
      for mode in ablated ablated-meter; do
        export CT_OUT="$arm_dir/eval/diagnostic" CT_VIEW=rich CT_MODE="$mode"
        "$here/run.sh" panel
      done
      ;;
  esac
  for stage in 040 100; do
    candidate="$arm_dir/stage-$stage.json"
    if [[ -f "$candidate" ]]; then
      export CT_CANDIDATE="$candidate" CT_SPLIT=development CT_VIEW=rich CT_MODE=cold
      export CT_OUT="$arm_dir/eval/$stage"
      "$here/run.sh" panel
    fi
  done
done

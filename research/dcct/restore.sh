#!/bin/bash
# Run from an extracted evidence package. Use a new path, never an official clone.
set -euo pipefail
root=$PWD
target=$(realpath -m "$1")
mode=${2:-check}
[[ "$mode" == check || "$mode" == full ]]
[[ ! -e "$target" ]]
sha256sum -c --quiet SHA256SUMS
mkdir -p "$target"
cd "$target"
git clone -q --no-local -b experiment/unca-work "$root/restore/Horizon-UNCA-work.git" horizon
git -C horizon bundle verify "$root/source/research.bundle"
git -C horizon fetch -q "$root/source/research.bundle" refs/heads/research/dcct-phase-ii:refs/heads/recovered
git -C horizon switch -q recovered
test "$(git -C horizon rev-parse HEAD)" = "$(cat "$root/source/REVISION")"
git -C horizon archive --format=tar.gz HEAD > from-git.tar.gz
mkdir from-source from-git
tar -xzf "$root/source/source.tar.gz" -C from-source
tar -xzf from-git.tar.gz -C from-git
diff -qr from-source from-git
mkdir -p tooling restore artifacts
ln -s "$(go env GOROOT)" tooling/go
cp -r "$root/restore/inputs" restore/
cp -r "$root/fixtures" .
cp -r horizon/research/dcct support
tags='horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment'
(cd horizon && go test -c -vet=off -tags "$tags" ./services/ai/runtime -o "$target/tooling/dcct-runtime.test")
export PYTHONDONTWRITEBYTECODE=1
if [[ "$mode" == full ]];then
    mkdir artifacts/controlled
    DC_OUT=$PWD/artifacts/controlled
    export DC_OUT
    (cd horizon; go test ./services/ai/activation -count=1 -run '^TestDC')
    bash support/benchmark.sh
    bash support/panels.sh regression
    bash support/panels.sh authentic-v2
    bash support/panels.sh adaptation-v2
    bash support/panels.sh selection-v2
    bash support/retention-all.sh
    bash support/outcome.sh
    bash support/collective.sh
else
    for d in "$root"/artifacts/*; do ln -s "$d" artifacts/; done
    mkdir smoke
    export DC_FIX="$PWD/fixtures"
    for k in raw edge; do
        cp "$root/artifacts/adaptation-v2/$k/factual.json" "smoke/$k.json"
        export DC_CHECK=$PWD/smoke/$k.json DC_OUT=$PWD/smoke/$k
        mkdir -p "$DC_OUT"
        (cd horizon/services/ai/runtime; "$target/tooling/dcct-runtime.test" -test.v -test.run '^TestDCHistorical$')
        for data in readers integrated one-cycle;do cmp "$DC_OUT/$data.json" "$root/artifacts/retention-v2/$k-factual/$data.json";done
    done
fi
python3 support/score.py
python3 support/endpoints.py
python3 support/compare.py artifacts/controlled/controlled.jsonl artifacts/collective/controlled.jsonl
for f in metrics/*.json;do
    if [[ "$mode" == full && "$f" == metrics/resources.json ]];then continue;fi
    cmp "$f" "$root/$f"
done
echo "Verified $(git -C horizon rev-parse HEAD) $mode"

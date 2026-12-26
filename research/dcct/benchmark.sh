#!/bin/bash
set -euo pipefail
export DC_OUT=$PWD/artifacts/benchmark
mkdir -p "$DC_OUT"
cd horizon
python3 ../support/measure.py "$DC_OUT/bench" ../tooling/go/bin/go test -run '^TestDC' -bench '^BenchmarkDCNative$' -benchmem -benchtime=1s -count=3 -cpu=1 -v ./services/ai/activation

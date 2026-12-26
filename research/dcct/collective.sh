#!/bin/bash
set -euo pipefail
export UNCA_ARCHIVED_OUT=$PWD/restore/inputs
export DC_OUT=$PWD/artifacts/collective
mkdir -p "$DC_OUT"
(cd horizon; python3 ../support/measure.py "$DC_OUT/activation" ../tooling/go/bin/go test -count=1 -v ./services/ai/activation)
python3 support/measure.py "$DC_OUT/convergence" tooling/dcct-runtime.test -test.v -test.run '^TestDCConvergence$'
base=$PWD
(cd horizon/services/ai/runtime; python3 "$base/support/measure.py" "$DC_OUT/checkpoint" "$base/tooling/dcct-runtime.test" -test.v -test.run '^Test(CheckpointRestoresOngoingRecurrentState|CheckpointV6PreservesCompleteNeuralStateAndSeparateAdapterSurfaces|CheckpointV7AuthenticatesBindingsAndEvidence|Gate7CheckpointRejectsTampering|EvidenceUncertaintyExpiredForecastCannotClaimCurrentConfidence|InquiryConsequencePersistsCausalOutcomeTrace)$')

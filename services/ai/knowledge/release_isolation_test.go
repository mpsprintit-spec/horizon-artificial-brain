package knowledge

import "testing"

func TestProductionRejectsArchivedPrototypeProposal(t *testing.T) {
	for _, strategy := range []string{NMetricCurriculumResearchV1, NSparsePrecisionResearchV1} {
		if err := validateNMetricProposal(&NMetricProposalConfig{
			Protocol: NMetricBoundedV1, Strategy: strategy, PreserveShared: true,
		}); err != nil {
			t.Fatalf("verified proposal %s rejected: %v", strategy, err)
		}
	}
	if err := validateNMetricProposal(&NMetricProposalConfig{
		Protocol: NMetricBoundedV1, Strategy: "full-refit-margin-research-v1", PreserveShared: true,
	}); err == nil {
		t.Fatal("archived margin prototype admitted")
	}
}

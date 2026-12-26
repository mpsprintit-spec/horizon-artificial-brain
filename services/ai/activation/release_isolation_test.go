package activation

import (
	"encoding/json"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// The archived experimental transport cannot be admitted as a learning
// contribution, and archived credit state cannot enter a production checkpoint.
func TestProductionRejectsExperimentalPulseCredit(t *testing.T) {
	e := NewEngine(k.NewBrain())
	now := time.Unix(100, 0).UTC()
	if err := e.CheckContribution("old-trace", "dcct-use", "", now); err == nil {
		t.Fatal("experimental pulse credit is still admitted")
	}
	for _, kind := range []string{"activation", "forecast"} {
		if err := e.CheckContribution("native-credit", kind, "", now); err != nil {
			t.Fatalf("native contribution %q rejected: %v", kind, err)
		}
	}
	if err := (StateSnapshot{}).ValidateNoExperimentalCredit(); err != nil {
		t.Fatal(err)
	}
	for _, payload := range []string{
		"\x7b\"dcct_status\":\x7b\"State\":\"pending\"}}",
		"\x7b\"dcct_receipts\":[\x7b\x7d]}",
		"\x7b\"dcct_expired\":[\x7b\x7d]}",
		"\x7b\"pending_contributions\":\x7b\"old\":\x7b\"dcct_witness\":\x7b\x7d}}}",
	} {
		var snapshot StateSnapshot
		if err := json.Unmarshal([]byte(payload), &snapshot); err != nil {
			t.Fatal(err)
		}
		if err := snapshot.ValidateNoExperimentalCredit(); err == nil {
			t.Fatalf("archived pulse state admitted: %s", payload)
		}
	}
}

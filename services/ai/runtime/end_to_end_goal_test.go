//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestHorizonEndToEndGoalInterference(t *testing.T) {
	parent, out := os.Getenv("HORIZON_PHASE4_SENSOR_PARENT"), os.Getenv("HORIZON_PHASE4_GOAL_OUT")
	if parent == "" || out == "" {
		t.Skip("requires current checkpoints and standalone diagnostic output")
	}
	for _, name := range []string{"raw", "edge"} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			dir := filepath.Join(out, name)
			s1Check(t, os.MkdirAll(dir, 0700))
			path := filepath.Join(parent, name, "revised-final.json")
			brain := uncaLoad(t, path)
			at := brain.nowLocked().Add(time.Second)
			trace := idtProbeSensor(t, brain, idtContextFrame("goal-diagnostic", at, -1, .612, -.612, false), idtReadout(brain, idtContextOutput, false))
			if trace.Predicted != nil || trace.Assessment == nil || len(trace.Assessment.Alternatives) < 2 {
				t.Fatal("prespecified ambiguous goal probe did not reproduce")
			}
			credit := brain.activation.SnapshotState().ObservationPrediction.Patterns
			var relevant, specificity []k.PatternID
			for _, pattern := range brain.brain.Patterns.All() {
				if credit[pattern.ID] <= 0 || pattern.Observation == nil {
					continue
				}
				if slices.Contains(trace.Output, pattern.Result) {
					relevant = append(relevant, pattern.ID)
				} else if pattern.Weight > 0 {
					specificity = append(specificity, pattern.ID)
				}
			}
			if len(relevant) == 0 {
				t.Fatal("no credited patterns found for competing released population")
			}
			s1Write(t, filepath.Join(dir, "diagnostic.json"), map[string]any{
				"probe": trace, "released_pattern_ids": relevant, "other_credited_pattern_ids": specificity,
			})
			for _, arm := range []string{"untouched", "released-cut", "all-relay-cut"} {
				brain = uncaLoad(t, path)
				for _, pattern := range brain.brain.Patterns.All() {
					if arm == "released-cut" && slices.Contains(relevant, pattern.ID) ||
						arm == "all-relay-cut" && credit[pattern.ID] > 0 && !slices.ContainsFunc(pattern.Evidence, func(e k.ExperienceEvidence) bool {
							return len(e.ExperienceID) >= len("context-demonstration-") && e.ExperienceID[:len("context-demonstration-")] == "context-demonstration-"
						}) {
						pattern.Weight = 0
					}
				}
				ctGoalPanel(t, brain, filepath.Join(dir, arm+".json"))
			}
		})
	}
}

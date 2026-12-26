//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestHorizonCognitiveContinuityLearning(t *testing.T) {
	held, out := os.Getenv("HORIZON_CONTINUITY_HELD_OUT"), os.Getenv("HORIZON_CONTINUITY_LEARNING_OUT")
	if held == "" || out == "" {
		t.Skip("requires passing held panel")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			t.Parallel()
			var rows []map[string]any
			dir := filepath.Join(out, brain)
			s1Check(t, os.MkdirAll(dir, 0700))
			for _, arm := range []string{"no-education", "exposure", "swapped", "factual", "old-ablated", "new-ablated", "context-ablated", "irrelevant-ablated"} {
				r := uncaLoad(t, filepath.Join(held, brain, "educated.json"))
				at := r.nowLocked()
				c := continuityHeldCase{Family: "feedback-control", Fields: map[string]SensorField{}, Populations: map[string][]k.NodeID{}}
				var wal *EventLog
				if arm == "factual" {
					wal = creditOpen(t, filepath.Join(dir, "continued.wal"), r)
				}
				sense := func(id string, roles ...string) []k.NodeID {
					at = at.Add(time.Millisecond)
					fields := make([]SensorField, 0, len(roles))
					for _, role := range roles {
						fields = append(fields, c.Fields[role])
					}
					return idtPopulation(idtObservation(t, r, continuityHeldSensor(id, at, fields...)))
				}
				for i, role := range []string{"A", "D", "B", "C", "E", "F", "N"} {
					c.Fields[role] = idtField(role, fmt.Sprintf("feedback-control/channel-%d", i), float64(i+1)/9)
					c.Populations[role] = sense("feedback-calibration-"+role, role)
				}
				teach := func(id, from, to, context string) {
					at = at.Add(time.Millisecond)
					continuityHeldLesson(t, r, c, id, from, to, context, at)
				}
				read := func(id, role string) map[string]any {
					sense(id, role)
					r.SetClock(NewFixedClock(at))
					got, err := r.CognitiveThink(2)
					s1Check(t, err)
					answer, err := r.InterpretCognitive(got, Observation{})
					s1Check(t, err)
					return map[string]any{"answer": answer.Answer.NodeIDs, "hypothesis": got.ThoughtAssessment, "empirical": got.PredictionAssessment}
				}
				for i := 0; i < 4; i++ {
					teach(fmt.Sprintf("antecedent-A-%d", i), "A", "B", "")
					teach(fmt.Sprintf("antecedent-D-%d", i), "D", "B", "")
					teach(fmt.Sprintf("unrelated-branch-%d", i), "B", "F", "D")
					teach(fmt.Sprintf("irrelevant-branch-%d", i), "N", "F", "")
				}
				initial := read("feedback-before", "A")
				for i := 0; i < 4; i++ {
					if arm == "no-education" {
						continue
					}
					sense(fmt.Sprintf("pair-source-%d", i), "B")
					sense(fmt.Sprintf("pair-measurement-%d", i), "C")
					if arm == "exposure" {
						continue
					}
					outcome := "C"
					if arm == "swapped" {
						outcome = "E"
					}
					teach(fmt.Sprintf("initial-outcome-%d", i), "B", outcome, "A")
				}
				unrelatedCut := 0
				for _, p := range r.brain.Patterns.All() {
					if p.Observation == nil || len(p.Observation.Stimulus) < 2 {
						continue
					}
					stem := p.Observation.Stimulus[0]
					if arm == "old-ablated" && slices.Equal(stem, c.Populations["A"]) ||
						arm == "new-ablated" && slices.Equal(stem, c.Populations["B"]) && slices.Contains(c.Populations["C"], p.Result) ||
						arm == "irrelevant-ablated" && slices.Equal(stem, c.Populations["N"]) {
						p.Weight = 0
						unrelatedCut++
					}
					if arm == "context-ablated" && slices.Equal(stem, c.Populations["B"]) && slices.Contains(c.Populations["C"], p.Result) {
						// Remove the actual cue support while retaining the
						// learned pattern's result and its synaptic links.
						p.Observation.Context = [][]k.NodeID{c.Populations["N"]}
						unrelatedCut++
					}
				}
				after := read("feedback-after-education", "A")
				row := map[string]any{"arm": arm, "initial": initial, "after": after, "populations": c.Populations, "interventions": unrelatedCut}
				expect := c.Populations["B"]
				switch arm {
				case "factual", "irrelevant-ablated":
					expect = c.Populations["C"]
				case "swapped":
					expect = c.Populations["E"]
				case "old-ablated":
					expect = nil
				}
				if !slices.Equal(after["answer"].([]k.NodeID), expect) {
					t.Errorf("%s gave %v; expected %v", arm, after["answer"], expect)
				}
				if wal != nil {
					for i := 0; i < 8; i++ {
						sense(fmt.Sprintf("new-state-%d", i), "B")
						sense(fmt.Sprintf("actual-revision-%d", i), "E")
						teach(fmt.Sprintf("correction-%d", i), "B", "E", "A")
					}
					corrected := read("feedback-corrected", "A")
					preserved := read("feedback-preserved", "D")
					row["corrected"], row["preserved"] = corrected, preserved
					if !slices.Equal(corrected["answer"].([]k.NodeID), c.Populations["E"]) {
						t.Errorf("revised measured consequence did not change answer: %v", corrected)
					}
					if !slices.Equal(preserved["answer"].([]k.NodeID), c.Populations["F"]) {
						t.Errorf("independent conditional outcome was lost: %v", preserved)
					}
					final := filepath.Join(dir, "continued-final.json")
					discoveryCheckpoint(t, r, final, at)
					r.SetEventLog(nil)
					s1Check(t, wal.Close())
					row["replay"] = phase2Replay(t, filepath.Join(held, brain, "educated.json"), final, filepath.Join(dir, "continued.wal"))
				}
				rows = append(rows, row)
				t.Logf("%s post-education=%v", arm, after["answer"])
			}
			s1Write(t, filepath.Join(dir, "learning.json"), rows)
		})
	}
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

func continuityRevisionRead(t *testing.T, r *BrainRuntime, at time.Time, id string, field SensorField) map[string]any {
	t.Helper()
	tracer := activation.NewDCTrace(id, false, nil)
	r.activation.DCCT = tracer
	cue := continuityHeldSensor(id, at, field)
	idtObservation(t, r, cue)
	r.SetClock(NewFixedClock(at))
	output, err := r.CognitiveThink(2)
	s1Check(t, err)
	r.activation.DCCT = nil
	read, err := r.InterpretCognitive(output, Observation{})
	s1Check(t, err)
	return map[string]any{"answer": read.Answer.NodeIDs, "thought_steps": output.ThoughtSteps, "attempted_assessment": tracer.Assessment, "trace_complete": tracer.Complete}
}

func TestHorizonCognitiveContinuityRevisionDiagnosis(t *testing.T) {
	continuityRevisionDiagnosis(t, false)
}

func TestHorizonEndToEndRevisionInvertedAllocation(t *testing.T) {
	continuityRevisionDiagnosis(t, true)
}

func continuityRevisionDiagnosis(t *testing.T, reverse bool) {
	t.Helper()
	held, orig, out := os.Getenv("HORIZON_CONTINUITY_HELD_OUT"), os.Getenv("HORIZON_CONTINUITY_LEARNING_OUT"), os.Getenv("HORIZON_CONTINUITY_REVISION_OUT")
	if held == "" || orig == "" || out == "" {
		t.Skip("requires the measured correction blocker and held checkpoint")
	}
	if reverse {
		out = filepath.Join(out, "inverted")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			t.Parallel()
			dir := filepath.Join(out, brain)
			s1Check(t, os.MkdirAll(dir, 0700))
			parent := filepath.Join(held, brain, "educated.json")
			arms := []bool{false, true}
			if reverse {
				arms = []bool{true}
			} else {
				original := uncaLoad(t, filepath.Join(orig, brain, "continued-final.json"))
				originalRead := continuityRevisionRead(t, original, original.nowLocked().Add(time.Millisecond), "revision-original-diagnostic",
					idtField("A", "feedback-control/channel-0", 1.0/9))
				s1Write(t, filepath.Join(dir, "original-assessment.json"), originalRead)
				t.Logf("original continuation selected %v", originalRead["answer"])
			}
			for _, scoped := range arms {
				r := uncaLoad(t, parent)
				at := r.nowLocked()
				fields := map[string]SensorField{
					"A": idtField("initial", "revision-diagnostic/initial", .7),
					"D": idtField("other-initial", "revision-diagnostic/other-initial", .7),
					"B": idtField("relay", "revision-diagnostic/relay", .83),
					"C": idtField("outcome", "revision-diagnostic/consequence", .85),
					"E": idtField("outcome", "revision-diagnostic/consequence", -.85),
					"F": idtField("other-outcome", "revision-diagnostic/other-consequence", .8),
				}
				name := "unscoped-same-field"
				if scoped {
					name = "scoped-same-field"
				}
				var wal *EventLog
				walPath := filepath.Join(dir, name+".wal")
				if scoped {
					wal = creditOpen(t, walPath, r)
				}
				sense := func(id, role string) []k.NodeID {
					at = at.Add(time.Millisecond)
					frame := continuityHeldSensor(id, at, fields[role])
					if role == "C" || role == "E" {
						frame.Source = "single-virtual-consequence-instrument"
						frame.Provenance.CalibrationID = "revision-diagnostic/calibration"
					}
					return idtPopulation(idtObservation(t, r, frame))
				}
				pop := map[string][]k.NodeID{}
				roles := []string{"A", "D", "B", "C", "E", "F"}
				if reverse {
					roles[3], roles[4] = roles[4], roles[3]
				}
				for _, role := range roles {
					pop[role] = sense("revision-calibration-"+role, role)
				}
				if (pop["E"][0] < pop["C"][0]) != reverse {
					t.Fatal("fixture did not change canonical alternative order")
				}
				if slices.Equal(pop["C"], pop["E"]) || len(pop["C"]) != 4 || len(pop["E"]) != 4 {
					t.Fatal("the opposite measurements did not yield distinct full populations")
				}
				teach := func(id, before, consequence, context string) {
					at = at.Add(time.Millisecond)
					x := learning.Experience{ExperienceID: id, Source: "revision-instrument-simulation",
						LearningVersion: 2, Weight: .9, Confidence: .9, Reliability: 1,
						NeuralSequence: [][]k.NodeID{pop[before], pop[consequence]}}
					if context != "" {
						x.NeuralContext = [][]k.NodeID{pop[context]}
					}
					if scoped && context == "A" && before == "B" {
						x.ContradictionSet = "revision/calibrated-consequence-in-same-episode-condition"
					}
					_, err := r.LearnExperience(x, at)
					s1Check(t, err)
				}
				for i := 0; i < 4; i++ {
					teach(fmt.Sprintf("revision-antecedent-A-%d", i), "A", "B", "")
					teach(fmt.Sprintf("revision-antecedent-D-%d", i), "D", "B", "")
					teach(fmt.Sprintf("revision-other-branch-%d", i), "B", "F", "D")
					sense(fmt.Sprintf("revision-initial-state-%d", i), "B")
					sense(fmt.Sprintf("revision-initial-measurement-%d", i), "C")
					teach(fmt.Sprintf("revision-first-%d", i), "B", "C", "A")
				}
				patterns := func() map[string][]k.PatternSynapse {
					m := map[string][]k.PatternSynapse{}
					for _, p := range r.brain.Patterns.All() {
						if p.Observation == nil || len(p.Observation.Stimulus) != 2 || !slices.Equal(pop["B"], p.Observation.Stimulus[0]) {
							continue
						}
						for _, role := range []string{"C", "E", "F"} {
							if slices.Contains(pop[role], p.Result) {
								m[role] = append(m[role], *p)
							}
						}
					}
					return m
				}
				at = at.Add(time.Millisecond)
				before := continuityRevisionRead(t, r, at, "revision-before", fields["A"])
				prior := patterns()
				for i := 0; i < 8; i++ {
					sense(fmt.Sprintf("revision-new-state-%d", i), "B")
					sense(fmt.Sprintf("revision-actual-measurement-%d", i), "E")
					teach(fmt.Sprintf("revision-scoped-feedback-%d", i), "B", "E", "A")
				}
				at = at.Add(time.Millisecond)
				after := continuityRevisionRead(t, r, at, "revision-after", fields["A"])
				at = at.Add(time.Millisecond)
				preserved := continuityRevisionRead(t, r, at, "revision-preserved", fields["D"])
				updated := patterns()
				row := map[string]any{"case": name, "populations": pop, "before": before, "after": after, "preserved": preserved,
					"patterns_before": prior, "patterns_after": updated}
				if !slices.Equal(before["answer"].([]k.NodeID), pop["C"]) || !slices.Equal(preserved["answer"].([]k.NodeID), pop["F"]) {
					t.Errorf("%s did not select the original or unaffected conditional outcome", name)
				}
				if scoped && !slices.Equal(after["answer"].([]k.NodeID), pop["E"]) {
					t.Errorf("actual scoped revision did not select E: %v", after["answer"])
				}
				t.Logf("%s selected %v after measured revision", name, after["answer"])
				s1Write(t, filepath.Join(dir, name+".json"), row)
				if wal != nil {
					final := filepath.Join(dir, "revised-final.json")
					discoveryCheckpoint(t, r, final, at)
					r.SetEventLog(nil)
					s1Check(t, wal.Close())
					s1Write(t, filepath.Join(dir, "revised-replay.json"), phase2Replay(t, parent, final, walPath))
				}
			}
		})
	}
}

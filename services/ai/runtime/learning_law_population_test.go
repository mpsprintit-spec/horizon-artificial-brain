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
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

func TestHorizonLearningLawPopulationReadout(t *testing.T) {
	out := os.Getenv("HORIZON_LAW_POPULATION_OUT")
	if out == "" {
		t.Skip("requires an output directory for experimental results")
	}
	scores := map[int]any{}
	for _, size := range []int{1, 2, 4, 8, 16} {
		t.Run(fmt.Sprint(size), func(t *testing.T) {
			r := NewBrainRuntime(nil)
			if os.Getenv("HORIZON_LAW_OUTCOME_LEGACY") == "1" {
				r.dynamicsEncoding = k.MonotoneLearningDynamics
			}
			at := r.nowLocked()
			group := func(name string, size int) []k.NodeID {
				var out []k.NodeID
				for i := 0; i < size; i++ {
					out = append(out, r.brain.Store(fmt.Sprintf("%s-%d", name, i)).ID)
				}
				return out
			}
			cue, forecast, outcome := group("cue", 2), group("forecast", 4), group("result", size)
			for i := 0; i < 8; i++ {
				at = at.Add(time.Second)
				_, err := r.LearnExperience(learning.Experience{
					ExperienceID: fmt.Sprintf("forecast-base-%d", i), NeuralSequence: [][]k.NodeID{cue, forecast}, Weight: .9, Confidence: .9,
				}, at)
				s1Check(t, err)
			}
			rows := map[string]any{}
			removeOutcomeConductance := func() int {
				archived := map[k.PatternID]bool{}
				for _, pattern := range r.brain.Patterns.All() {
					if slices.Contains(outcome, pattern.Result) {
						archived[pattern.ID] = true
					}
				}
				cuts := 0
				for _, pattern := range r.brain.Patterns.All() {
					if !slices.Contains(forecast, pattern.Result) || pattern.Conductance == nil {
						continue
					}
					history := pattern.Conductance
					before := len(history.Refs)
					history.Refs = slices.DeleteFunc(history.Refs, func(ref k.ConductanceRef) bool { return archived[ref.Outcome] })
					cuts += before - len(history.Refs)
				}
				return cuts
			}
			for i := 0; i < 8; i++ {
				id := fmt.Sprintf("ep-%d", i)
				at = at.Add(time.Second)
				probe := func(id string, at time.Time) (*k.PredictionAssessment, []k.NodeID) {
					first, err := r.CognitiveProcess(Event{
						ID: id, EpisodeID: id, Timestamp: at, Cycles: 1, TrackContribution: "forecast",
						NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{cue}},
					})
					s1Check(t, err)
					return first.PredictionAssessment, r.activation.SnapshotState().Pending[id].Output
				}
				first, released := probe(id, at)
				if first == nil || !slices.Equal(released, forecast) {
					if i == 0 {
						t.Fatalf("fixture did not release initial native antecedent: %#v", first)
					}
					cuts := removeOutcomeConductance()
					id += "-diagnostic"
					at = at.Add(time.Millisecond)
					retry, retried := probe(id, at)
					rows[fmt.Sprintf("receipt-blocked-%d", i+1)] = map[string]any{
						"before": first, "after_conductance_cut": retry, "cuts": cuts, "released_after": retried,
					}
					t.Logf("size=%d native receipt %d blocked: conf=%.6f; cut=%d retry_conf=%.6f",
						size, i+1, first.Confidence, cuts, retry.Confidence)
					if !slices.Equal(retried, forecast) {
						break
					}
					first, released = retry, retried
				}
				at = at.Add(time.Millisecond)
				_, err := r.CognitiveProcess(Event{
					ID: id + "/outcome", EpisodeID: id, Timestamp: at, Cycles: 1, ResetContext: true, ObservedFeedbackTo: id,
					ConsumedPopulation: released,
					NeuralTrace:        &k.ObservationTrace{Stimulus: [][]k.NodeID{outcome}},
				})
				s1Check(t, err)
				if i != 0 && i != 7 {
					continue
				}
				comparison := &k.ObservationTrace{Context: [][]k.NodeID{cue}, Stimulus: [][]k.NodeID{first.NodeIDs}}
				preview := r.activation.PreviewLearnedPopulation(comparison, at)
				wrongContext := r.activation.PreviewLearnedPopulation(&k.ObservationTrace{Stimulus: comparison.Stimulus}, at)
				bindingCount := 0
				var results []k.NodeID
				evidence := map[string]bool{}
				patterns := r.brain.Patterns.All()
				for _, pattern := range patterns {
					if !slices.Contains(outcome, pattern.Result) || pattern.Observation == nil ||
						!slices.Equal(pattern.Observation.Stimulus[0], forecast) {
						continue
					}
					results = append(results, pattern.Result)
					bindingCount += len(pattern.Bindings)
					for _, record := range pattern.Evidence {
						evidence[record.ExperienceID] = true
					}
				}
				rows[fmt.Sprint(i+1)] = map[string]any{
					"archived": results, "binding_slots": bindingCount, "distinct_events": len(evidence),
					"readout": preview, "wrong_context": wrongContext, "full": slices.Equal(preview.NodeIDs, outcome),
				}
				t.Logf("size=%d observations=%d stored=%d events=%d binding_slots=%d recovered=%d confidence=%.6f mass=%.6f",
					size, i+1, len(results), len(evidence), bindingCount, len(preview.NodeIDs), preview.Confidence, preview.EvidenceMass)
				if i == 7 {
					for _, pattern := range patterns {
						if slices.Contains(results, pattern.Result) {
							pattern.Weight = 0
						}
					}
					cut := r.activation.PreviewLearnedPopulation(comparison, at)
					rows["patterns_cut"] = cut
				}
			}
			scores[size] = rows
		})
	}
	s1Check(t, os.MkdirAll(out, 0700))
	s1Write(t, filepath.Join(out, "population.json"), scores)
}

func TestHorizonLearningLawAuthenticOutcome(t *testing.T) {
	root, out := os.Getenv("HORIZON_LAW_PARENT"), os.Getenv("HORIZON_LAW_POPULATION_OUT")
	if root == "" || out == "" {
		t.Skip("requires restored LearnExperience package")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			parent := filepath.Join(root, "parent/history", brain, "results-v2/D/final.json")
			dir := filepath.Join(out, brain)
			s1Check(t, os.MkdirAll(dir, 0700))
			r := uncaLoad(t, parent)
			at := r.nowLocked().Add(time.Second)
			walPath := filepath.Join(dir, "education.wal")
			wal := creditOpen(t, walPath, r)
			cue, outcome := continuityFrames(continuityLessons[0], "law-authentic", "D", at)
			cue.TrackContribution, cue.LearnVerifiedConsequence = "forecast", true
			outcome.Fields = []SensorField{idtField("new-output", "verified-contact-resistance/sample-1", .79)}
			first := idtObservation(t, r, cue)
			forecast := r.activation.SnapshotState().Pending[cue.SampleID].Output
			if len(forecast) != 4 || !slices.Equal(forecast, first.Answer.NodeIDs) {
				t.Fatal("fixture did not emit a native relay forecast")
			}
			outcome.ObservedFeedbackTo, outcome.ConsumedPopulation, outcome.LearnVerifiedConsequence = cue.SampleID, forecast, true
			actual := idtPopulation(idtObservation(t, r, outcome))
			if len(actual) != 4 {
				t.Fatal("fixture did not measure four target units")
			}
			final := filepath.Join(dir, "final.json")
			discoveryCheckpoint(t, r, final, outcome.Timestamp)
			r.SetEventLog(nil)
			s1Check(t, wal.Close())
			result := map[string]any{"replay": phase2Replay(t, parent, final, walPath), "measured": actual}
			cueIDs := idtPopulation(first)
			for _, arm := range []string{"intact", "patterns-cut", "bridges-cut"} {
				copy := uncaLoad(t, final)
				var edges, patterns int
				for _, from := range forecast {
					for _, to := range actual {
						if s := copy.brain.Registry.GetByID(from).FindDynamicSynapse(to, false); s != nil {
							edges++
							if arm == "bridges-cut" {
								s.Weight, s.Dynamic.Weight = 0, 0
							}
						}
					}
				}
				for _, pattern := range copy.brain.Patterns.All() {
					if slices.Contains(actual, pattern.Result) {
						patterns++
						if arm == "patterns-cut" {
							pattern.Weight = 0
						}
					}
				}
				next := outcome.Timestamp.Add(time.Second)
				native, err := copy.CognitiveProcess(Event{
					ID: "new-cue", EpisodeID: "new-cue", Timestamp: next, Cycles: 1, ResetContext: true,
					NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{cueIDs}},
				})
				s1Check(t, err)
				copy.SetClock(NewFixedClock(next.Add(time.Millisecond)))
				thought, err := copy.CognitiveThink(4)
				s1Check(t, err)
				preview := copy.activation.PreviewLearnedPopulation(&k.ObservationTrace{Context: [][]k.NodeID{cueIDs}, Stimulus: [][]k.NodeID{forecast}}, next)
				result[arm] = map[string]any{
					"edges": edges, "outcome_patterns": patterns, "native": native.PredictionAssessment, "thought": thought.PredictionAssessment,
					"conditioned_preview": preview, "autonomous_full": thought.PredictionAssessment != nil && slices.Equal(thought.PredictionAssessment.NodeIDs, actual),
				}
				t.Logf("%s edges=%d patterns=%d preview=%v confidence=%.6f", arm, edges, patterns, preview.NodeIDs, preview.Confidence)
			}
			s1Write(t, filepath.Join(dir, "authentic.json"), result)
		})
	}
}

func TestHorizonLearningLawRepeatedFactualReceipt(t *testing.T) {
	root, out := os.Getenv("HORIZON_LAW_PARENT"), os.Getenv("HORIZON_LAW_POPULATION_OUT")
	if root == "" || out == "" {
		t.Skip("requires restored LearnExperience package")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			parent := filepath.Join(root, "parent/history", brain, "results-v2/D/final.json")
			dir := filepath.Join(out, brain)
			s1Check(t, os.MkdirAll(dir, 0700))
			r := uncaLoad(t, parent)
			if os.Getenv("HORIZON_LAW_CONSEQUENCE_LEGACY") == "1" {
				r.dynamicsEncoding = k.CompleteOutcomeDynamics
			}
			walPath := filepath.Join(dir, "repeated.wal")
			wal := creditOpen(t, walPath, r)
			at := r.nowLocked()
			receipts := 0
			var cueIDs, forecast, actual []k.NodeID
			var readings []*k.PredictionAssessment
			for i := 0; i < 8; i++ {
				at = at.Add(time.Second)
				cue, outcome := continuityFrames(continuityLessons[0], fmt.Sprintf("law-repeat-%d", i), "D", at)
				cue.TrackContribution, cue.LearnVerifiedConsequence = "forecast", true
				outcome.Fields = []SensorField{idtField("new-output", "verified-contact-resistance/sample-1", .79)}
				read := idtObservation(t, r, cue)
				readings = append(readings, read.Answer.PredictionAssessment)
				forecast = r.activation.SnapshotState().Pending[cue.SampleID].Output
				cueIDs = idtPopulation(read)
				if len(forecast) != 4 || !slices.Equal(forecast, read.Answer.NodeIDs) {
					t.Logf("receipt %d blocked: confidence=%g", i+1, read.Answer.PredictionAssessment.Confidence)
					break
				}
				outcome.ObservedFeedbackTo, outcome.ConsumedPopulation, outcome.LearnVerifiedConsequence = cue.SampleID, forecast, true
				actual = idtPopulation(idtObservation(t, r, outcome))
				at = outcome.Timestamp
				receipts++
			}
			final := filepath.Join(dir, "repeated-final.json")
			discoveryCheckpoint(t, r, final, at)
			r.SetEventLog(nil)
			s1Check(t, wal.Close())
			replay := phase2Replay(t, parent, final, walPath)
			probe := uncaLoad(t, final)
			at = at.Add(time.Second)
			observe, err := probe.CognitiveProcess(Event{
				ID: "fresh-cue", EpisodeID: "fresh-cue", Timestamp: at, Cycles: 1, ResetContext: true,
				NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{cueIDs}},
			})
			s1Check(t, err)
			probe.SetClock(NewFixedClock(at.Add(time.Millisecond)))
			thought, err := probe.CognitiveThink(4)
			s1Check(t, err)
			conditioned := probe.activation.PreviewLearnedPopulation(&k.ObservationTrace{
				Context: [][]k.NodeID{cueIDs}, Stimulus: [][]k.NodeID{observe.PredictionAssessment.NodeIDs},
			}, at)
			t.Logf("received=%d/8 contextual=%v confidence=%g autonomous=%v", receipts, conditioned.NodeIDs, conditioned.Confidence, thought.PredictionAssessment.NodeIDs)
			s1Write(t, filepath.Join(dir, "repeated.json"), map[string]any{
				"receipts": receipts, "requested": 8, "measurements": actual, "forecasts": readings, "replay": replay,
				"native": observe.PredictionAssessment, "thought": thought.PredictionAssessment,
				"conditioned": conditioned, "autonomous_full": slices.Equal(thought.PredictionAssessment.NodeIDs, actual),
			})
		})
	}
}

func TestHorizonLearningLawScopedRetentionCheckpoints(t *testing.T) {
	base := os.Getenv("HORIZON_LAW_POPULATION_OUT")
	if base == "" {
		t.Skip("requires eight authentic receipts")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			dir := filepath.Join(base, brain)
			parent := filepath.Join(dir, "repeated-final.json")
			r := uncaLoad(t, parent)
			walPath := filepath.Join(dir, "delayed-retention.wal")
			wal := creditOpen(t, walPath, r)
			at := r.nowLocked().Add(time.Second)
			context, _ := continuityFrames(continuityLessons[1], "law-scoped-retention-context", "D", at)
			_, err := r.ProcessSensorObservation(context)
			s1Check(t, err)
			afterContext := filepath.Join(dir, "context-final.json")
			discoveryCheckpoint(t, r, afterContext, at)
			at = at.Add(24 * time.Hour)
			_, _, err = r.ThinkAt(1, at)
			s1Check(t, err)
			delayed := filepath.Join(dir, "delayed-final.json")
			discoveryCheckpoint(t, r, delayed, at)
			r.SetEventLog(nil)
			s1Check(t, wal.Close())
			s1Write(t, filepath.Join(dir, "delayed-replay.json"), map[string]any{
				"context": phase2Replay(t, parent, afterContext, walPath),
				"delayed": phase2Replay(t, parent, delayed, walPath),
			})
		})
	}
}

func TestHorizonLearningLawThoughtTrace(t *testing.T) {
	out := os.Getenv("HORIZON_LAW_POPULATION_OUT")
	if out == "" {
		t.Skip("requires eight authentic receipts")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			dir := filepath.Join(out, brain)
			var record struct {
				Measurements []k.NodeID
				Native       k.PredictionAssessment
			}
			s1Read(t, filepath.Join(dir, "repeated.json"), &record)
			want := record.Measurements
			origin := record.Native.NodeIDs
			var scores []map[string]any
			for _, arm := range []string{"intact", "bridges-cut", "patterns-cut"} {
				for _, cycles := range []int{1, 2, 4, 8} {
					r := uncaLoad(t, filepath.Join(dir, "repeated-final.json"))
					if arm == "bridges-cut" {
						for _, source := range origin {
							for _, target := range want {
								if s := r.brain.Registry.GetByID(source).FindDynamicSynapse(target, false); s != nil {
									s.Dynamic.Weight, s.Weight = 0, 0
								}
							}
						}
					}
					if arm == "patterns-cut" {
						for _, pattern := range r.brain.Patterns.All() {
							if slices.Contains(want, pattern.Result) {
								pattern.Weight = 0
							}
						}
					}
					at := r.nowLocked().Add(time.Second)
					cue, _ := continuityFrames(continuityLessons[0], "thought-trace", "D", at)
					idtObservation(t, r, cue)
					r.SetClock(NewFixedClock(at.Add(time.Millisecond)))
					thought, err := r.CognitiveThink(cycles)
					s1Check(t, err)
					var nodes []k.NodeID
					for id := range thought.Prediction.State {
						nodes = append(nodes, id)
					}
					slices.SortFunc(nodes, func(a, b k.NodeID) int {
						weightA, weightB := thought.Prediction.State[a], thought.Prediction.State[b]
						if weightA > weightB {
							return -1
						}
						if weightA < weightB {
							return 1
						}
						return int(a - b)
					})
					top := nodes[:min(len(nodes), len(want))]
					var mean float64
					hits := 0
					for _, id := range want {
						mean += thought.Prediction.State[id] / float64(len(want))
						if slices.Contains(top, id) {
							hits++
						}
					}
					t.Logf("%s cycles=%d outcome hits=%d/%d mean=%.8f", arm, cycles, hits, len(want), mean)
					scores = append(scores, map[string]any{
						"arm": arm, "cycles": cycles, "hits": hits, "target_count": len(want), "mean_target_activation": mean,
						"top": top, "released": thought.PredictionAssessment,
					})
				}
			}
			s1Write(t, filepath.Join(dir, "thought-trace.json"), scores)
		})
	}
}

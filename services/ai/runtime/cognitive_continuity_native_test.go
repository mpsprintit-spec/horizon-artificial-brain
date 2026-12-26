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

func continuityEmpiricalDigest(r *BrainRuntime) string {
	state := r.activation.SnapshotState()
	type patternEvidence struct {
		ID                 k.PatternID
		Frequency          int64
		Weight, Confidence float64
	}
	var patterns []patternEvidence
	for _, p := range r.brain.Patterns.All() {
		patterns = append(patterns, patternEvidence{p.ID, p.Frequency, p.Weight, p.Confidence})
	}
	slices.SortFunc(patterns, func(a, b patternEvidence) int { return int(a.ID - b.ID) })
	return k.NativeDigest([]any{state.ObservationPrediction, state.ContextState, state.LastTrace,
		state.Pending, state.CreditReceipts, r.evidence.Snapshot(), r.brain.BrainState.ExperienceTraces, patterns})
}

func TestHorizonCognitiveContinuityNative(t *testing.T) {
	root, out := os.Getenv("HORIZON_CONTINUITY_PACKAGE"), os.Getenv("HORIZON_CONTINUITY_OUT")
	if root == "" || out == "" {
		t.Skip("requires verified c645322 archive")
	}
	for _, variant := range []string{"raw", "edge"} {
		t.Run(variant, func(t *testing.T) {
			t.Parallel()
			dir := filepath.Join(out, variant)
			s1Check(t, os.MkdirAll(dir, 0700))
			fixture := filepath.Join(root, "evidence/scoped", variant)
			parent := filepath.Join(fixture, "repeated-final.json")
			var labels struct {
				Native       k.PredictionAssessment
				Measurements []k.NodeID
			}
			s1Read(t, filepath.Join(fixture, "repeated.json"), &labels)
			var rows []map[string]any
			for _, arm := range []struct {
				name  string
				calls []int
			}{
				{"one", []int{1}}, {"two", []int{2}}, {"four", []int{4}}, {"eight", []int{8}},
				{"repeated", []int{1, 1}}, {"new-patterns-cut", []int{2}}, {"old-patterns-cut", []int{2}},
				{"new-bridges-cut", []int{2}}, {"old-bridges-cut", []int{2}},
			} {
				r := uncaLoad(t, parent)
				var wal *EventLog
				var walPath string
				if arm.name == "repeated" {
					walPath = filepath.Join(dir, "thought.wal")
					wal = creditOpen(t, walPath, r)
				}
				at := r.nowLocked().Add(time.Second)
				cue, _ := continuityFrames(continuityLessons[0], "continuity-"+arm.name, "D", at)
				A := idtPopulation(idtObservation(t, r, cue))
				B, C := labels.Native.NodeIDs, labels.Measurements
				for _, p := range r.brain.Patterns.All() {
					if arm.name == "old-patterns-cut" && slices.Contains(B, p.Result) ||
						arm.name == "new-patterns-cut" && slices.Contains(C, p.Result) {
						p.Weight = 0
					}
				}
				if arm.name == "new-bridges-cut" || arm.name == "old-bridges-cut" {
					source, target := B, C
					if arm.name == "old-bridges-cut" {
						source, target = A, B
					}
					for _, i := range source {
						for _, j := range target {
							if edge := r.brain.Registry.GetByID(i).FindDynamicSynapse(j, false); edge != nil {
								edge.Dynamic.Weight, edge.Weight = 0, 0
							}
						}
					}
				}
				now := at
				r.SetClock(NewFixedClock(now))
				before := continuityEmpiricalDigest(r)
				var final Answer
				for i, cycles := range arm.calls {
					steps := r.activation.Microsteps()
					start := time.Now()
					result, err := r.CognitiveThink(cycles)
					s1Check(t, err)
					duration := time.Since(start)
					answer, err := r.InterpretCognitive(result, Observation{})
					s1Check(t, err)
					final = answer.Answer
					state := r.activation.SnapshotState()
					mean := 0.0
					for _, id := range C {
						mean += result.Prediction.State[id] / float64(len(C))
					}
					var movements [][][]k.NodeID
					if state.ThoughtContinuation != nil {
						movements = append(movements, state.ThoughtContinuation.Populations)
					}
					rows = append(rows, map[string]any{
						"arm": arm.name, "api_call": i + 1, "cycles": cycles, "microsteps": r.activation.Microsteps() - steps,
						"assessment_steps": result.ThoughtSteps, "latency_ns": duration.Nanoseconds(), "path": movements,
						"cue": A, "assessment": result.ThoughtAssessment, "empirical": result.PredictionAssessment,
						"mean_C_activation": mean, "answer": answer.Answer.NodeIDs,
					})
					if wal != nil && i == 0 {
						discoveryCheckpoint(t, r, filepath.Join(dir, "after-first.json"), now)
						resumed := uncaLoad(t, filepath.Join(dir, "after-first.json"))
						resumed.SetClock(NewFixedClock(now))
						next, err := resumed.CognitiveThink(1)
						s1Check(t, err)
						if next.ThoughtAssessment == nil || !slices.Equal(next.ThoughtAssessment.NodeIDs, C) {
							t.Error("checkpoint did not resume the selected internal cue")
						}
					}
				}
				if wal != nil {
					for i := 0; i < 20; i++ {
						_, err := r.CognitiveThink(1)
						s1Check(t, err)
					}
				}
				if got := continuityEmpiricalDigest(r); got != before {
					t.Errorf("%s changed empirical state at a fixed Brain time", arm.name)
				}
				if wal != nil {
					finalPath := filepath.Join(dir, "final.json")
					discoveryCheckpoint(t, r, finalPath, now)
					r.SetEventLog(nil)
					s1Check(t, wal.Close())
					s1Write(t, filepath.Join(dir, "replay.json"), phase2Replay(t, parent, finalPath, walPath))
				}
				if arm.name == "one" && !slices.Equal(final.NodeIDs, B) ||
					slices.Contains([]string{"two", "four", "eight", "repeated"}, arm.name) && !slices.Equal(final.NodeIDs, C) ||
					slices.Contains([]string{"new-patterns-cut", "old-patterns-cut"}, arm.name) && slices.Equal(final.NodeIDs, C) {
					t.Error(fmt.Sprintf("%s selected %v, expected first population %v or continuation %v according to intervention", arm.name, final.NodeIDs, B, C))
				}
				t.Logf("%s selected %v", arm.name, final.NodeIDs)
			}
			s1Write(t, filepath.Join(dir, "native.json"), rows)
		})
	}
}

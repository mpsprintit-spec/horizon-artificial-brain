//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestHorizonCognitiveContinuityDiagnosis(t *testing.T) {
	root, out := os.Getenv("HORIZON_CONTINUITY_PACKAGE"), os.Getenv("HORIZON_CONTINUITY_OUT")
	if root == "" || out == "" {
		t.Skip("requires verified c645322 archive")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			fixture := filepath.Join(root, "evidence/scoped", brain)
			history := filepath.Join(root, "reference/parent/history", brain, "results-v2/D/final.json")
			checkpoint := filepath.Join(fixture, "repeated-final.json")
			replay := map[string]any{
				"receipts": phase2Replay(t, history, checkpoint, filepath.Join(fixture, "repeated.wal")),
				"context":  phase2Replay(t, checkpoint, filepath.Join(fixture, "context-final.json"), filepath.Join(fixture, "delayed-retention.wal")),
				"24h":      phase2Replay(t, checkpoint, filepath.Join(fixture, "delayed-final.json"), filepath.Join(fixture, "delayed-retention.wal")),
			}
			var fixtureLabels struct {
				Measurements []k.NodeID
				Native       k.PredictionAssessment
			}
			s1Read(t, filepath.Join(fixture, "repeated.json"), &fixtureLabels)
			var rows []map[string]any
			for _, cut := range []string{"intact", "new-synapses", "new-patterns", "old-patterns", "old-synapses"} {
				for _, cycles := range []int{1, 2, 4, 8} {
					r := uncaLoad(t, checkpoint)
					at := r.nowLocked().Add(time.Second)
					cue, _ := continuityFrames(continuityLessons[0], "thought-trace", "D", at)
					B, C := fixtureLabels.Native.NodeIDs, fixtureLabels.Measurements
					A := idtPopulation(idtObservation(t, r, cue))
					for _, p := range r.brain.Patterns.All() {
						if cut == "new-patterns" && slices.Contains(C, p.Result) || cut == "old-patterns" && slices.Contains(B, p.Result) {
							p.Weight = 0
						}
					}
					sources, targets := A, B
					if cut == "new-synapses" {
						sources, targets = B, C
					}
					if cut == "new-synapses" || cut == "old-synapses" {
						for _, source := range sources {
							for _, target := range targets {
								if edge := r.brain.Registry.GetByID(source).FindDynamicSynapse(target, false); edge != nil {
									edge.Weight, edge.Dynamic.Weight = 0, 0
								}
							}
						}
					}
					now := at.Add(time.Millisecond)
					r.SetClock(NewFixedClock(now))
					before := r.activation.SnapshotState()
					microsteps := r.activation.Microsteps()
					output, err := r.CognitiveThink(cycles)
					s1Check(t, err)
					steps := r.activation.Microsteps() - microsteps
					s := r.activation.SnapshotState()
					frozen := s.ObservationPrediction
					if k.NativeDigest(before.ObservationPrediction) != k.NativeDigest(frozen) ||
						k.NativeDigest(before.ContextState) != k.NativeDigest(s.ContextState) ||
						k.NativeDigest(before.Pending) != k.NativeDigest(s.Pending) {
						t.Fatal("thought changed the factual boundary, context or pending forecasts")
					}
					live := r.brain.AssessObservedPrediction(A, frozen.Patterns, output.Prediction.State)
					prefix := &k.ObservationTrace{Context: [][]k.NodeID{A}, Stimulus: [][]k.NodeID{B}}
					conditioned, witness := r.activation.PreviewCreditWitness(prefix, now)
					populations := map[string]any{}
					for label, ids := range map[string][]k.NodeID{"A": A, "B": B, "C": C} {
						nodes := map[k.NodeID]any{}
						for _, id := range ids {
							nodes[id] = []float64{output.Activations[id], output.Prediction.State[id], output.Prediction.Confidence[id]}
						}
						populations[label] = nodes
					}
					var pulses []map[string]any
					for _, source := range B {
						for _, target := range C {
							if edge := r.brain.Registry.GetByID(source).FindDynamicSynapse(target, false); edge != nil {
								p := edge.Activation
								if math.IsNaN(p) || math.IsInf(p, 0) {
									t.Fatal("non-finite synaptic activation")
								}
								pulses = append(pulses, map[string]any{"source": source, "target": target, "weight": edge.Weight, "last_pulse_after_preview": p})
							}
						}
					}
					interpreted, err := r.InterpretCognitive(output, Observation{})
					s1Check(t, err)
					rows = append(rows, map[string]any{"ablation": cut, "cycles": cycles, "api_calls": 1,
						"microsteps": steps, "trace": s.LastTrace, "factual_credit": frozen.Patterns, "A": output.PredictionAssessment, "B": live,
						"C": conditioned, "C_witness": witness, "populations": populations, "bridge_pulses": pulses,
						"answer": interpreted.Answer,
					})
				}
			}
			s1Write(t, filepath.Join(out, "diagnosis-"+brain+".json"), map[string]any{"replay": replay, "rows": rows})
		})
	}
}

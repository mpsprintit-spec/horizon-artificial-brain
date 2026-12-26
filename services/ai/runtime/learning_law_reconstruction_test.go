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

type relayFeedbackState struct {
	Patterns        map[k.PatternID][2]float64
	Synapses        map[k.NodeID]k.DynamicState
	Representations map[k.NodeID][]float64
}

func relayFeedbackParameters(r *BrainRuntime, source []k.NodeID, target []k.NodeID) relayFeedbackState {
	out := relayFeedbackState{
		Patterns: make(map[k.PatternID][2]float64), Synapses: make(map[k.NodeID]k.DynamicState), Representations: make(map[k.NodeID][]float64),
	}
	for _, p := range r.brain.Patterns.All() {
		if slices.Contains(target, p.Result) {
			out.Patterns[p.ID] = [2]float64{p.Weight, p.Confidence}
		}
	}
	for _, s := range r.brain.Registry.GetByID(source[0]).OutboundAll() {
		if s != nil && !s.Inhibitory && slices.Contains(target, s.TargetID) {
			out.Synapses[s.TargetID] = s.Dynamic
		}
	}
	for _, id := range target {
		out.Representations[id] = slices.Clone(r.brain.Registry.GetByID(id).Representation)
	}
	return out
}

func TestHorizonLearningLawObservability(t *testing.T) {
	root, out := os.Getenv("HORIZON_LAW_PARENT"), os.Getenv("HORIZON_LAW_OUT")
	if root == "" || out == "" {
		t.Skip("requires restored LearnExperience package")
	}
	relay := idtField("relay", idtOutcome, .83)
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			dir := filepath.Join(out, brain)
			s1Check(t, os.MkdirAll(dir, 0700))
			base := filepath.Join(root, "parent/history", brain, "results-v2/D/final.json")
			archived := filepath.Join(root, "revision-results", brain, "E")
			replay := phase2Replay(t, base, filepath.Join(archived, "final.json"), filepath.Join(archived, "education.wal"))
			t.Logf("archived replay=%v", replay)
			t.Run("controlled", func(t *testing.T) {
				rows := map[string]any{}
				negative := idtField("relay", idtOutcome, -.83)
				resistance := idtField("new-output", "verified-contact-resistance/sample-1", .79)
				alias := negative
				alias.FieldID = "neighbor"
				for _, test := range []struct {
					name       string
					fields     []SensorField
					version    int
					newContext bool
					offset     time.Duration
					confidence float64
				}{
					{"old-unmeasured", []SensorField{resistance}, 0, false, 0, 1},
					{"confirmed", []SensorField{relay}, 1, false, 0, 1},
					{"contradicted", []SensorField{negative}, 1, false, 0, 1},
					{"unmeasured", []SensorField{resistance}, 1, false, 0, 1},
					{"missing", nil, 1, false, 0, 1},
					{"additional", []SensorField{negative, resistance}, 1, false, 0, 1},
					{"different-field-same-scope", []SensorField{alias}, 1, false, 0, 1},
					{"changed-context", []SensorField{negative}, 1, true, 0, 1},
					{"capture-before-forecast", []SensorField{negative}, 1, false, -time.Second, 1},
					{"zero-confidence", []SensorField{negative}, 1, false, 0, 0},
				} {
					r := uncaLoad(t, base)
					o := NewCognitiveOrchestrator(r)
					if test.version == 0 {
						r.dynamicsEncoding = k.EvidenceProvenanceDynamics
					}
					at := r.nowLocked().Add(time.Second)
					cue, frame := continuityFrames(continuityLessons[0], "law-observe", "D", at)
					cue.TrackContribution = "forecast"
					read, err := o.processSensorObservation(cue, test.version)
					s1Check(t, err)
					target := read.Answer.NodeIDs
					source := idtPopulation(read)
					if len(target) != 4 || len(source) != 4 {
						t.Fatalf("fixture lost forecast: target %v source %v", target, source)
					}
					before := relayFeedbackParameters(r, source, target)
					actual := frame.Clone()
					actual.Fields = slices.Clone(test.fields)
					for i := range actual.Fields {
						actual.Fields[i].TemporalOffsetNS = int64(test.offset)
					}
					if test.newContext {
						actual.SessionID = "new-episode"
					}
					actual.Confidence = test.confidence
					if len(actual.Fields) == 0 {
						if _, err := o.processSensorObservation(actual, test.version); err == nil {
							t.Fatal("accepted a frame with no measurement")
						}
					} else {
						_, err := o.processSensorObservation(actual, test.version)
						s1Check(t, err)
					}
					after := relayFeedbackParameters(r, source, target)
					var weaker, written, shifted int
					for id, p := range before.Patterns {
						if after.Patterns[id][0] < p[0] {
							weaker++
						}
					}
					for id, s := range before.Synapses {
						if s.LastModification != after.Synapses[id].LastModification {
							written++
						}
					}
					for id, v := range before.Representations {
						if !slices.Equal(v, after.Representations[id]) {
							shifted++
						}
					}
					trace, _ := r.brain.LastSensoryTrace(actual.Source, actual.Modality)
					if test.name == "missing" {
						trace.PredictionError = 0
					}
					rows[test.name] = map[string]any{"before": before, "after": after, "weakened_patterns": weaker, "changed_synapses": written, "shifted_predictions": shifted, "error": trace.PredictionError}
					t.Logf("%s E=%.10f patterns_down=%d synapses_modified=%d representation_shift=%d", test.name, trace.PredictionError, weaker, written, shifted)
					switch test.name {
					case "old-unmeasured", "contradicted", "additional":
						if weaker != 4 || written != 4 || trace.PredictionError <= 0 {
							t.Errorf("%s: expected four weakened forecast patterns and four revised projected links", test.name)
						}
					case "confirmed":
						if weaker != 0 {
							t.Errorf("confirmation weakened %d forecast patterns", weaker)
						}
					default:
						if weaker != 0 || written != 0 || shifted != 0 || trace.PredictionError != 0 {
							t.Errorf("%s: unknown forecast received correction", test.name)
						}
					}
				}
				s1Write(t, filepath.Join(dir, "controlled.json"), rows)
			})
			t.Run("retention-checkpoints", func(t *testing.T) {
				parent := filepath.Join(archived, "final.json")
				r := uncaLoad(t, parent)
				walPath := filepath.Join(dir, "education.wal")
				wal := creditOpen(t, walPath, r)
				at := r.nowLocked().Add(time.Second)
				cue, outcome := continuityFrames(continuityLessons[0], "law-stage1", "D", at)
				outcome.Fields = []SensorField{idtField("new-output", "verified-contact-resistance/sample-1", .79)}
				_, err := r.ProcessSensorObservation(cue)
				s1Check(t, err)
				_, err = r.ProcessSensorObservation(outcome)
				s1Check(t, err)
				immediate := filepath.Join(dir, "immediate.json")
				discoveryCheckpoint(t, r, immediate, outcome.Timestamp)
				context := cue.Clone()
				context.SampleID, context.SessionID = "law-context", "law-context"
				context.Timestamp = at.Add(time.Second)
				_, err = r.ProcessSensorObservation(context)
				s1Check(t, err)
				contextual := filepath.Join(dir, "context.json")
				discoveryCheckpoint(t, r, contextual, context.Timestamp)
				delayed := context.Timestamp.Add(24 * time.Hour)
				_, _, err = r.ThinkAt(1, delayed)
				s1Check(t, err)
				final := filepath.Join(dir, "final.json")
				discoveryCheckpoint(t, r, final, delayed)
				r.SetEventLog(nil)
				s1Check(t, wal.Close())
				recovery := phase2Replay(t, parent, final, walPath)
				s1Write(t, filepath.Join(dir, "replay.json"), map[string]any{"historical": replay, "candidate": recovery})
			})
		})
	}
}

func BenchmarkHorizonMeasurementFeedback(b *testing.B) {
	root := os.Getenv("HORIZON_LAW_PARENT")
	if root == "" {
		b.Skip("requires restored LearnExperience package")
	}
	r := uncaLoad(b, filepath.Join(root, "parent/history/raw/results-v2/D/final.json"))
	observed, ok := r.brain.LastSensoryTrace("replacement-instrument", "virtual-instruments")
	if !ok {
		b.Fatal("fixture has no native sensory trace")
	}
	observed.Timestamp = r.nowLocked().Add(time.Second)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		r.brain.MeasurementFeedback(observed)
	}
}

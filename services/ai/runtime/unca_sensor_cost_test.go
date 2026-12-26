//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

// The same harness is compiled at 9380220 and at the diagnostic revision.
// Time spent validating and reading an archive is reported independently.
var sensorBenchEncoded []k.NodeID

func BenchmarkUNCASensorCost(b *testing.B) {
	source, dataset := os.Getenv("P2_GROUNDED"), os.Getenv("HORIZON_SENSOR_PANEL")
	if source == "" || dataset == "" {
		b.Skip("requires the same authentic parent and audit panel for both revisions")
	}
	parent := NewBrainRuntime(k.NewBrain())
	if err := parent.RestoreCheckpoint(source); err != nil {
		b.Fatal(err)
	}
	raw, err := os.ReadFile(dataset)
	if err != nil {
		b.Fatal(err)
	}
	var panel []struct {
		Left struct{ Input *k.ObservationTrace }
	}
	if err = json.Unmarshal(raw, &panel); err != nil || len(panel) == 0 {
		b.Fatal("invalid panel", err)
	}
	raw, err = os.ReadFile(os.Getenv("P2_PORTS"))
	if err != nil {
		b.Fatal(err)
	}
	var ports cwPort
	if err = json.Unmarshal(raw, &ports); err != nil {
		b.Fatal(err)
	}
	cue := panel[0].Left.Input.Canonical()
	at := propTime(parent).Add(time.Second)
	_, _, err = parent.Process(Event{ID: "benchmark-example", EpisodeID: "benchmark-example", ResetContext: true,
		Timestamp: at, Cycles: 1, NeuralTrace: cue})
	if err != nil {
		b.Fatal(err)
	}
	snapshot := parent.activation.SnapshotState()
	if snapshot.ObservationPrediction == nil {
		b.Fatal("benchmark input did not produce observed prediction")
	}
	forecast := snapshot.ObservationPrediction
	rows := parent.brain.Patterns.CPSPrepare(cue, nil, at)
	before := rows.Resolve(cue.Data, nil)
	outcome := parent.activation.PredictionAssessment(at, parent.dynamicsEncoding)
	if len(outcome.NodeIDs) == 0 {
		b.Fatal("no benchmark outcome")
	}
	experience := learning.Experience{NeuralContext: cue.Context, NeuralData: cue.Data,
		NeuralSequence: append(k.ClonePopulationFrames(cue.Stimulus), outcome.NodeIDs), Reliability: 1,
		Source: "historical-apparatus-observation", Modality: "virtual-physical"}

	b.Run("ADC", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			sensorBenchEncoded = ports.encode(float64(i%1000) / 1000)
		}
	})
	b.Run("CanonicalSensor", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			_ = cue.Canonical()
		}
	})
	b.Run("PrepareAndMatch", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			_ = parent.brain.Patterns.PredictRecurrent(cue, nil, at)
		}
	})
	b.Run("MatchCached", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			_ = rows.Resolve(cue.Data, nil)
		}
	})
	b.Run("Modulation", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			channels := before
			parent.brain.Patterns.ModulatePatterns(&channels, cue)
		}
	})
	b.Run("Assessment", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			_ = parent.brain.AssessObservedPrediction(cue.Stimulus[len(cue.Stimulus)-1], forecast.Patterns, forecast.Prediction)
		}
	})
	for _, traced := range []bool{false, true} {
		b.Run(fmt.Sprintf("PreviewTrace%t", traced), func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if traced {
					parent.activation.DCCT = a.NewConvergingTrace("benchmark")
				}
				_ = parent.activation.PreviewLearnedPopulation(cue, at)
				parent.activation.DCCT = nil
			}
		})
	}
	step := 0
	b.Run("NativePlastAndObservation", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			step++
			id := fmt.Sprintf("benchmark-physical-%d", step)
			_, _, err := parent.Process(Event{ID: id, EpisodeID: id, ResetContext: true,
				Timestamp: at.Add(time.Duration(step) * time.Millisecond), Cycles: 1, NeuralTrace: cue})
			if err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("ArchiveExperience", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			x := experience
			step++
			id := fmt.Sprintf("benchmark-archived-%d", step)
			x.ExperienceID = id
			x.CausalGroup = id
			x.IndependenceGroup = id
			_, err := parent.LearnExperience(x, at.Add(time.Duration(step)*time.Millisecond))
			if err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("Checkpoint", func(b *testing.B) {
		b.ReportAllocs()
		path := filepath.Join(b.TempDir(), "native-checkpoint.json")
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			if err := parent.Checkpoint(path); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("FullRestore", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			r := NewBrainRuntime(k.NewBrain())
			if err := r.RestoreCheckpoint(source); err != nil {
				b.Fatal(err)
			}
		}
	})
}

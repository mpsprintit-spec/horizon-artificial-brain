package activation

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func assessmentFixture(trace *DCTrace, redundant bool) (*Engine, Request, k.NodeID) {
	brain := k.NewBrain()
	a := brain.Store("fixture source one")
	b := brain.Store("fixture source two")
	reader := brain.Store("fixture candidate one")
	other := brain.Store("fixture candidate two")
	side := brain.Store("fixture disconnected")
	middle := reader
	otherWeight := .50
	if redundant {
		middle = brain.Store("fixture convergence")
		brain.Connect(a, middle, 1, 1, true)
		brain.Connect(b, middle, 1, 1, true)
		brain.Connect(middle, reader, 1, 1, false)
	} else {
		brain.Connect(a, reader, .4, 1, false)
	}
	brain.Connect(b, side, .8, 1, false)
	at := time.Unix(1720000000, 0).UTC()
	cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{{a.ID, b.ID}}}
	for i := 0; i < 8; i++ {
		for _, pair := range []struct {
			node   k.NodeID
			weight float64
		}{{reader.ID, .04}, {other.ID, otherWeight}} {
			tr := cue.Clone()
			tr.Stimulus = append(tr.Stimulus, []k.NodeID{pair.node})
			brain.Patterns.LearnOrderedTraceWithEvidence(tr, pair.node, pair.weight, .8,
				k.ExperienceEvidence{Timestamp: at.Add(-time.Second)})
		}
	}
	e := NewEngine(brain)
	e.DCCT = trace
	dynamics := k.CurrentDynamics
	req := Request{DynamicsEncoding: &dynamics, NeuralTrace: cue, EpisodeID: "assessment-fixture",
		ResetContext: true, Now: at, Cycles: 1}
	if redundant {
		req.ContextBoosts = map[k.NodeID]float64{middle.ID: .4}
	}
	return e, req, reader.ID
}

func TestDCAssessmentCausalBoundary(t *testing.T) {
	type measuredContrast struct {
		Fixture            string
		Group              DCGroup
		Effect, Measured   bool
		ScoreAbsoluteError float64
	}
	var rows []measuredContrast
	var traces []*DCTrace
	tp, fp, fn, tn := 0, 0, 0, 0
	for _, fixture := range []string{"individual", "redundant-inhibition"} {
		redundant := fixture != "individual"
		base := NewConvergingTrace(fixture)
		e, req, reader := assessmentFixture(base, redundant)
		e.ActivateWith(req)
		factual := e.PredictionAssessment(req.Now, k.CurrentDynamics)
		if base.Assessment == nil || !slices.Equal(factual.NodeIDs, base.Assessment.Read.NodeIDs) ||
			len(factual.Alternatives) != 2 {
			t.Fatal("fixture failed to exercise two native alternatives", factual)
		}
		traces = append(traces, base)
		// Check the collective ranking effect separately from the gated forecast.
		raw := func(a *DCAssessment, key int, estimate bool) k.NodeID {
			j, _ := a.Read.SelectPopulation(func(i int) float64 {
				s := a.Scores[i]
				if estimate {
					return s.V - s.D[key]
				}
				return s.V
			}, false)
			if j < 0 {
				return 0
			}
			return a.Read.Alternatives[j].NodeIDs[0]
		}
		if factual.Confidence <= k.PopulationContinuationConfidence || slices.Contains(factual.NodeIDs, reader) {
			t.Fatal(factual)
		}
		jointOnly := false
		var keys []int
		for key := range base.Groups {
			keys = append(keys, key)
		}
		slices.Sort(keys)
		for _, key := range keys {
			group := base.Groups[key]
			if group.Mode != DCBoth || key < 0 && len(group.Members) < 2 {
				continue
			}
			intervention := NewDCTrace(fixture, false, nil)
			intervention.Cuts = map[DCAddress]DCMode{}
			for _, member := range group.Members {
				intervention.Cuts[base.Events[member-1].Address] = group.Mode
			}
			cut, same, _ := assessmentFixture(intervention, redundant)
			cut.ActivateWith(same)
			for address := range intervention.Cuts {
				event := intervention.Events[address.K-1]
				if event.Address != address || event.Signed.V != 0 || event.Confidence.V != 0 {
					t.Fatal("the physical oracle did not cut the declared event", address)
				}
			}
			cutRead := cut.PredictionAssessment(same.Now, k.CurrentDynamics)
			estimated := slices.IndexFunc(base.Assessment.Selections, func(x DCSelection) bool { return x.Key == key })
			changed := !slices.Equal(factual.NodeIDs, cutRead.NodeIDs)
			maxError := 0.0
			for i, score := range base.Assessment.Scores {
				actual := score.V - intervention.Assessment.Scores[i].V
				maxError = max(maxError, math.Abs(score.D[key]-actual))
			}
			if estimated >= 0 && changed {
				tp++
				x := base.Assessment.Selections[estimated]
				if !slices.Equal(x.Selected, cutRead.NodeIDs) || x.Confidence != cutRead.Confidence {
					t.Fatal("wrong counterfactual identity or confidence", x, cutRead)
				}
			} else if estimated >= 0 {
				fp++
			} else if changed {
				fn++
			} else {
				tn++
			}
			before, after := raw(base.Assessment, 0, false), raw(intervention.Assessment, 0, false)
			if raw(base.Assessment, key, true) != after {
				t.Fatal("raw counterfactual failed")
			}
			if redundant && before != after && len(group.Members) > 1 {
				sole := after == reader
				for _, member := range group.Members {
					if raw(base.Assessment, singleton(member, DCBoth), true) != before {
						sole = false
					}
				}
				jointOnly = jointOnly || sole
			}
			rows = append(rows, measuredContrast{fixture, group, estimated >= 0, changed, maxError})
			if maxError > 1e-10 {
				t.Fatalf("selection score contrast differs for %s %v: %g", fixture, group, maxError)
			}
		}
		if redundant && !jointOnly {
			t.Fatal("no independent joint-only selection case")
		}
	}
	if tp != 0 || tn == 0 || fn > 0 || fp > 0 {
		t.Fatalf("unexpected confusion matrix TP=%d FP=%d FN=%d TN=%d", tp, fp, fn, tn)
	}
	t.Logf("TP=%d FP=%d FN=%d TN=%d", tp, fp, fn, tn)
	if dir := os.Getenv("UNCA_CAUSAL_LAB"); dir != "" {
		file, err := os.Create(filepath.Join(dir, "selection-contrasts.json"))
		if err != nil {
			t.Fatal(err)
		}
		err = json.NewEncoder(file).Encode(map[string]any{"tp": tp, "fp": fp, "fn": fn, "tn": tn, "rows": rows, "traces": traces})
		if closeErr := file.Close(); err != nil || closeErr != nil {
			t.Fatal(err, closeErr)
		}
	}
}

func BenchmarkDCAssessmentBoundary(b *testing.B) {
	for _, instrumented := range []bool{false, true} {
		name := "engine"
		if instrumented {
			name = "with-dcct"
		}
		b.Run(name, func(b *testing.B) {
			e, req, _ := assessmentFixture(nil, true)
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				if instrumented {
					e.DCCT = NewConvergingTrace("assessment-fixture")
				}
				e.ActivateWith(req)
				e.PredictionAssessment(req.Now, k.CurrentDynamics)
			}
		})
	}
}

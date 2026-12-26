package activation

import (
	"math"
	"testing"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestWeightUpdatesAreMonotoneOnUnitGrid(t *testing.T) {
	for _, bounds := range [][2]float64{{0, 1}, {.05, .95}, {.02, .95}, {0, .95}} {
		for wi := 0; wi <= 1000; wi++ {
			weight := float64(wi) / 1000
			for di := -200; di <= 200; di++ {
				delta := float64(di) / 1000
				got := weightAfterPlasticity(weight, delta, bounds[0], bounds[1], true)
				if got < 0 || got > 1 || (delta > 0 && got < weight) ||
					(delta < 0 && got > weight) || (delta == 0 && got != weight) {
					t.Fatalf("bounds=%v w=%g dw=%g got=%g", bounds, weight, delta, got)
				}
			}
		}
	}
}

func TestActiveWeightOperatorsPreserveDirectionAndSeparateDecay(t *testing.T) {
	knowledgeBase := knowledge.NewBrain()
	source, target := knowledgeBase.Store("source"), knowledgeBase.Store("target")
	at := time.Unix(500, 0).UTC()
	knowledgeBase.ConnectAt(source, target, .04, .8, false, at)
	edge := source.FindDynamicSynapse(target.ID, false)
	engine := NewEngine(knowledgeBase)
	dynamics := knowledge.MonotoneLearningDynamics
	prediction := map[knowledge.NodeID]float64{source.ID: 1, target.ID: 1}
	observed := map[knowledge.NodeID]float64{source.ID: 1}
	engine.ApplyPredictionErrorPlasticityWithDynamics(prediction, observed, .5, at, dynamics)
	if edge.Weight != .04 || edge.Confidence >= .8 {
		t.Fatalf("prediction correction w=%g q=%g", edge.Weight, edge.Confidence)
	}
	before := edge.Confidence
	engine.ApplyConsequencePlasticityWithDynamics(-1, .5, at, dynamics)
	if edge.Weight != .04 || edge.Confidence >= before {
		t.Fatalf("consequence correction w=%g q=%g", edge.Weight, edge.Confidence)
	}
	previous := &ObservationPrediction{At: at, Source: map[knowledge.NodeID]float64{source.ID: 1}, Prediction: prediction}
	measurements := []knowledge.ObservedMeasurement{{CapturedAt: at, Actual: map[knowledge.NodeID]float64{target.ID: 0}}}
	before = edge.Confidence
	if err, ok := engine.applyMeasurementFeedback(previous, measurements, at, dynamics); !ok || err != 1 || edge.Weight != .04 || edge.Confidence >= before {
		t.Fatalf("measured correction E=%g w=%g q=%g", err, edge.Weight, edge.Confidence)
	}

	observed[target.ID] = 1
	for _, inhibited := range []bool{false, true} {
		unit := knowledgeBase.Store(map[bool]string{false: "excited", true: "inhibited"}[inhibited])
		knowledgeBase.ConnectAt(source, unit, .98, .8, inhibited, at)
		synapse := source.FindDynamicSynapse(unit.ID, inhibited)
		observed[unit.ID] = 1
		engine.ApplyActivityPlasticityWithDynamics(observed, observed, at, dynamics)
		if synapse.Weight != .98 {
			t.Fatalf("positive update inverted for inhibitory=%t w=%g", inhibited, synapse.Weight)
		}
	}
	knowledgeBase.ApplyMemoryDynamicsWithEncoding(at, dynamics)
	before = edge.Weight
	knowledgeBase.ApplyMemoryDynamicsWithEncoding(at.Add(24*time.Hour), dynamics)
	if edge.Weight >= before {
		t.Fatalf("elapsed time alone did not reduce eligible weight: %g -> %g", before, edge.Weight)
	}
}

func TestWeightBoundAlternativesHaveFiniteRecurrentPropagation(t *testing.T) {
	now := time.Unix(500, 0).UTC()
	for _, bounds := range [][2]float64{{0, 1}, {.05, .95}} {
		brain := knowledge.NewBrain()
		a, b, c := brain.Store("a"), brain.Store("b"), brain.Store("c")
		for _, connection := range []struct {
			from, to   *knowledge.ConceptNode
			inhibitory bool
		}{{a, b, false}, {b, c, false}, {c, a, false}, {a, c, true}, {c, b, true}} {
			w := weightAfterPlasticity(.94, .2, bounds[0], bounds[1], true)
			brain.ConnectAt(connection.from, connection.to, w, .99, connection.inhibitory, now)
		}
		e := NewEngine(brain)
		state, confidence := map[knowledge.NodeID]float64{a.ID: 1}, map[knowledge.NodeID]float64{a.ID: 1}
		for cycle := 0; cycle < 128; cycle++ {
			state[a.ID] = 1
			state, confidence = e.advance(state, confidence, now, 1)
			for _, band := range []map[knowledge.NodeID]float64{state, confidence} {
				for _, value := range band {
					if math.IsNaN(value) || math.IsInf(value, 0) || value < 0 || value >= 2 {
						t.Fatalf("bounds=%v cycle=%d activation/confidence=%g", bounds, cycle, value)
					}
				}
			}
		}
		t.Logf("bounds=%v 128 cycles A/B/C=%.6g/%.6g/%.6g", bounds, state[a.ID], state[b.ID], state[c.ID])
	}
}

func TestUnknownNotPerfect(t *testing.T) {
	b := knowledge.NewBrain()
	n := b.Store("n")
	e := NewEngine(b)
	now := time.Unix(800, 0)
	p := &ObservationPrediction{At: now, Prediction: map[knowledge.NodeID]float64{n.ID: 1}}
	for _, known := range []bool{false, true} {
		m := knowledge.ObservedMeasurement{CapturedAt: now, Actual: map[knowledge.NodeID]float64{}}
		if known {
			m.Actual[n.ID] = 1
		}
		x, ok := e.applyMeasurementFeedback(p, []knowledge.ObservedMeasurement{m}, now, knowledge.MonotoneLearningDynamics)
		if x != 0 || ok != known {
			t.Fatal(x, ok, known)
		}
	}
}

// Intervene on the hidden continuation only. The new measured cue must
// remain the sole empirical source even if a connected thought is active.
func TestBoundContinuationIsolation(t *testing.T) {
	for _, arm := range []string{"connected", "expired", "reset", "absent", "disconnected"} {
		b := knowledge.NewBrain()
		h := b.Store("h")
		x := b.Store("x")
		e := NewEngine(b)
		at := time.Unix(600, 0)
		if arm != "disconnected" {
			b.ConnectAt(h, x, .6, .8, false, at)
		}
		e.contextState = &ContextState{EpisodeID: "one"}
		e.observationPrediction = &ObservationPrediction{At: at}
		if arm != "absent" {
			e.thoughtContinuation = &ThoughtContinuation{Populations: [][]knowledge.NodeID{{h.ID}}}
		}
		now := at.Add(time.Millisecond)
		if arm == "expired" {
			now = at.Add(knowledge.ContextMaxAge + time.Second)
		}
		d := knowledge.ScopedConsequenceDynamics
		result := e.ActivateWith(Request{EpisodeID: "one", ResetContext: arm == "reset", StimulusNodeIDs: []knowledge.NodeID{x.ID}, DynamicsEncoding: &d, Now: now, Responses: map[knowledge.NodeID]float64{x.ID: .7}, ObservedMeasurements: []knowledge.ObservedMeasurement{}})
		t.Log(arm, result.Activations, e.LastObservedPopulation())
		if (result.Activations[h.ID] > 0) != (arm == "connected") || e.LastObservedPopulation()[h.ID] != 0 || e.LastObservedPopulation()[x.ID] != 1 || result.ErrorStatus != "unverified" {
			t.Fatal(arm)
		}
	}
}

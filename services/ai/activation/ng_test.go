package activation

import (
	"encoding/json"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"os"
	"testing"
	"time"
)

func TestExperienceScope(t *testing.T) {
	now := time.Unix(1800000000, 0)
	e := NewEngine(k.NewBrain())
	e.thoughtContinuation = &ThoughtContinuation{Populations: [][]k.NodeID{{5}}, Support: map[k.NodeID]float64{3: .3, 4: .2}}
	e.lastTrace = &k.ObservationTrace{Stimulus: [][]k.NodeID{{1, 2}}, Context: [][]k.NodeID{{6}}, Data: [][]k.NodeID{{7}}}
	e.contextState = &ContextState{EpisodeID: "a"}
	e.observationPrediction = &ObservationPrediction{At: now}
	read := func(ep string, at time.Time, x, y, z k.NodeID) map[k.NodeID]float64 {
		return e.ExperienceSupport([][]k.NodeID{{2, x}, {4}}, [][]k.NodeID{{y}}, [][]k.NodeID{{z}}, ep, at)
	}
	if read("b", now, 1, 6, 7) != nil || read("a", now.Add(3*time.Minute), 1, 6, 7) != nil || read("a", now.Add(-1), 1, 6, 7) != nil || read("a", now, 8, 6, 7) != nil || read("a", now, 1, 8, 7) != nil || read("a", now, 1, 6, 8) != nil {
		t.Fatal("scope leak")
	}
	ok := read("a", now, 1, 6, 7)
	if len(ok) != 1 || ok[3] != .3 || read("a", now, 1, 6, 7) != nil {
		t.Fatal(ok)
	}
}
func TestGrowthAccounting(t *testing.T) {
	at := time.Unix(1800000000, 0).UTC()
	b := k.NewBrain()
	a := b.StoreSurfaceAt("a", at, k.WrittenTextEncoding)
	z := b.StoreSurfaceAt("z", at, k.WrittenTextEncoding)
	e := NewEngine(b)
	var rows []map[string]any
	prev, total := 0., 0.
	record := func(op string) {
		s := a.FindDynamicSynapse(z.ID, false)
		if s.Weight != s.Dynamic.Weight {
			t.Fatal("unsynced")
		}
		d := s.Weight - prev
		total += d
		rows = append(rows, map[string]any{"op": op, "before": prev, "after": s.Weight, "delta": d, "confidence": s.Confidence, "frequency": s.Dynamic.Frequency, "eligibility": s.Dynamic.Eligibility})
		prev = s.Weight
	}
	connect := func(w float64) {
		b.ConnectPopulationAt(map[k.NodeID]float64{a.ID: 1}, []k.NodeID{z.ID, z.ID}, w, .8, at)
	}
	connect(.6)
	record("create")
	connect(.2)
	record("weak-positive")
	if prev != .6 {
		t.Fatal(prev)
	}
	connect(.9)
	record("reinforce")
	pre := map[k.NodeID]float64{a.ID: 1}
	post := map[k.NodeID]float64{z.ID: 1}
	e.ApplyActivityPlasticityWithDynamics(pre, post, at, k.CurrentDynamics)
	record("activity")
	p := &ObservationPrediction{At: at, Source: pre, Prediction: post}
	check := func(obs map[k.NodeID]float64, valid bool) {
		_, ok := e.applyMeasurementFeedback(p, []k.ObservedMeasurement{{CapturedAt: at, Actual: obs}}, at, k.CurrentDynamics)
		if valid != ok {
			t.Fatal(ok)
		}
	}
	saved := prev
	check(nil, false)
	record("missing")
	if prev != saved {
		t.Fatal("missing")
	}
	check(post, true)
	record("equal")
	if prev != saved {
		t.Fatal("equal")
	}
	check(map[k.NodeID]float64{z.ID: 0}, true)
	record("correction")
	if prev >= saved {
		t.Fatal("direction")
	}
	b.ApplyMemoryDynamicsWithEncoding(at, k.CurrentDynamics)
	record("settle")
	b.ApplyMemoryDynamicsWithEncoding(at.Add(24*time.Hour), k.CurrentDynamics)
	record("day")
	if math.Abs(total-prev) > 1e-12 {
		t.Fatal(total, prev)
	}
	if path := os.Getenv("NG_DELTA"); path != "" {
		buf, _ := json.MarshalIndent(rows, "", "  ")
		if err := os.WriteFile(path, buf, 0600); err != nil {
			t.Fatal(err)
		}
	}
}

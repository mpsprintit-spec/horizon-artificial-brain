package activation

import (
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"testing"
	"time"
)

func TestObservedBoundary(t *testing.T) {
	t0 := time.Unix(1, 0)
	p := &ObservationPrediction{Stream: "s", EpisodeID: "a", Sample: "x", At: t0}
	req := Request{Stream: "s", EpisodeID: "a", Sample: "y", Now: t0.Add(time.Second)}
	cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{{1}}}
	c := &ThoughtContinuation{Populations: [][]k.NodeID{{3}}, Support: map[k.NodeID]float64{3: .4}}
	for _, bad := range []func(*Request){func(r *Request) { r.Now = t0 }, func(r *Request) { r.Now = t0.Add(k.ContextMaxAge) }, func(r *Request) { r.Stream = "b" }, func(r *Request) { r.EpisodeID = "b" }, func(r *Request) { r.Sample = "x" }} {
		r := req
		bad(&r)
		if sameStream(r, p) {
			t.Fatal(r)
		}
	}
	if observedSupport(req, p, cue, c, true) != nil {
		t.Fatal("reset")
	}
	e := NewEngine(k.NewBrain())
	e.contextState = &ContextState{EpisodeID: "a"}
	e.lastTrace = &k.ObservationTrace{Stimulus: [][]k.NodeID{{2}}}
	o := &ObservationPrediction{EpisodeID: "a", Stream: "s", Sample: "y", At: req.Now, Source: map[k.NodeID]float64{2: 1}, Prior: observedSupport(req, p, cue, c, false)}
	e.observationPrediction = o.Clone()
	read := func(id k.NodeID, at time.Time) float64 {
		return e.ExperienceSupport([][]k.NodeID{{1}, {id}}, nil, nil, "a", at)[3]
	}
	if read(3, req.Now) != 0 || read(2, t0) != 0 || read(2, t0.Add(k.ContextMaxAge)) != 0 || read(2, req.Now) != .4 || read(2, req.Now) != 0 || o.Prior.Support[3] != .4 {
		t.Fatal("eligibility")
	}
}

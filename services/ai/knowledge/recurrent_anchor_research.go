//go:build horizon_direct_handoff

package knowledge

import "time"

// Research-only index for a frozen read snapshot. It has no policy, target
// list, goal key or width cap; the native matcher still scores all eligible
// patterns and their competitors. Rebuild after structural edits.
type RecurrentAnchorResearch struct {
	buckets  map[NodeID][]*PatternSynapse
	wildcard []*PatternSynapse
	total    int
}

func NewRecurrentAnchorResearch(all []*PatternSynapse) *RecurrentAnchorResearch {
	x := &RecurrentAnchorResearch{buckets: map[NodeID][]*PatternSynapse{}, total: len(all)}
	freq := map[NodeID]int{}
	valid := []*PatternSynapse{}
	for _, p := range all {
		if p.Dynamics != OrderedDynamics || p.Observation == nil || len(p.Observation.Stimulus) < 2 {
			continue
		}
		f := p.Observation.Stimulus[len(p.Observation.Stimulus)-2]
		valid = append(valid, p)
		for _, id := range f {
			freq[id]++
		}
	}
	for _, p := range valid {
		f := p.Observation.Stimulus[len(p.Observation.Stimulus)-2]
		if len(f) == 0 {
			x.wildcard = append(x.wildcard, p)
			continue
		}
		id := f[0]
		for _, v := range f[1:] {
			if freq[v] < freq[id] || freq[v] == freq[id] && v < id {
				id = v
			}
		}
		x.buckets[id] = append(x.buckets[id], p)
	}
	return x
}
func (x *RecurrentAnchorResearch) Inventory() (int, int, int, int) {
	entries := len(x.wildcard)
	for _, l := range x.buckets {
		entries += len(l)
	}
	return x.total, len(x.buckets), entries, len(x.wildcard)
}
func (x *RecurrentAnchorResearch) Predict(tr *ObservationTrace, hist []ContextSample, at time.Time) (OrderedPatternPrediction, int) {
	p := NewPatternIndex()
	if tr != nil {
		// The penultimate stimulus (last prefix frame) participates in any
		// nonempty suffix bag match, and its anchor must be present in at least
		// one incoming frame even if that population is a superset or reordered.
		for _, s := range x.wildcard {
			p.patterns[s.ID] = s
		}
		seen := map[NodeID]bool{}
		for _, f := range tr.Stimulus {
			for _, id := range f {
				if seen[id] {
					continue
				}
				seen[id] = true
				for _, s := range x.buckets[id] {
					p.patterns[s.ID] = s
				}
			}
		}
	}
	return p.PredictRecurrent(tr, hist, at), len(p.patterns)
}

func NewFrozenPatternScanResearch(all []*PatternSynapse) *PatternIndex {
	p := NewPatternIndex()
	for _, a := range all {
		p.patterns[a.ID] = a
	}
	return p
}

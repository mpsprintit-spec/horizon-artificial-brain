package knowledge

import "slices"

// CreditWitness uses the same per-result max mass aggregation as the native
// readout. Ties are retained jointly, never assigned independent causality.
func (p *PatternIndex) CreditWitness(credit map[PatternID]float64, output []NodeID) []PatternID {
	if p == nil || len(output) == 0 {
		return nil
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	mass := make(map[NodeID]float64, len(output))
	valid := make(map[PatternID]float64)
	for id, support := range credit {
		r := p.patterns[id]
		if r == nil || r.Dynamics != OrderedDynamics || r.Observation == nil || len(r.Observation.Stimulus) < 2 || !slices.Equal(r.Observation.Stimulus[len(r.Observation.Stimulus)-1], output) {
			continue
		}
		m := min(1e6, float64(max(int64(0), r.Frequency))) * finiteUnit(r.Weight) * finiteUnit(r.Confidence) * finiteUnit(support)
		if m <= 0 {
			continue
		}
		valid[id] = m
		mass[r.Result] = max(mass[r.Result], m)
	}
	ids := make([]PatternID, 0, len(valid))
	for id, m := range valid {
		if mass[p.patterns[id].Result] == m {
			ids = append(ids, id)
		}
	}
	slices.Sort(ids)
	return ids
}

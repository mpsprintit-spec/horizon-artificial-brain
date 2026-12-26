//go:build horizon_direct_handoff

package knowledge

import "slices"

// GroundedNumericalRelation reads an exact, already grounded landmark from
// the canonical projection inventory. It does not recruit units at inference.
func (k *KnowledgeBase) GroundedNumericalRelation(v NeuralVector) []NodeID {
	k.projectionMu.RLock()
	defer k.projectionMu.RUnlock()
	for _, p := range k.ProjectionPopulations {
		if p.Scope == nil && slices.Equal(p.Prototype, v.Values) {
			return writtenPopulationIDs(p)
		}
	}
	return nil
}

// ExactNumericalRelationWitnesses checks the address on actual winning native
// witnesses. A similar address is not a valid dereference. Choice and scores
// remain those of the existing L1 mechanism.
func (p *PatternIndex) ExactNumericalRelationWitnesses(witnesses []PatternID, landmark, address []NodeID) []PatternID {
	p.mu.RLock()
	defer p.mu.RUnlock()
	var exact []PatternID
	for _, id := range witnesses {
		x := p.patterns[id]
		if x == nil || x.Observation == nil {
			continue
		}
		trace := x.Observation
		if len(trace.Stimulus) == 2 && len(trace.Context) == 1 && len(trace.Data) == 0 &&
			slices.Equal(trace.Stimulus[0], landmark) && slices.Equal(trace.Context[0], address) {
			exact = append(exact, id)
		}
	}
	return exact
}

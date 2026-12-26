package knowledge

import (
	"slices"
	"sort"
	"time"
)

// ApplyObservedAssociationFeedback handles an explicit supervised population
// transition. A different observed successor is counterevidence to existing
// outgoing alternatives. It does not delete history or increment confirmation
// frequency for those alternatives. Context-specific pattern credit is separate.
func (k *KnowledgeBase) ApplyObservedAssociationFeedback(sources []NodeID, actual []NodeID, confidence float64, now time.Time) {
	if k == nil || len(actual) == 0 {
		return
	}
	observed := map[NodeID]bool{}
	for _, id := range actual {
		observed[id] = true
	}
	k.mu.Lock()
	defer k.mu.Unlock()
	native := k.NativeOwnershipLocked()
	for _, source := range sources {
		node := k.Registry.GetByID(source)
		if node == nil {
			continue
		}
		for _, s := range node.OutboundAll() {
			if s == nil || s.Inhibitory || observed[s.TargetID] || (native.Enabled() && (native.Has(source) || native.Has(s.TargetID))) {
				continue
			}
			delta := ReconsolidationGain * clamp01(confidence) * clamp01(s.Dynamic.Weight) * clamp01(s.Dynamic.Confidence)
			if delta <= 0 {
				continue
			}
			s.Dynamic.Weight = clamp01(s.Dynamic.Weight - delta)
			s.Dynamic.Confidence = clamp01(s.Dynamic.Confidence - delta*.5)
			s.Dynamic.LastModification = now
			syncSynapseLegacyState(s)
		}
	}
}

// ObservedActionCredit selects the existing context-free action/outcome traces
// whose first source belongs to the runtime-validated action binding.
func (p *PatternIndex) ObservedActionCredit(sources map[NodeID]float64, predicted map[NodeID]float64) map[PatternID]float64 {
	out := map[PatternID]float64{}
	p.mu.RLock()
	defer p.mu.RUnlock()
	for _, pattern := range p.patterns {
		if pattern.Dynamics == LegacyDynamics && len(pattern.Context) == 0 && len(pattern.Sequence) >= 2 && sources[pattern.Sequence[0].NodeID] > 0 && predicted[pattern.Result] > 0 {
			out[pattern.ID] = clamp01(predicted[pattern.Result])
		}
	}
	return out
}

// ApplyObservedPatternFeedback revises only channels credited by the actual
// prior cue/context. History and experience counts remain intact. This is
// numeric outcome feedback, never semantic contradiction recognition.
func (p *PatternIndex) ApplyObservedPatternFeedback(credit map[PatternID]float64, actual map[NodeID]float64, errorSignal float64) {
	p.applyObservedPatternFeedback(credit, actual, errorSignal, false)
}

// ApplyMeasuredPatternFeedback can revise only results with a measured discrepancy.
func (p *PatternIndex) ApplyMeasuredPatternFeedback(credit map[PatternID]float64, discrepancy map[NodeID]float64, errorSignal float64) {
	p.applyObservedPatternFeedback(credit, discrepancy, errorSignal, true)
}

func (p *PatternIndex) applyObservedPatternFeedback(credit map[PatternID]float64, actual map[NodeID]float64, errorSignal float64, scoped bool) {
	if p == nil || errorSignal <= 0 || len(actual) == 0 {
		return
	}
	ids := make([]PatternID, 0, len(credit))
	for id := range credit {
		ids = append(ids, id)
	}
	sort.Slice(ids, func(i, j int) bool { return ids[i] < ids[j] })
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, id := range ids {
		pattern := p.patterns[id]
		if pattern == nil {
			continue
		}
		delta := ReconsolidationGain * clamp01(errorSignal) * clamp01(credit[id])
		outcome, measured := actual[pattern.Result]
		if scoped && !measured {
			continue
		}
		if outcome <= 0 {
			delta = -delta
		}
		pattern.Weight = clamp01(pattern.Weight + delta)
		pattern.Confidence = clamp01(pattern.Confidence + delta*.5)
	}
}

// ApplyScopedExperienceFeedback limits disconfirmation to prior hypotheses
// with identical ordered evidence and an explicitly shared contradiction set.
// Different or incomplete contextual evidence supplies no negative evidence
// about another learned association.
func (p *PatternIndex) ApplyScopedExperienceFeedback(trace *ObservationTrace, evidence ExperienceEvidence, confidence float64, now time.Time) {
	if evidence.ContradictionSet == "" || evidence.Reliability <= 0 || len(trace.Stimulus) < 2 {
		return
	}
	cue := &ObservationTrace{Stimulus: trace.Stimulus[:len(trace.Stimulus)-1], Context: trace.Context, Data: trace.Data}
	credit := p.PredictRecurrent(cue, nil, now).Credit
	actual := make(map[NodeID]float64, len(trace.Stimulus[len(trace.Stimulus)-1]))
	for _, id := range trace.Stimulus[len(trace.Stimulus)-1] {
		actual[id] = 1
	}

	p.mu.RLock()
	for id := range credit {
		pattern := p.patterns[id]
		if pattern == nil || pattern.Observation == nil || len(pattern.Observation.Stimulus) < 2 || actual[pattern.Result] > 0 {
			delete(credit, id)
			continue
		}
		prior := pattern.Observation
		if !samePopulationFrames(prior.Stimulus[:len(prior.Stimulus)-1], cue.Stimulus) ||
			!samePopulationFrames(prior.Context, cue.Context) || !samePopulationFrames(prior.Data, cue.Data) {
			delete(credit, id)
			continue
		}
		if !slices.ContainsFunc(pattern.Evidence, func(previous ExperienceEvidence) bool {
			return previous.ContradictionSet == evidence.ContradictionSet && previous.ExperienceID != evidence.ExperienceID
		}) {
			delete(credit, id)
		}
	}
	p.mu.RUnlock()
	p.ApplyObservedPatternFeedback(credit, actual, confidence*evidence.Reliability)
}

func samePopulationFrames(a, b [][]NodeID) bool {
	return slices.EqualFunc(a, b, func(a, b []NodeID) bool { return slices.Equal(a, b) })
}

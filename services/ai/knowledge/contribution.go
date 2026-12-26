// Sparse contextual conductances. Edge addresses are recorded by propagation,
// never supplied by a learner or used to interpret what a population means.
package knowledge

import (
	"slices"
	"time"
)

type ConductedEdge struct {
	Source     NodeID       `json:"source"`
	Target     NodeID       `json:"target"`
	Inhibitory bool         `json:"inhibitory,omitempty"`
	Kind       RelationKind `json:"kind,omitempty"`
	Lag        int          `json:"lag,omitempty"`
}
type ContributionGroup struct {
	Edges    []ConductedEdge `json:"edges,omitempty"`
	Patterns []PatternID     `json:"patterns,omitempty"`
}

// DownstreamObservationBinding archives a measured consequence of an
// acknowledged forecast without using it as a direct test of that forecast.
const DownstreamObservationBinding = 2

type ObservationBinding struct {
	Version               int               `json:"version,omitempty"`
	CueDataFrames         int               `json:"cue_data_frames,omitempty"`
	FeedbackContextFrames int               `json:"feedback_context_frames,omitempty"`
	Group                 ContributionGroup `json:"group"`
	Observations          uint64            `json:"observations"`
	ContextFrames         int               `json:"context_frames,omitempty"`
}
type ConductanceRef struct {
	Outcome PatternID `json:"outcome"`
	Slot    int       `json:"slot"`
}
type ConductanceHistory struct {
	Refs []ConductanceRef `json:"refs"`
}

func addConductance(h **ConductanceHistory, r ConductanceRef) {
	if *h == nil {
		*h = &ConductanceHistory{}
	}
	if !slices.Contains((*h).Refs, r) {
		(*h).Refs = append((*h).Refs, r)
	}
}
func (k *KnowledgeBase) ConductedSynapse(e ConductedEdge) *Synapse {
	n := k.Registry.GetByID(e.Source)
	if n == nil {
		return nil
	}
	for _, s := range n.Synapses[e.Target] {
		if s != nil && s.Kind == e.Kind && s.Inhibitory == e.Inhibitory {
			return s
		}
	}
	return nil
}

// Runtime serializes validation and application. The ordered learner owns the
// trajectory. Each participating relation carries only references to groups.
func (k *KnowledgeBase) BindConsequence(g ContributionGroup, cue, observation *ObservationTrace, emitted []NodeID, at time.Time, id string, version int) bool {
	return k.BindConsequenceWithDynamics(g, cue, observation, emitted, at, id, version, LegacyDynamics)
}

func (k *KnowledgeBase) BindConsequenceWithDynamics(g ContributionGroup, cue, observation *ObservationTrace, emitted []NodeID, at time.Time, id string, version int, dynamics DynamicsEncoding) bool {
	if len(g.Patterns)+len(g.Edges) == 0 || len(emitted) == 0 || observation == nil || len(observation.Stimulus) == 0 {
		return false
	}
	for _, edge := range g.Edges {
		if k.ConductedSynapse(edge) == nil {
			return false
		}
	}
	p := k.Patterns
	tr := &ObservationTrace{Context: append(ClonePopulationFrames(cue.Context), ClonePopulationFrames(cue.Stimulus)...), Data: ClonePopulationFrames(observation.Data), Stimulus: append([][]NodeID{slices.Clone(emitted)}, ClonePopulationFrames(observation.Stimulus)...)}
	// Preserve the feedback's own context in the neural representation.
	tr.Data = append(ClonePopulationFrames(observation.Context), tr.Data...)
	if version >= 1 {
		tr.Data = append(ClonePopulationFrames(cue.Data), tr.Data...)
	}
	evidence := ExperienceEvidence{ExperienceID: id, Timestamp: at, Modality: "observed-consequence"}
	var target *PatternSynapse
	if dynamics.HasCompleteOutcome() {
		p.mu.RLock()
		for _, id := range g.Patterns {
			if p.patterns[id] == nil {
				p.mu.RUnlock()
				return false
			}
		}
		p.mu.RUnlock()
		patterns := p.LearnOrderedPopulationWithEvidence(tr, .5, .5, evidence)
		if len(patterns) > 0 {
			// One receipt and conductance witness per observed population.
			target = patterns[0]
		}
	} else {
		target = p.LearnOrderedTraceWithEvidence(tr, tr.Stimulus[len(tr.Stimulus)-1][0], .5, .5, evidence)
	}
	if target == nil {
		return false
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, id := range g.Patterns {
		if p.patterns[id] == nil {
			return false
		}
	}
	slot := len(target.Bindings)
	for i, b := range target.Bindings {
		if b.Version == version && (version == 0 || b.CueDataFrames == len(cue.Data)) && b.FeedbackContextFrames == len(observation.Context) && b.ContextFrames == len(cue.Context) && slices.Equal(b.Group.Edges, g.Edges) && slices.Equal(b.Group.Patterns, g.Patterns) {
			slot = i
			break
		}
	}
	if slot == len(target.Bindings) {
		target.Bindings = append(target.Bindings, ObservationBinding{Version: version, Group: g, ContextFrames: len(cue.Context), FeedbackContextFrames: len(observation.Context)})
	}
	if version >= 1 {
		target.Bindings[slot].CueDataFrames = len(cue.Data)
	}
	if target.Bindings[slot].Observations < 1<<53 {
		target.Bindings[slot].Observations++
	}
	p.hasCredit = true
	ref := ConductanceRef{target.ID, slot}
	for _, id := range g.Patterns {
		addConductance(&p.patterns[id].Conductance, ref)
	}
	for _, edge := range g.Edges {
		addConductance(&k.ConductedSynapse(edge).Dynamic.Conductance, ref)
	}
	return true
}

// Contextual gain is a sensory association, with one unit of prior mass.
// Simultaneous contributors must still transmit. Physical feedback order is
// retained in the stored trajectory and in its linearly weighted population.
func (p *PatternIndex) gain(h *ConductanceHistory, cue *ObservationTrace, active map[NodeID]bool, ready func(ContributionGroup) bool, alignment func([]NodeID) float64) float64 {
	if h == nil || cue == nil {
		return 1
	}
	var sum, n float64
	for _, r := range h.Refs {
		q := p.patterns[r.Outcome]
		if q == nil || q.Observation == nil || r.Slot < 0 || r.Slot >= len(q.Bindings) {
			continue
		}
		b := q.Bindings[r.Slot]
		if b.Version == DownstreamObservationBinding {
			continue
		}
		tr := q.Observation
		if b.ContextFrames < 0 || b.ContextFrames >= len(tr.Context) || len(tr.Stimulus) < 2 || !orderedSuffixMatches(tr.Context[:b.ContextFrames], cue.Context) || !orderedSuffixMatches(tr.Context[b.ContextFrames:], cue.Stimulus) || !ready(b.Group) {
			continue
		}
		if b.Version == 1 {
			if b.CueDataFrames > len(tr.Data) || !orderedSuffixMatches(tr.Data[:b.CueDataFrames], cue.Data) {
				continue
			}
			// Read the learned temporal correlation against the relation's own
			// output tuning. The current cue is used only as the antecedent.
			frames := tr.Stimulus[1:]
			later := 0.
			for i, frame := range frames {
				later += float64(i+1) * alignment(frame)
			}
			later /= float64(len(frames)*(len(frames)+1)) / 2
			payload := tr.Data[b.CueDataFrames:]
			for _, frame := range payload {
				later += alignment(frame)
			}
			later /= float64(1 + len(payload))
			n += float64(b.Observations)
			sum += float64(b.Observations) * (later - 1)
			continue
		}
		if len(active) == 0 {
			continue
		}
		frames := tr.Stimulus[1:]
		denom := float64(len(frames)*(len(frames)+1)) / 2
		score := 0.0
		for i, f := range frames {
			for _, x := range f {
				if active[x] {
					score += float64(i+1) / (denom * float64(len(f)))
				}
			}
		}
		for _, f := range tr.Data {
			a := 0.
			for _, x := range f {
				if active[x] {
					a += 1 / float64(len(f))
				}
			}
			score += a
		}
		sum += float64(b.Observations) * score / float64(1+len(tr.Data))
		n += float64(b.Observations)
	}
	return 1 + sum/(1+n)
}
func (p *PatternIndex) SynapticGain(h *ConductanceHistory, cue *ObservationTrace, sensory map[NodeID]bool, ready func(ContributionGroup) bool, alignment func([]NodeID) float64) float64 {
	if h == nil {
		return 1
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.gain(h, cue, sensory, ready, alignment)
}
func SensoryContext(c *ObservationTrace) map[NodeID]bool {
	if c == nil {
		return nil
	}
	set := map[NodeID]bool{}
	for _, stream := range [][][]NodeID{c.Context, c.Data} {
		for _, f := range stream {
			for _, id := range f {
				set[id] = true
			}
		}
	}
	return set
}
func (p *PatternIndex) ModulatePatterns(ch *OrderedPatternPrediction, cue *ObservationTrace) {
	if len(ch.Credit) == 0 {
		return
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	active := SensoryContext(cue)

	gains := map[PatternID]float64{}
	peak := 1.
	changed := false
	ready := func(g ContributionGroup) bool {
		for _, id := range g.Patterns {
			if ch.Credit[id] <= 0 {
				return false
			}
		}
		return len(g.Edges) == 0
	}
	for id := range ch.Credit {
		q := p.patterns[id]
		if q != nil && q.Conductance != nil {
			population := q.Observation.Stimulus[len(q.Observation.Stimulus)-1]
			v := p.gain(q.Conductance, cue, active, ready, func(frame []NodeID) float64 {
				hits := 0
				for _, id := range frame {
					if slices.Contains(population, id) {
						hits++
					}
				}
				return float64(hits) / float64(len(frame))
			})
			gains[id] = v
			changed = changed || v != 1
			peak = max(peak, v)
		}
	}
	if !changed {
		return
	}
	ch.Transmission = map[NodeID]float64{}
	for id, q := range ch.Credit {
		g, found := gains[id]
		if !found {
			g = 1
		}
		g /= peak
		ch.Credit[id] = q * g
		if r := p.patterns[id]; r != nil {
			ch.Transmission[r.Result] = max(ch.Transmission[r.Result], g)
		}
	}
}

func (p *PatternIndex) HasContributionLearning() bool {
	p.mu.RLock()
	defer p.mu.RUnlock()
	return p.hasCredit
}

// LocalAlignment reads the ordinary excitatory tuning of the receiving
// population. An unrelated sensor requires a learned projection before its
// observations can discriminate conductance. No knowledge name is involved.
func (k *KnowledgeBase) LocalAlignment(receiver NodeID, frame []NodeID) float64 {
	n := k.Registry.GetByID(receiver)
	if n == nil || len(frame) == 0 {
		return 0
	}
	total := 0.
	for _, id := range frame {
		if id == receiver {
			total++
			continue
		}
		v := 0.
		for _, s := range n.Synapses[id] {
			if s != nil && !s.Inhibitory {
				v = max(v, clamp01(s.Weight)*clamp01(s.Confidence))
			}
		}
		total += v
	}
	return total / float64(len(frame))
}

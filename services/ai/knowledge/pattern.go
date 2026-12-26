package knowledge

import (
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type PatternID int64

type PatternStep struct {
	NodeID     NodeID        `json:"node_id"`
	Position   int           `json:"position"`
	Delta      time.Duration `json:"delta"`
	Activation float64       `json:"activation"`
}
type ContextFrame struct {
	NodeID     NodeID  `json:"node_id"`
	Activation float64 `json:"activation"`
	Weight     float64 `json:"weight"`
}
type PatternTrace struct {
	Sequence []PatternStep
	Context  []ContextFrame
}
type PatternSynapse struct {
	Conductance *ConductanceHistory  `json:"conductance,omitempty"`
	Bindings    []ObservationBinding `json:"observation_bindings,omitempty"`
	Dynamics    DynamicsEncoding     `json:"dynamics_encoding,omitempty"`
	Observation *ObservationTrace    `json:"ordered_observation,omitempty"`
	ID          PatternID            `json:"id"`
	Members     []NodeID             `json:"members"`
	Sequence    []PatternStep        `json:"sequence,omitempty"`
	Context     []ContextFrame       `json:"context,omitempty"`
	Result      NodeID               `json:"result"`
	Weight      float64              `json:"weight"`
	Confidence  float64              `json:"confidence"`
	Frequency   int64                `json:"frequency"`
	Evidence    []ExperienceEvidence `json:"evidence,omitempty"`
}
type PatternIndex struct {
	hasCredit bool
	mu        sync.RWMutex
	nextID    PatternID
	patterns  map[PatternID]*PatternSynapse
}

func NewPatternIndex() *PatternIndex {
	return &PatternIndex{nextID: 1, patterns: map[PatternID]*PatternSynapse{}}
}
func memberKey(members []NodeID) string {
	sorted := append([]NodeID{}, members...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] < sorted[j] })
	parts := make([]string, len(sorted))
	for i, id := range sorted {
		parts[i] = strconv.FormatInt(int64(id), 10)
	}
	return strings.Join(parts, ",")
}
func sequenceKey(sequence []PatternStep) string {
	parts := make([]string, 0, len(sequence))
	for _, step := range sequence {
		parts = append(parts, strconv.FormatInt(int64(step.NodeID), 10)+":"+strconv.Itoa(step.Position)+":"+strconv.FormatInt(int64(step.Delta), 10))
	}
	return strings.Join(parts, ",")
}
func contextKey(context []ContextFrame) string {
	sorted := append([]ContextFrame{}, context...)
	sort.Slice(sorted, func(i, j int) bool {
		if sorted[i].NodeID == sorted[j].NodeID {
			return sorted[i].Activation < sorted[j].Activation
		}
		return sorted[i].NodeID < sorted[j].NodeID
	})
	parts := make([]string, 0, len(sorted))
	for _, f := range sorted {
		parts = append(parts, strconv.FormatInt(int64(f.NodeID), 10)+":"+strconv.FormatFloat(f.Activation, 'g', -1, 64))
	}
	return strings.Join(parts, ",")
}
func normalizeSequence(sequence []PatternStep) []PatternStep {
	out := append([]PatternStep(nil), sequence...)
	for i := range out {
		out[i].Position = i
		out[i].Activation = clamp01(out[i].Activation)
	}
	return out
}
func normalizeContext(context []ContextFrame) []ContextFrame {
	out := append([]ContextFrame(nil), context...)
	for i := range out {
		out[i].Activation = clamp01(out[i].Activation)
		out[i].Weight = clamp01(out[i].Weight)
	}
	return out
}
func sequenceFromMembers(members []NodeID) []PatternStep {
	sequence := make([]PatternStep, len(members))
	for i, id := range members {
		sequence[i] = PatternStep{NodeID: id, Position: i, Activation: 1}
	}
	return sequence
}
func mergeSequence(existing, incoming []PatternStep, frequency int64) []PatternStep {
	if len(existing) != len(incoming) || frequency <= 0 {
		return append([]PatternStep(nil), incoming...)
	}
	merged := append([]PatternStep(nil), existing...)
	n := float64(frequency)
	for i := range merged {
		merged[i].Delta = time.Duration((float64(merged[i].Delta)*n + float64(incoming[i].Delta)) / (n + 1))
		merged[i].Activation = clamp01((merged[i].Activation*n + incoming[i].Activation) / (n + 1))
	}
	return merged
}
func mergeContext(existing, incoming []ContextFrame, frequency int64) []ContextFrame {
	if frequency <= 0 {
		return append([]ContextFrame(nil), incoming...)
	}
	byID := make(map[NodeID]ContextFrame, len(existing)+len(incoming))
	for _, f := range existing {
		byID[f.NodeID] = f
	}
	n := float64(frequency)
	for _, f := range incoming {
		if old, ok := byID[f.NodeID]; ok {
			old.Activation = clamp01((old.Activation*n + f.Activation) / (n + 1))
			old.Weight = clamp01((old.Weight*n + f.Weight) / (n + 1))
			byID[f.NodeID] = old
		} else {
			byID[f.NodeID] = f
		}
	}
	out := make([]ContextFrame, 0, len(byID))
	for _, f := range byID {
		out = append(out, f)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].NodeID < out[j].NodeID })
	return out
}
func appendEvidence(existing []ExperienceEvidence, incoming ExperienceEvidence) []ExperienceEvidence {
	if incoming.ExperienceID == "" && incoming.Source == "" && incoming.Modality == "" && incoming.Timestamp.IsZero() && incoming.IndependenceGroup == "" && incoming.CausalLink == "" && incoming.ContradictionSet == "" {
		return existing
	}
	for _, e := range existing {
		if incoming.ExperienceID != "" && e.ExperienceID == incoming.ExperienceID {
			return existing
		}
	}
	incoming.Reliability = clamp01(incoming.Reliability)
	return append(existing, incoming)
}
func (p *PatternIndex) Learn(members []NodeID, result NodeID, weight, confidence float64) *PatternSynapse {
	return p.learn(members, sequenceFromMembers(members), nil, result, weight, confidence, nil)
}
func (p *PatternIndex) LearnTrace(sequence []PatternStep, context []ContextFrame, result NodeID, weight, confidence float64) *PatternSynapse {
	return p.LearnTraceWithEvidence(sequence, context, result, weight, confidence, ExperienceEvidence{})
}
func (p *PatternIndex) LearnTraceWithEvidence(sequence []PatternStep, context []ContextFrame, result NodeID, weight, confidence float64, evidence ExperienceEvidence) *PatternSynapse {
	sequence = normalizeSequence(sequence)
	context = normalizeContext(context)
	members := make([]NodeID, len(sequence))
	for i, s := range sequence {
		members[i] = s.NodeID
	}
	return p.learn(members, sequence, context, result, weight, confidence, &evidence)
}
func (p *PatternIndex) learn(members []NodeID, sequence []PatternStep, context []ContextFrame, result NodeID, weight, confidence float64, evidence *ExperienceEvidence) *PatternSynapse {
	p.mu.Lock()
	defer p.mu.Unlock()
	legacy := len(context) == 0 && sequenceKey(sequence) == sequenceKey(sequenceFromMembers(members))
	var existing *PatternSynapse
	for _, candidate := range p.patterns {
		if candidate.Dynamics != LegacyDynamics {
			continue
		}
		if candidate.Result != result {
			continue
		}
		matches := false
		if legacy {
			matches = memberKey(candidate.Members) == memberKey(members)
		} else {
			matches = sequenceKey(candidate.Sequence) == sequenceKey(sequence) && contextKey(candidate.Context) == contextKey(context)
		}
		if !matches {
			continue
		}
		if existing == nil || candidate.ID < existing.ID {
			existing = candidate
		}
	}
	if existing != nil {
		frequency := existing.Frequency
		if frequency < 0 {
			frequency = 0
		}
		existing.Weight = clamp01((existing.Weight*float64(frequency) + weight) / float64(frequency+1))
		existing.Confidence = clamp01(1 - (1-existing.Confidence)*(1-confidence))
		existing.Sequence = mergeSequence(existing.Sequence, sequence, frequency)
		existing.Context = mergeContext(existing.Context, context, frequency)
		if evidence != nil {
			existing.Evidence = appendEvidence(existing.Evidence, *evidence)
		}
		existing.Frequency = frequency + 1
		return existing
	}
	ps := &PatternSynapse{ID: p.nextID, Members: append([]NodeID{}, members...), Sequence: append([]PatternStep(nil), sequence...), Context: append([]ContextFrame(nil), context...), Result: result, Weight: clamp01(weight), Confidence: clamp01(confidence), Frequency: 1}
	if evidence != nil {
		ps.Evidence = appendEvidence(nil, *evidence)
	}
	p.patterns[p.nextID] = ps
	p.nextID++
	return ps
}
func (p *PatternIndex) Match(candidateIDs []NodeID) []*PatternSynapse {
	p.mu.RLock()
	defer p.mu.RUnlock()
	set := map[NodeID]bool{}
	for _, id := range candidateIDs {
		set[id] = true
	}
	var matches []*PatternSynapse
	for _, pattern := range p.patterns {
		if len(pattern.Members) == 0 {
			continue
		}
		all := true
		for _, m := range pattern.Members {
			if !set[m] {
				all = false
				break
			}
		}
		if all {
			matches = append(matches, pattern)
		}
	}
	sort.Slice(matches, func(i, j int) bool {
		if len(matches[i].Members) != len(matches[j].Members) {
			return len(matches[i].Members) > len(matches[j].Members)
		}
		return matches[i].Confidence*matches[i].Weight > matches[j].Confidence*matches[j].Weight
	})
	return matches
}
func (p *PatternIndex) MatchTrace(sequence []PatternStep, context []ContextFrame) []*PatternSynapse {
	sequence = normalizeSequence(sequence)
	context = normalizeContext(context)
	p.mu.RLock()
	defer p.mu.RUnlock()
	candidateSet := make(map[NodeID]bool, len(sequence))
	for _, step := range sequence {
		candidateSet[step.NodeID] = true
	}
	type scored struct {
		pattern *PatternSynapse
		score   float64
	}
	var matches []scored
	for _, pattern := range p.patterns {
		if len(pattern.Members) == 0 || len(pattern.Sequence) == 0 {
			continue
		}
		all := true
		for _, id := range pattern.Members {
			if !candidateSet[id] {
				all = false
				break
			}
		}
		if !all {
			continue
		}
		score := (sequenceSimilarity(pattern.Sequence, sequence)*.7 + contextSimilarity(pattern.Context, context)*.3) * clamp01(pattern.Weight) * clamp01(pattern.Confidence)
		matches = append(matches, scored{pattern, score})
	}
	sort.Slice(matches, func(i, j int) bool { return matches[i].score > matches[j].score })
	out := make([]*PatternSynapse, len(matches))
	for i, m := range matches {
		out[i] = m.pattern
	}
	return out
}
func (p *PatternIndex) CompleteTrace(cue []PatternStep, context []ContextFrame) []*PatternSynapse {
	cue = normalizeSequence(cue)
	context = normalizeContext(context)
	if len(cue) == 0 {
		return nil
	}
	p.mu.RLock()
	defer p.mu.RUnlock()
	type scored struct {
		pattern *PatternSynapse
		score   float64
	}
	matches := make([]scored, 0)
	for _, pattern := range p.patterns {
		if len(pattern.Sequence) < len(cue) {
			continue
		}
		score := 0.0
		for i := range cue {
			if pattern.Sequence[i].NodeID == cue[i].NodeID {
				score += 1
			}
		}
		best := score / float64(len(cue))
		if best == 0 {
			continue
		}
		contextScore := contextSimilarity(pattern.Context, context)
		strength := clamp01(pattern.Weight) * clamp01(pattern.Confidence)
		score = best*.65 + contextScore*.15 + strength*.20 + minFloat(float64(pattern.Frequency), 10)/100
		matches = append(matches, scored{pattern, score})
	}
	sort.Slice(matches, func(i, j int) bool { return matches[i].score > matches[j].score })
	out := make([]*PatternSynapse, len(matches))
	for i, m := range matches {
		out[i] = m.pattern
	}
	return out
}
func minFloat(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}
func sequenceSimilarity(a, b []PatternStep) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	limit := len(a)
	if len(b) < limit {
		limit = len(b)
	}
	positionScore, temporalScore, activationScore := 0.0, 0.0, 0.0
	for i := 0; i < limit; i++ {
		if a[i].NodeID != b[i].NodeID {
			continue
		}
		positionScore++
		activationScore += 1 - abs(a[i].Activation-b[i].Activation)
		if i == 0 {
			temporalScore++
		} else {
			da, db := float64(a[i].Delta), float64(b[i].Delta)
			denom := da + db
			if denom == 0 {
				temporalScore++
			} else {
				d := abs(da-db) / denom
				if d > 1 {
					d = 1
				}
				temporalScore += 1 - d
			}
		}
	}
	lengthScore := float64(limit) / float64(maxInt(len(a), len(b)))
	return clamp01((positionScore/float64(limit))*.55+(temporalScore/float64(limit))*.25+(activationScore/float64(limit))*.20) * lengthScore
}
func contextSimilarity(a, b []ContextFrame) float64 {
	if len(a) == 0 || len(b) == 0 {
		if len(a) == 0 && len(b) == 0 {
			return 1
		}
		return 0
	}
	bByID := make(map[NodeID]ContextFrame, len(b))
	for _, f := range b {
		bByID[f.NodeID] = f
	}
	matched := 0.0
	for _, f := range a {
		if other, ok := bByID[f.NodeID]; ok {
			matched += (1 - abs(f.Activation-other.Activation)) * (1 - abs(f.Weight-other.Weight))
		}
	}
	return clamp01(matched / float64(maxInt(len(a), len(b))))
}
func abs(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}
func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
}
func (p *PatternIndex) All() []*PatternSynapse {
	p.mu.RLock()
	defer p.mu.RUnlock()
	out := make([]*PatternSynapse, 0, len(p.patterns))
	for _, ps := range p.patterns {
		out = append(out, ps)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}
func (p *PatternIndex) ResultsFor(id NodeID) []*PatternSynapse {
	p.mu.RLock()
	defer p.mu.RUnlock()
	var out []*PatternSynapse
	for _, ps := range p.patterns {
		if ps.Result == id {
			out = append(out, ps)
		}
	}
	return out
}

package activation

import (
	"cmp"
	"errors"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"slices"
	"time"
)

const VerifiedConsequenceVersion = 2
const connectVerifiedConsequence = true

const maxPending = 8
const maxRecordedPulses = 1 << 16
const creditWindow = 2 * time.Minute

type PendingContribution struct {
	VerifiedEpisode string              `json:"verified_episode,omitempty"`
	Witness         *DCWitness          `json:"dcct_witness,omitempty"`
	At              time.Time           `json:"at"`
	Cue             *k.ObservationTrace `json:"cue"`
	Output          []k.NodeID          `json:"output"`
	Group           k.ContributionGroup `json:"group"`
}

func clonePending(in map[string]PendingContribution) map[string]PendingContribution {
	if len(in) == 0 {
		return nil
	}
	out := map[string]PendingContribution{}
	for key, v := range in {
		out[key] = cloneCredit(v)
	}
	return out
}

type pulseRecord struct {
	edge  k.ConductedEdge
	delta float64
}
type flowStep struct {
	pulses     []pulseRecord
	sum        map[k.NodeID]float64
	overridden map[k.NodeID]bool
	carry      map[k.NodeID]float64
}
type activityFlow struct {
	cue              *k.ObservationTrace
	sensory          map[k.NodeID]bool
	steps            []flowStep
	sources          []map[k.NodeID]float64
	record, overflow bool
	size             int
}

func newFlow(p *k.PatternIndex, cue *k.ObservationTrace, record bool) *activityFlow {
	if !record && !p.HasContributionLearning() {
		return nil
	}
	return &activityFlow{cue: cue, sensory: k.SensoryContext(cue), record: record}
}
func (f *activityFlow) begin(state map[k.NodeID]float64) {
	const window = 64
	if len(f.sources) == window {
		copy(f.sources, f.sources[1:])
		f.sources = f.sources[:window-1]
		if f.record {
			f.overflow = true
			f.steps = nil
		}
	}
	f.sources = append(f.sources, state)
}
func (f *activityFlow) ready(kb *k.Brain, g k.ContributionGroup) bool {
	if len(g.Edges) == 0 {
		return false
	}
	for _, edge := range g.Edges {
		j := len(f.sources) - 1 - edge.Lag
		if j < 0 || j >= len(f.sources) || f.sources[j][edge.Source] <= 0 {
			return false
		}
		s := kb.ConductedSynapse(edge)
		if s == nil || s.Weight*s.Confidence == 0 {
			return false
		}
	}
	return true
}
func (f *activityFlow) capture(targets []k.NodeID) []k.ConductedEdge {
	if f == nil || f.overflow {
		return nil
	}
	active := map[k.NodeID]bool{}
	for _, id := range targets {
		active[id] = true
	}
	var edges []k.ConductedEdge
	for j := len(f.steps) - 1; j >= 0; j-- {
		step := f.steps[j]
		before := map[k.NodeID]bool{}
		for id := range active {
			if !step.overridden[id] && squash(step.sum[id]) != squash(step.sum[id]-step.carry[id]) {
				before[id] = true
			}
		}
		for _, p := range step.pulses {
			e := p.edge
			if !active[e.Target] || step.overridden[e.Target] {
				continue
			}
			sum := step.sum[e.Target]
			if squash(sum) == squash(sum-p.delta) {
				continue
			}
			e.Lag = len(f.steps) - 1 - j
			edges = append(edges, e)
			before[e.Source] = true
			if len(edges) > 1024 {
				return nil
			}
		}
		active = before
	}
	slices.SortFunc(edges, func(a, b k.ConductedEdge) int {
		if v := cmp.Compare(a.Lag, b.Lag); v != 0 {
			return v
		}
		if v := cmp.Compare(a.Source, b.Source); v != 0 {
			return v
		}
		if v := cmp.Compare(a.Target, b.Target); v != 0 {
			return v
		}
		if a.Inhibitory != b.Inhibitory {
			if a.Inhibitory {
				return -1
			}
			return 1
		}
		return cmp.Compare(a.Kind, b.Kind)
	})
	return slices.Compact(edges)
}
func (e *Engine) CheckContribution(id, kind, feedback string, at time.Time) error {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if kind != "" {
		if (kind != "activation" && kind != "forecast" && kind != DCUse) || len(id) == 0 || len(id) > 128 || feedback != "" {
			return errors.New("invalid contribution request")
		}
		count := 0
		for _, entry := range e.pending {
			if at.Sub(entry.At) <= creditWindow {
				count++
			}
		}
		if prior, exists := e.pending[id]; exists && at.Sub(prior.At) <= creditWindow {
			return errors.New("duplicate pending contribution")
		}
		if count >= maxPending {
			return errors.New("pending contribution capacity reached")
		}
	}
	if feedback != "" {
		v, ok := e.pending[feedback]
		if !ok || !at.After(v.At) || at.Sub(v.At) > creditWindow {
			return errors.New("no eligible earlier output")
		}
	}
	return nil
}
func (e *Engine) remember(id string, v PendingContribution) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.pending == nil {
		e.pending = map[string]PendingContribution{}
	}
	for k, x := range e.pending {
		if v.At.Sub(x.At) > creditWindow {
			if x.Witness != nil {
				e.dcExpired = append(e.dcExpired, DCExpiry{k, x.At, v.At, len(x.Witness.Origins)})
				if e.dcStatus.Episode == k {
					e.dcStatus.State = "expired"
				}
			}
			delete(e.pending, k)
		}
	}
	if len(v.Group.Edges)+len(v.Group.Patterns) > 0 {
		e.pending[id] = v
	}
}
func (e *Engine) ApplyConsequence(feedback, id string, tr *k.ObservationTrace, at time.Time, version int) bool {
	return e.ApplyConsequenceWithDynamics(feedback, id, tr, at, version, k.LegacyDynamics, nil)
}

func (e *Engine) ApplyConsequenceWithDynamics(feedback, id string, tr *k.ObservationTrace, at time.Time, version int, dynamics k.DynamicsEncoding, measurements []k.ObservedMeasurement) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	v, ok := e.pending[feedback]
	if !ok || !at.After(v.At) || at.Sub(v.At) > creditWindow || v.validateDC(feedback) != nil {
		return false
	}
	bindingVersion := version
	if version == VerifiedConsequenceVersion {
		if v.VerifiedEpisode == "" || len(v.Group.Patterns) == 0 {
			return false
		}
		bindingVersion = 1
		if dynamics.HasScopedConsequence() {
			var measured int
			for _, node := range v.Output {
				for _, field := range measurements {
					if _, verifiable := field.Actual[node]; verifiable && !field.CapturedAt.Before(v.At) {
						measured++
						break
					}
				}
			}
			if measured != len(v.Output) {
				bindingVersion = k.DownstreamObservationBinding
			}
		}
	}
	ok = e.Memory.BindConsequenceWithDynamics(v.Group, v.Cue, tr, v.Output, at, id, bindingVersion, dynamics)
	if ok {
		if version == VerifiedConsequenceVersion && connectVerifiedConsequence {
			// Receipt and factual input are already validated. Forecast members
			// are eligible antecedents; only measured members are outcomes.
			sources := make(map[k.NodeID]float64, len(v.Output))
			for _, node := range v.Output {
				sources[node] = 1
			}
			e.Memory.ConnectPopulationAt(sources, tr.Stimulus[len(tr.Stimulus)-1], .25, .5, at)
		}
		if v.Witness != nil {
			if e.dcStatus.Episode == feedback {
				e.dcStatus.State = "bound"
			}
			e.dcReceipts = append(e.dcReceipts, DCReceipt{Producer: feedback, Feedback: id, At: at, Pending: cloneCredit(v), Consequence: tr.Clone()})
		}
		delete(e.pending, feedback)
	}
	return ok
}

func (e *Engine) ConfirmedEpisode(id, episode string) bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	return episode != "" && e.pending[id].VerifiedEpisode == episode
}

// Synaptic use is witnessed in native propagation. External delivery of a
// forecast additionally requires an exact receiver acknowledgement.
func (e *Engine) ConfirmedConsumption(id string, received []k.NodeID) bool {
	e.mu.RLock()
	defer e.mu.RUnlock()
	v, ok := e.pending[id]
	if ok && v.Witness != nil {
		return slices.Equal(v.Output, received)
	}
	return ok && (len(v.Group.Patterns) == 0 || slices.Equal(v.Output, received))
}

// Sum local marginal excitatory effects on captured paths, not all activity.
func (f *activityFlow) positiveSupport(targets []k.NodeID) map[k.NodeID]float64 {
	out := map[k.NodeID]float64{}
	eligible := map[k.ConductedEdge]bool{}
	for _, edge := range f.capture(targets) {
		if !edge.Inhibitory {
			eligible[edge] = true
		}
	}
	for j := len(f.steps) - 1; j >= 0; j-- {
		step := f.steps[j]
		for _, p := range step.pulses {
			edge := p.edge
			edge.Lag = len(f.steps) - 1 - j
			if eligible[edge] && p.delta > 0 {
				sum := step.sum[edge.Target]
				out[edge.Source] += max(0, squash(sum)-squash(sum-p.delta))
			}
		}
	}
	for id, m := range out {
		if m <= 0 {
			delete(out, id)
		} else {
			out[id] = min(1, m)
		}
	}
	return out
}

// Consume once, only for an exact empirical prefix in its original episode.
func (e *Engine) ExperienceSupport(seq, ctx, data [][]k.NodeID, episode string, now time.Time) map[k.NodeID]float64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	if obs := e.observationPrediction; obs != nil && obs.Prior != nil && episode != "" && episode == obs.EpisodeID && e.contextState != nil && episode == e.contextState.EpisodeID && !now.Before(obs.At) && now.Sub(obs.Prior.At) < k.ContextMaxAge && len(seq) > 1 && e.lastTrace != nil && len(e.lastTrace.Stimulus) == 1 {
		prior := obs.Prior
		input := (&k.ObservationTrace{Stimulus: seq, Context: ctx, Data: data}).Canonical()
		eq := func(a, b [][]k.NodeID) bool { return slices.EqualFunc(a, b, slices.Equal[[]k.NodeID]) }
		if len(input.Stimulus) > 1 && eq(input.Stimulus[:len(input.Stimulus)-1], prior.Cue.Stimulus) && eq(input.Context, prior.Cue.Context) && eq(input.Data, prior.Cue.Data) && eq(input.Stimulus[len(input.Stimulus)-1:], e.lastTrace.Stimulus) && slices.Equal(sortedNodeIDs(obs.Source), input.Stimulus[len(input.Stimulus)-1]) {
			obs.Prior = nil
			for id := range obs.Source {
				delete(prior.Support, id)
			}
			return prior.Support
		}
	}
	c := e.thoughtContinuation
	if c == nil || len(c.Support) == 0 || len(seq) < 2 || e.lastTrace == nil || e.observationPrediction == nil || e.contextState == nil || episode != e.contextState.EpisodeID {
		return nil
	}
	age := now.Sub(e.observationPrediction.At)
	if age < 0 || age > k.ContextMaxAge {
		return nil
	}
	obs := (&k.ObservationTrace{Stimulus: seq[:len(seq)-1], Context: ctx, Data: data}).Canonical()
	cue := e.lastTrace.Canonical()
	eq := func(a, b [][]k.NodeID) bool { return slices.EqualFunc(a, b, slices.Equal[[]k.NodeID]) }
	if !eq(obs.Stimulus, cue.Stimulus) || !eq(obs.Context, cue.Context) || !eq(obs.Data, cue.Data) {
		return nil
	}
	out := c.Support
	c.Support = nil
	for id := range out {
		if slices.Contains(seq[len(seq)-1], id) {
			delete(out, id)
		}
	}
	return out
}

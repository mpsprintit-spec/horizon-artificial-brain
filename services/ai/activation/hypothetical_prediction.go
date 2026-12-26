package activation

import (
	"sort"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// CurrentState returns a copy of the recurrent neural state. It is a
// read-only observation boundary; callers cannot mutate the engine state.
func (e *Engine) CurrentState() map[knowledge.NodeID]float64 {
	if e == nil {
		return map[knowledge.NodeID]float64{}
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	return cloneState(e.internalState)
}

// PredictOutcomeFromNodes performs a hypothetical neural transition from the
// current recurrent state with the supplied action-target nodes injected.
// It never writes activation state, plasticity, memory, or event-log state.
// Learned pattern completion is included because it is part of Horizon's
// existing predictive substrate.
func (e *Engine) PredictOutcomeFromNodes(targets []knowledge.NodeID, now time.Time, cycles int) Prediction {
	if e == nil || e.Memory == nil {
		return Prediction{}
	}
	if now.IsZero() {
		now = time.Now().UTC()
	}
	if cycles < 1 {
		cycles = 1
	}

	e.mu.RLock()
	state := cloneState(e.internalState)
	confidence := cloneState(e.internalConfidence)
	e.mu.RUnlock()

	for _, id := range targets {
		if e.Memory.Registry.GetByID(id) == nil {
			continue
		}
		state[id] = max(state[id], 1)
		confidence[id] = max(confidence[id], 0.5)
	}
	state = normalize(state)
	predicted, predictedConfidence := e.advanceHypothetical(state, confidence, now, cycles)
	predicted, predictedConfidence = e.applyPatternPrediction(predicted, predictedConfidence, state)

	// Keep the representation deterministic for callers that compare snapshots.
	_ = sortedNodeIDs(predicted)
	return Prediction{State: cloneState(predicted), Confidence: cloneState(predictedConfidence)}
}

func (e *Engine) advanceHypothetical(state, confidence map[knowledge.NodeID]float64, now time.Time, cycles int) (map[knowledge.NodeID]float64, map[knowledge.NodeID]float64) {
	return e.advanceHypotheticalWithSynapseOrder(state, confidence, now, cycles, false)
}

// Only the new, explicitly versioned continuation readout uses total ordering
// of opposing channels. Historical hypothetical/recurrent laws stay intact.
func (e *Engine) advanceHypotheticalWithSynapseOrder(state, confidence map[knowledge.NodeID]float64, now time.Time, cycles int, totalOrder bool) (map[knowledge.NodeID]float64, map[knowledge.NodeID]float64) {
	return e.previewAdvance(state, confidence, now, cycles, totalOrder, nil)
}
func (e *Engine) previewAdvance(state, confidence map[knowledge.NodeID]float64, now time.Time, cycles int, totalOrder bool, flow *activityFlow) (map[knowledge.NodeID]float64, map[knowledge.NodeID]float64) {
	if e == nil || e.Memory == nil {
		return cloneState(state), cloneState(confidence)
	}
	state = cloneState(state)
	confidence = cloneState(confidence)
	if cycles > 0 {
		e.microsteps.Add(uint64(cycles))
	}
	for i := 0; i < cycles; i++ {
		if flow != nil {
			flow.begin(state)
		}
		next := map[knowledge.NodeID]float64{}
		nextConfidence := map[knowledge.NodeID]float64{}
		for _, id := range sortedNodeIDs(state) {
			n := e.Memory.Registry.GetByID(id)
			if n == nil {
				continue
			}
			next[id] = n.RestingActivation
		}
		audit := e.DCCT.beginStep(now, next)
		for _, id := range sortedNodeIDs(state) {
			level := state[id]
			n := e.Memory.Registry.GetByID(id)
			if n == nil {
				continue
			}
			audit.carry(id, level, confidence[id], 1-e.Decay)
			next[id] += level * (1 - e.Decay)
			nextConfidence[id] = max(nextConfidence[id], confidence[id])
			synapses := n.OutboundAll()
			sort.Slice(synapses, func(i, j int) bool {
				if totalOrder && synapses[i].TargetID == synapses[j].TargetID {
					if synapses[i].Inhibitory != synapses[j].Inhibitory {
						return !synapses[i].Inhibitory
					}
					return synapses[i].Kind < synapses[j].Kind
				}
				return synapses[i].TargetID < synapses[j].TargetID
			})
			for _, s := range synapses {
				age := temporalPenalty(now, s.LastActivation)
				pulse := level * s.Weight * s.Confidence * e.SpreadRate * age
				gain := 1.0
				if flow != nil && s.Dynamic.Conductance != nil {
					gain = e.Memory.Patterns.SynapticGain(s.Dynamic.Conductance, flow.cue, flow.sensory, func(g knowledge.ContributionGroup) bool { return flow.ready(e.Memory, g) }, func(frame []knowledge.NodeID) float64 { return e.Memory.LocalAlignment(s.TargetID, frame) })
					pulse *= gain
				}
				ch := confidence[id] * s.Confidence * age
				pulse, ch = audit.pulse(knowledge.ConductedEdge{Source: id, Target: s.TargetID, Inhibitory: s.Inhibitory, Kind: s.Kind}, level, confidence[id], pulse, ch, s.Weight*s.Confidence*e.SpreadRate*age*gain, s.Confidence*age, e.Inhibition)
				if s.Inhibitory {
					next[s.TargetID] -= pulse * e.Inhibition
				} else {
					next[s.TargetID] += pulse
				}
				nextConfidence[s.TargetID] = max(nextConfidence[s.TargetID], ch)
			}
		}
		audit.end(next, nextConfidence)
		state = normalize(next)
		confidence = normalize(nextConfidence)
	}
	return state, confidence
}

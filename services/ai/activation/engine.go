package activation

import (
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

type Engine struct {
	microsteps                               atomic.Uint64
	DCCT                                     *DCTrace
	dcStatus                                 DCStatus
	dcExpired                                []DCExpiry
	dcReceipts                               []DCReceipt
	pending                                  map[string]PendingContribution
	Memory                                   *knowledge.Brain
	Decay, SpreadRate, Threshold, Inhibition float64
	mu                                       sync.RWMutex
	internalState, internalConfidence        map[knowledge.NodeID]float64
	lastPrediction, lastPredictionConf       map[knowledge.NodeID]float64
	lastTrace                                *knowledge.ObservationTrace
	thoughtContinuation                      *ThoughtContinuation
	contextState                             *ContextState
	observationPrediction                    *ObservationPrediction
}

type Request struct {
	Stream, Sample                   string
	MeasuredCorrection               bool
	Responses                        map[knowledge.NodeID]float64
	Fields                           []knowledge.SensoryFieldBinding
	ObservedMeasurements             []knowledge.ObservedMeasurement
	LearnVerifiedConsequence         bool
	ContributionID, ContributionKind string
	EpisodeID                        string
	ResetContext                     bool
	CarryPreviousContext             bool
	DynamicsEncoding                 *knowledge.DynamicsEncoding
	NeuralTrace                      *knowledge.ObservationTrace
	SurfaceEncoding                  *knowledge.SurfaceEncoding
	StimulusTokens                   []string
	StimulusNodeIDs                  []knowledge.NodeID
	ContextBoosts                    map[knowledge.NodeID]float64
	PredictionOverride               *Prediction
	Cycles                           int
	Now                              time.Time
}
type Result struct {
	EmittedPopulation []knowledge.NodeID `json:"emitted_population,omitempty"`
	ErrorStatus       string             `json:",omitempty"`
	ObservedInput     bool               `json:"-"`
	Converged         bool
	Resonance         float64
	Activations       map[knowledge.NodeID]float64
	Confidence        map[knowledge.NodeID]float64
	RankedNodes       []*knowledge.ConceptNode
	PredictionError   float64
}
type Prediction struct{ State, Confidence map[knowledge.NodeID]float64 }
type ThoughtResult struct {
	Result
	Prediction        Prediction
	PredictionError   float64
	ThoughtAssessment *knowledge.PredictionAssessment
	ThoughtSteps      int
}

func NewEngine(memory *knowledge.Brain) *Engine {
	return &Engine{Memory: memory, Decay: .12, SpreadRate: .65, Threshold: .25, Inhibition: .55, internalState: map[knowledge.NodeID]float64{}, internalConfidence: map[knowledge.NodeID]float64{}, lastPrediction: map[knowledge.NodeID]float64{}, lastPredictionConf: map[knowledge.NodeID]float64{}}
}
func (e *Engine) Activate(tokens []string, cycles int) Result {
	return e.ActivateWith(Request{StimulusTokens: tokens, Cycles: cycles, Now: time.Now().UTC()})
}
func (e *Engine) Think(cycles int) Result { return e.ThinkWithPrediction(cycles).Result }
func (e *Engine) ThinkWithPrediction(cycles int) ThoughtResult {
	return e.ThinkWithPredictionAt(cycles, time.Now().UTC())
}

func (e *Engine) ActivateWith(req Request) Result {
	if req.DynamicsEncoding == nil || !req.DynamicsEncoding.HasObservedFeedback() {
		e.mu.Lock()
		e.observationPrediction = nil
		e.thoughtContinuation = nil
		e.mu.Unlock()
	}
	if req.DynamicsEncoding == nil || *req.DynamicsEncoding == knowledge.LegacyDynamics {
		return e.activateLegacyWith(req)
	}
	return e.activateOrderedWith(req)
}

func (e *Engine) activateLegacyWith(req Request) Result {
	if req.Cycles < 1 {
		req.Cycles = 1
	}
	if req.Now.IsZero() {
		req.Now = time.Now().UTC()
	}
	e.mu.RLock()
	previousPrediction := cloneState(e.lastPrediction)
	e.mu.RUnlock()
	if req.PredictionOverride != nil {
		previousPrediction = cloneState(req.PredictionOverride.State)
	}
	state := map[knowledge.NodeID]float64{}
	conf := map[knowledge.NodeID]float64{}
	for _, id := range req.StimulusNodeIDs {
		if node := e.Memory.Registry.GetByID(id); node != nil {
			// A stimulus can be injected at full activation strength without
			// claiming that its interpretation is certain. Confidence must come
			// from substrate evidence, not from the fact that the node was selected
			// as an input. Importance provides only a bounded prior here; recurrent
			// evidence and learned structure can increase confidence later.
			state[id] = max(state[id], 1)
			conf[id] = max(conf[id], 0.5*clamp01(node.Importance))
		}
	}
	if len(req.StimulusNodeIDs) > 0 {
		req.StimulusTokens = nil
	}
	for _, token := range req.StimulusTokens {
		canonical := strings.TrimSpace(token)
		if canonical == "" {
			continue
		}
		if node := e.Memory.Registry.Get(canonical); node != nil {
			level := 1.0
			state[node.ID] = max(state[node.ID], level)
			conf[node.ID] = max(conf[node.ID], level)
			continue
		}
		// Unknown language observations must pass through the language grounding
		// boundary, not directly through population projection. Direct projection
		// creates valid neural units but does not register the surface annotation
		// needed to realize the neural state back into language.
		encoding := knowledge.WrittenTextEncoding
		if req.SurfaceEncoding != nil {
			encoding = *req.SurfaceEncoding
		}
		grounded, err := e.Memory.GroundObservationWithEncodingAt(canonical, "activation", "language", e.Threshold, req.Now, encoding)
		if err != nil {
			continue
		}
		vector := knowledge.EncodeObservation(canonical, "language")
		for _, nodeID := range grounded.Population {
			node := e.Memory.Registry.GetByID(nodeID)
			if node == nil {
				continue
			}
			level := clamp01(knowledge.NewNeuralVector(node.Representation).Similarity(vector))
			if level <= 0 {
				continue
			}
			state[nodeID] = max(state[nodeID], level)
			conf[nodeID] = max(conf[nodeID], level)
		}
	}
	for id, b := range req.ContextBoosts {
		state[id] += b
		conf[id] = max(conf[id], b)
	}
	state = normalize(state)
	pre := cloneState(state)
	state, conf = e.advance(state, conf, req.Now, req.Cycles)
	result := e.converge(state, conf, req.Now)
	dynamics := knowledge.LegacyDynamics
	if req.DynamicsEncoding != nil {
		dynamics = *req.DynamicsEncoding
	}
	e.ApplyActivityPlasticityWithDynamics(pre, result.Activations, req.Now, dynamics)
	predictionError := 0.0
	if len(previousPrediction) > 0 {
		predictionError = stateDifference(previousPrediction, result.Activations)
		e.ApplyPredictionErrorPlasticityWithDynamics(previousPrediction, result.Activations, predictionError, req.Now, dynamics)
		e.Memory.ApplyPredictionErrorRepresentationPlasticity(previousPrediction, result.Activations, predictionError, 0.20, req.Now)
	}
	e.Memory.UpdateInformationDynamics(previousPrediction, result.Activations, predictionError, req.Now)
	nextPrediction, nextPredictionConfidence := e.advance(result.Activations, result.Confidence, req.Now, req.Cycles)
	nextPrediction, nextPredictionConfidence = e.applyPatternPrediction(nextPrediction, nextPredictionConfidence, result.Activations)
	e.mu.Lock()
	e.internalState = cloneState(result.Activations)
	e.internalConfidence = cloneState(result.Confidence)
	e.lastPrediction = cloneState(nextPrediction)
	e.lastPredictionConf = cloneState(nextPredictionConfidence)
	e.mu.Unlock()
	result.PredictionError = predictionError
	return result
}

func (e *Engine) applyPatternPrediction(prediction, confidence map[knowledge.NodeID]float64, actual map[knowledge.NodeID]float64) (map[knowledge.NodeID]float64, map[knowledge.NodeID]float64) {
	if e == nil || e.Memory == nil || e.Memory.Patterns == nil || len(actual) == 0 {
		return prediction, confidence
	}
	out := cloneState(prediction)
	outConfidence := cloneState(confidence)
	for _, id := range sortedNodeIDs(actual) {
		gate := e.DCCT.legacyGate(id, actual[id], e.Threshold)
		if gate.V == 0 && len(gate.D) == 0 {
			continue
		}
		cue := []knowledge.PatternStep{{NodeID: id, Position: 0, Activation: actual[id]}}
		matches := e.Memory.Patterns.CompleteTrace(cue, nil)
		if len(matches) == 0 {
			continue
		}
		// A learned outcome can be a distributed population. Do not truncate
		// the causal matches to an arbitrary top-3 set, because doing so can
		// discard population members and make an otherwise learned outcome
		// disappear from future prediction.
		for _, pattern := range matches {
			if pattern == nil || pattern.Dynamics != knowledge.LegacyDynamics || len(pattern.Sequence) == 0 || pattern.Result == id {
				continue
			}
			strength := clamp01(pattern.Weight) * clamp01(pattern.Confidence)
			// Frequency ranks repeated evidence but must not suppress a newly
			// learned causal trace. A first observation is already valid
			// predictive evidence; repetition increases influence.
			frequency := float64(pattern.Frequency)
			if frequency > 10 {
				frequency = 10
			}
			strength *= 0.5 + 0.5*(frequency/10)
			if strength <= 0 {
				continue
			}
			// Reconsolidation weakens contradicted traces but does not erase
			// their historical possibility. Keep a small predictive floor so
			// a weakened alternative remains representable alongside the new
			// competing outcome.
			if strength < 0.01 {
				strength = 0.01
			}
			if strength > 0.35 {
				strength = 0.35
			}
			if e.DCCT != nil {
				e.DCCT.floor(pattern.Result, dcScale(gate, strength))
			}
			if gate.V > 0 {
				out[pattern.Result] = max(out[pattern.Result], strength)
				outConfidence[pattern.Result] = max(outConfidence[pattern.Result], strength)
			}
		}
	}
	e.DCCT.normalize(out, outConfidence)
	return normalize(out), normalize(outConfidence)
}

// Microsteps counts recurrent propagation iterations, including detached
// preview iterations. This diagnostic counter does not enter Brain state.
func (e *Engine) Microsteps() uint64 { return e.microsteps.Load() }

func (e *Engine) advance(state, confidence map[knowledge.NodeID]float64, now time.Time, cycles int) (map[knowledge.NodeID]float64, map[knowledge.NodeID]float64) {
	return e.advanceFlow(state, confidence, now, cycles, nil)
}
func (e *Engine) advanceFlow(state, confidence map[knowledge.NodeID]float64, now time.Time, cycles int, flow *activityFlow) (map[knowledge.NodeID]float64, map[knowledge.NodeID]float64) {
	if e == nil || e.Memory == nil {
		return cloneState(state), cloneState(confidence)
	}
	e.Memory.Lock()
	defer e.Memory.Unlock()
	native := e.Memory.NativeOwnershipLocked()
	// Positive cycles only read the borrowed input maps, then replace them
	// with fresh maps. Preserve detached return values for the zero-cycle API.
	if cycles <= 0 {
		return cloneState(state), cloneState(confidence)
	}
	e.microsteps.Add(uint64(cycles))
	for i := 0; i < cycles; i++ {
		var step flowStep
		if flow != nil {
			flow.begin(state)
			if flow.record && !flow.overflow {
				step.carry = map[knowledge.NodeID]float64{}
				step.overridden = map[knowledge.NodeID]bool{}
			}
		}
		next := make(map[knowledge.NodeID]float64, len(state))
		nextConfidence := make(map[knowledge.NodeID]float64, len(state))
		ids := sortedNodeIDs(state)
		nodes := make([]*knowledge.ConceptNode, len(ids))
		for index, id := range ids {
			n := e.Memory.Registry.GetByID(id)
			if n == nil || (native.Enabled() && native.Has(id)) {
				continue
			}
			nodes[index] = n
			adaptive := n.Threshold - (n.Importance * .05) - (float64(n.Frequency) * .001)
			n.Threshold = clamp(adaptive, .12, .8)
			next[id] = n.RestingActivation
		}
		audit := e.DCCT.beginStep(now, next)
		var outbound [8]*knowledge.Synapse
		for index, id := range ids {
			level := state[id]
			n := nodes[index]
			if n == nil {
				continue
			}
			audit.carry(id, level, confidence[id], 1-e.Decay)
			next[id] += level * (1 - e.Decay)
			if step.carry != nil && level*(1-e.Decay) != 0 {
				step.carry[id] = level * (1 - e.Decay)
			}
			nextConfidence[id] = max(nextConfidence[id], confidence[id])
			// Scratch addresses only: no neural values survive this iteration.
			// A total channel order keeps floating-point sums replayable after restore.
			synapses := outbound[:0]
			for _, list := range n.Synapses {
				for _, synapse := range list {
					if synapse != nil {
						synapses = append(synapses, synapse)
					}
				}
			}
			sortSynapsesByTarget(synapses)
			for _, s := range synapses {
				if native.Enabled() && native.Has(s.TargetID) {
					continue
				}
				age := temporalPenalty(now, s.LastActivation)
				pulse := level * s.Weight * s.Confidence * e.SpreadRate * age
				gain := 1.0
				if flow != nil && flow.cue != nil && s.Dynamic.Conductance != nil {
					gain = e.Memory.Patterns.SynapticGain(s.Dynamic.Conductance, flow.cue, flow.sensory, func(g knowledge.ContributionGroup) bool { return flow.ready(e.Memory, g) }, func(frame []knowledge.NodeID) float64 { return e.Memory.LocalAlignment(s.TargetID, frame) })
					pulse *= gain
				}
				channel := confidence[id] * s.Confidence * age
				if audit != nil {
					pulse, channel = audit.pulse(knowledge.ConductedEdge{Source: id, Target: s.TargetID, Kind: s.Kind, Inhibitory: s.Inhibitory}, level, confidence[id], pulse, channel, s.Weight*s.Confidence*e.SpreadRate*age*gain, s.Confidence*age, e.Inhibition)
				}
				if step.carry != nil && pulse != 0 && !flow.overflow {
					delta := pulse
					if s.Inhibitory {
						delta *= -e.Inhibition
					}
					step.pulses = append(step.pulses, pulseRecord{knowledge.ConductedEdge{Source: id, Target: s.TargetID, Kind: s.Kind, Inhibitory: s.Inhibitory}, delta})
					flow.size++
					if flow.size > maxRecordedPulses {
						flow.overflow = true
						flow.steps = nil
					}
				}
				if s.Inhibitory {
					next[s.TargetID] -= pulse * e.Inhibition
				} else {
					next[s.TargetID] += pulse
				}
				nextConfidence[s.TargetID] = max(nextConfidence[s.TargetID], channel)
				s.Activation = pulse
			}
		}
		if step.carry != nil && !flow.overflow {
			step.sum = cloneState(next)
			flow.steps = append(flow.steps, step)
		}
		audit.end(next, nextConfidence)
		state = normalize(next)
		confidence = normalize(nextConfidence)
	}
	return state, confidence
}

func (e *Engine) converge(state, confidence map[knowledge.NodeID]float64, now time.Time) Result {
	if e == nil || e.Memory == nil {
		return Result{}
	}
	e.Memory.Lock()
	defer e.Memory.Unlock()
	var ranked []*knowledge.ConceptNode
	var resonance float64
	for _, id := range sortedNodeIDs(state) {
		level := state[id]
		n := e.Memory.Registry.GetByID(id)
		if n == nil {
			continue
		}
		n.Activation = clamp01(level)
		n.LastActivation = now
		if level > e.Threshold {
			n.Frequency++
		}
		resonance += level * confidence[id]
		if level >= e.Threshold {
			ranked = append(ranked, n)
		}
	}
	sort.Slice(ranked, func(i, j int) bool {
		a, b := ranked[i], ranked[j]
		si := a.Activation*confidence[a.ID] + a.Importance*.1 + float64(a.Frequency)*.001
		sj := b.Activation*confidence[b.ID] + b.Importance*.1 + float64(b.Frequency)*.001
		if si == sj {
			return a.ID < b.ID
		}
		return si > sj
	})
	return Result{Converged: true, Resonance: resonance, Activations: cloneState(state), Confidence: cloneState(confidence), RankedNodes: ranked}
}

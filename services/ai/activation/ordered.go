package activation

import (
	"strings"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func (e *Engine) activateOrderedWith(req Request) Result {
	if req.Cycles < 1 {
		req.Cycles = 1
	}
	if req.Now.IsZero() {
		req.Now = time.Now().UTC()
	}
	if req.DynamicsEncoding != nil && req.DynamicsEncoding.HasPhysicalMemory() {
		e.Memory.ApplyMemoryDynamicsWithEncoding(req.Now, *req.DynamicsEncoding)
	}
	trace := req.NeuralTrace.Canonical()
	lexical := false
	if trace == nil {
		trace = &knowledge.ObservationTrace{}
		if len(req.StimulusNodeIDs) > 0 {
			// A raw population is one simultaneous frame, never a sequence
			// inferred from the incidental order of its member IDs.
			trace.Stimulus = [][]knowledge.NodeID{append([]knowledge.NodeID(nil), req.StimulusNodeIDs...)}
		} else {
			lexical = true
			encoding := knowledge.WrittenTextEncoding
			if req.SurfaceEncoding != nil {
				encoding = *req.SurfaceEncoding
			}
			for _, token := range req.StimulusTokens {
				canonical := strings.TrimSpace(token)
				if canonical == "" {
					continue
				}
				if node := e.Memory.Registry.Get(canonical); node != nil {
					trace.Stimulus = append(trace.Stimulus, []knowledge.NodeID{node.ID})
					continue
				}
				grounded, err := e.Memory.GroundObservationWithEncodingAt(canonical, "activation", "language", e.Threshold, req.Now, encoding)
				if err == nil {
					trace.Stimulus = append(trace.Stimulus, grounded.Population)
				}
			}
		}
		trace = trace.Canonical()
	}
	e.mu.RLock()
	previousPrediction := cloneState(e.lastPrediction)
	thought := e.thoughtContinuation.clone()
	previousTrace := e.lastTrace.Clone()
	context := e.contextState.Clone()
	previousObservation := e.observationPrediction.Clone()
	e.mu.RUnlock()
	observedFeedback := req.DynamicsEncoding != nil && req.DynamicsEncoding.HasObservedFeedback()
	recurrent := req.DynamicsEncoding != nil && req.DynamicsEncoding.HasRecurrentContext()
	resetContext := false
	if recurrent {
		context, resetContext = context.prepare(req.EpisodeID, req.ResetContext, req.Now)
		if resetContext {
			previousPrediction = nil
			previousObservation = nil
		}
	}
	if observedFeedback && previousObservation != nil && req.Now.Before(previousObservation.At) {
		previousObservation = nil
		previousPrediction = nil
		resetContext = true
		context = &ContextState{EpisodeID: req.EpisodeID}
	}
	if observedFeedback {
		previousPrediction = nil
		if previousObservation != nil {
			previousPrediction = cloneState(previousObservation.Prediction)
		}
	}
	if req.PredictionOverride != nil {
		previousPrediction = cloneState(req.PredictionOverride.State)
		// Explicit action forecasts are evaluated against direct outcome input.
		// Their bound consequence path owns causal credit, not an unrelated cue.
		if observedFeedback {
			previousObservation = nil
		}
	}
	if !recurrent && (req.CarryPreviousContext || lexical) && len(trace.Context) == 0 && len(trace.Stimulus) > 0 && previousTrace != nil {
		trace.Context = knowledge.ClonePopulationFrames(previousTrace.Stimulus)
	}
	if len(trace.Stimulus)+len(trace.Context)+len(trace.Data) == 0 {
		if recurrent {
			e.mu.Lock()
			e.contextState = context
			if !observedFeedback || resetContext {
				e.lastTrace = nil
				e.thoughtContinuation = nil
			}
			if resetContext {
				e.lastPrediction = nil
				e.lastPredictionConf = nil
				e.observationPrediction = nil
			}
			e.mu.Unlock()
		}
		if observedFeedback {
			return e.ThinkWithContextDynamicsAt(req.Cycles, req.ContextBoosts, req.Now, *req.DynamicsEncoding).Result
		}
		return e.activateLegacyWith(req)
	}
	if req.ContributionKind == DCUse {
		previous := e.DCCT
		e.DCCT = NewDCTrace(req.ContributionID, true, nil)
		if Collective {
			e.DCCT = NewConvergingTrace(req.ContributionID)
		}
		defer func() { e.DCCT = previous }()
	}
	e.DCCT.start()
	state, confidence := map[knowledge.NodeID]float64{}, map[knowledge.NodeID]float64{}
	for id, boost := range req.ContextBoosts {
		state[id] += boost
		confidence[id] = max(confidence[id], boost)
	}
	if req.Responses != nil && !resetContext && previousObservation != nil && thought != nil && !thought.Stopped && len(thought.Populations) > 0 {
		age := req.Now.Sub(previousObservation.At)
		if age >= 0 && age < knowledge.ContextMaxAge {
			carry := 1 - float64(age)/float64(knowledge.ContextMaxAge)
			e.Memory.RLock()
			for _, id := range thought.Populations[len(thought.Populations)-1] {
				n := e.Memory.Registry.GetByID(id)
				if n == nil {
					continue
				}
				for _, syn := range n.OutboundAll() {
					if syn != nil && syn.Weight*syn.Confidence > 0 && req.Responses[syn.TargetID] > 0 {
						state[id] = max(state[id], carry)
						break
					}
				}
			}
			e.Memory.RUnlock()
		}
	}
	flow := newFlow(e.Memory.Patterns, trace, req.ContributionKind == "activation")
	step := 0
	// Context/data are supplied evidence streams; the current stimulus follows
	// them. These are recurrent microsteps inside one event, not invented
	// physical timestamps or additional externally visible revisions.
	for channel, stream := range [][][]knowledge.NodeID{trace.Context, trace.Data, trace.Stimulus} {
		for _, frame := range stream {
			if step > 0 && !(channel == 1 && req.Responses != nil) {
				state, confidence = e.advanceFlow(state, confidence, req.Now, 1, flow)
			}
			for _, id := range frame {
				if node := e.Memory.Registry.GetByID(id); node != nil {
					drive := 1.
					if v, ok := req.Responses[id]; ok {
						drive = v
					}
					if flow != nil && len(flow.steps) > 0 && state[id] <= drive {
						flow.steps[len(flow.steps)-1].overridden[id] = true
					}
					priorState := state[id]
					state[id] = max(state[id], drive)
					prior := .5 * clamp01(node.Importance)
					if lexical {
						prior = 1
					}
					e.DCCT.inject(id, priorState, confidence[id], prior)
					confidence[id] = max(confidence[id], prior)
				}
			}
			step++
		}
	}
	e.DCCT.normalize(state, nil)
	state = normalize(state)
	pre := cloneState(state)
	state, confidence = e.advanceFlow(state, confidence, req.Now, req.Cycles, flow)
	result := e.converge(state, confidence, req.Now)
	if req.ContributionKind == "activation" && len(result.RankedNodes) > 0 {
		out := make([]knowledge.NodeID, 0, len(result.RankedNodes))
		for _, node := range result.RankedNodes {
			out = append(out, node.ID)
		}
		result.EmittedPopulation = out
		e.remember(req.ContributionID, PendingContribution{At: req.Now, Cue: trace.Clone(), Output: out, Group: knowledge.ContributionGroup{Edges: flow.capture(out)}})
	}
	e.DCCT.frame("activation", result.Activations, result.Confidence)
	e.DCCT.retain()
	actualEvidence := observedPopulation(trace)
	result.ObservedInput = observedFeedback && len(actualEvidence) > 0
	if observedFeedback {
		e.ApplyActivityPlasticityWithDynamics(actualEvidence, actualEvidence, req.Now, *req.DynamicsEncoding)
	} else {
		e.ApplyActivityPlasticityWithDynamics(pre, result.Activations, req.Now, *req.DynamicsEncoding)
	}
	predictionError := 0.0
	if observedFeedback {
		if req.ObservedMeasurements != nil {
			var verified bool
			lower := predictionMinWeight
			if req.MeasuredCorrection && !resetContext && sameStream(req, previousObservation) {
				lower = 0
			}
			predictionError, verified = e.applyMeasurementFeedback(previousObservation, req.ObservedMeasurements, req.Now, *req.DynamicsEncoding, lower)
			if req.Responses != nil {
				result.ErrorStatus = "unverified"
				if verified {
					result.ErrorStatus = "verified"
				}
			}
		} else {
			predictionError = e.applyObservedFeedback(previousObservation, previousPrediction, actualEvidence, req.Now, *req.DynamicsEncoding)
			if req.PredictionOverride != nil {
				predictionError = stateDifference(previousPrediction, actualEvidence)
			}
			if predictionError > 0 {
				e.Memory.ApplyPredictionErrorRepresentationPlasticityWithDynamics(previousPrediction, actualEvidence, predictionError, .20, req.Now, *req.DynamicsEncoding)
			}
		}
	} else if len(previousPrediction) > 0 {
		predictionError = stateDifference(previousPrediction, result.Activations)
		e.ApplyPredictionErrorPlasticityWithDynamics(previousPrediction, result.Activations, predictionError, req.Now, *req.DynamicsEncoding)
		e.Memory.ApplyPredictionErrorRepresentationPlasticity(previousPrediction, result.Activations, predictionError, .20, req.Now)
	}
	if observedFeedback {
		if result.ErrorStatus != "unverified" {
			e.Memory.UpdateInformationDynamics(previousPrediction, actualEvidence, predictionError, req.Now)
		}
	} else {
		e.Memory.UpdateInformationDynamics(previousPrediction, result.Activations, predictionError, req.Now)
	}
	e.DCCT.phase("prediction", observedFeedback)
	next, nextConfidence := e.advance(result.Activations, result.Confidence, req.Now, req.Cycles)
	next, nextConfidence = e.applyPatternPrediction(next, nextConfidence, result.Activations)
	var patternCredit map[knowledge.PatternID]float64
	if observedFeedback {
		channels := e.Memory.Patterns.PrepareFields(trace, context.before(req.Now, false), req.Now, req.Fields).Resolve(trace.Data, nil)
		e.Memory.Patterns.ModulatePatterns(&channels, trace)
		next, nextConfidence = e.applyPatternChannels(next, nextConfidence, channels)
		var forecast *knowledge.PredictionAssessment
		if req.ContributionKind == "forecast" {
			forecast = e.Memory.AssessObservedPrediction(trace.Stimulus[len(trace.Stimulus)-1], channels.Credit, next)
		}
		if e.DCCT != nil && len(actualEvidence) > 0 {
			read := e.Memory.AssessObservedPrediction(sortedNodeIDs(actualEvidence), channels.Credit, next)
			e.DCCT.assess(read, channels.Credit, next, true)
		}
		if req.ContributionKind == "forecast" && forecast.Confidence > knowledge.PopulationContinuationConfidence {
			result.EmittedPopulation = forecast.NodeIDs
			group := e.Memory.Patterns.CreditWitness(channels.Credit, forecast.NodeIDs)
			pending := PendingContribution{At: req.Now, Cue: trace.Clone(), Output: forecast.NodeIDs, Group: knowledge.ContributionGroup{Patterns: group}}
			if req.LearnVerifiedConsequence {
				pending.VerifiedEpisode = req.EpisodeID
			}
			e.remember(req.ContributionID, pending)
		}
		patternCredit = channels.Credit
		context.observe(trace, req.Now)
	} else if recurrent {
		next, nextConfidence = e.applyRecurrentPatternPrediction(next, nextConfidence, trace, context, req.Now, false)
		context.observe(trace, req.Now)
	} else {
		next, nextConfidence = e.applyOrderedPatternPrediction(next, nextConfidence, trace)
	}
	e.DCCT.frame("prediction", next, nextConfidence)
	if req.ContributionKind == DCUse {

		pending, status := e.DCCT.forwardCredit(req, trace)
		if status.State == "pending" {
			e.remember(req.ContributionID, pending)
			result.EmittedPopulation = append([]knowledge.NodeID(nil), pending.Output...)
		}
		e.mu.Lock()
		e.dcStatus = status
		e.mu.Unlock()
	}
	e.mu.Lock()
	e.internalState, e.internalConfidence = cloneState(result.Activations), cloneState(result.Confidence)
	e.lastPrediction, e.lastPredictionConf = cloneState(next), cloneState(nextConfidence)
	e.lastTrace = trace.Clone()
	e.thoughtContinuation = nil
	if recurrent {
		e.contextState = context
	}
	if observedFeedback {
		e.observationPrediction = nil
		if len(actualEvidence) > 0 {
			e.observationPrediction = &ObservationPrediction{Stream: req.Stream, Sample: req.Sample, Prior: observedSupport(req, previousObservation, previousTrace, thought, resetContext), EpisodeID: req.EpisodeID, At: req.Now, Source: cloneState(actualEvidence), Prediction: cloneState(next), Patterns: patternCredit}
		}
	}
	e.mu.Unlock()
	result.PredictionError = predictionError
	return result
}

func (e *Engine) applyOrderedPatternPrediction(prediction, confidence map[knowledge.NodeID]float64, trace *knowledge.ObservationTrace) (map[knowledge.NodeID]float64, map[knowledge.NodeID]float64) {
	if e == nil || e.Memory == nil || e.Memory.Patterns == nil || trace == nil {
		return prediction, confidence
	}
	channels := e.Memory.Patterns.PredictOrdered(trace)
	return e.applyPatternChannels(prediction, confidence, channels)
}

func (e *Engine) applyPatternChannels(prediction, confidence map[knowledge.NodeID]float64, channels knowledge.OrderedPatternPrediction) (map[knowledge.NodeID]float64, map[knowledge.NodeID]float64) {
	if len(channels.Competitors) == 0 {
		return prediction, confidence
	}
	out, outConfidence := cloneState(prediction), cloneState(confidence)
	for _, id := range channels.Competitors {
		if e.Memory.Registry.GetByID(id) == nil {
			continue
		}
		support := channels.Support[id]
		e.DCCT.channel(id, support, channels.Strength[id])
		out[id] = out[id]*support + channels.Strength[id]
		outConfidence[id] = max(outConfidence[id]*support, channels.Strength[id])
	}
	e.DCCT.normalize(out, outConfidence)
	out, outConfidence = normalize(out), normalize(outConfidence)
	for id, g := range channels.Transmission {
		e.DCCT.modulate(id, g)
		out[id] = clamp01(out[id]) * g
		outConfidence[id] = clamp01(outConfidence[id]) * g
	}
	return out, outConfidence
}

func sameStream(req Request, p *ObservationPrediction) bool {
	return p != nil && req.Stream != "" && req.Stream == p.Stream && req.EpisodeID != "" && req.EpisodeID == p.EpisodeID && req.Sample != "" && p.Sample != "" && req.Sample != p.Sample && req.Now.After(p.At) && req.Now.Sub(p.At) < knowledge.ContextMaxAge
}
func observedSupport(req Request, p *ObservationPrediction, cue *knowledge.ObservationTrace, c *ThoughtContinuation, reset bool) *ObservedSupport {
	if reset || !sameStream(req, p) || cue == nil || c == nil || len(c.Support) == 0 || len(c.Populations) == 0 {
		return nil
	}
	return &ObservedSupport{p.At, cue.Clone(), cloneState(c.Support)}
}

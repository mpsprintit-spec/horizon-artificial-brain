package activation

import (
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// ThinkWithPredictionAt is the deterministic form of the internal recurrent
// transition. The supplied timestamp is used for temporal decay/plasticity so
// event-log replay can reproduce the same transition.
func (e *Engine) ThinkWithPredictionAt(cycles int, now time.Time) ThoughtResult {
	return e.ThinkWithContextAt(cycles, nil, now)
}

// ThinkWithContextAt performs one recurrent transition while adding an
// endogenous context signal to the existing neural state. The context is
// additive and therefore cannot replace the current recurrent trajectory.
func (e *Engine) ThinkWithContextAt(cycles int, context map[knowledge.NodeID]float64, now time.Time) ThoughtResult {
	return e.ThinkWithContextDynamicsAt(cycles, context, now, knowledge.LegacyDynamics)
}

func (e *Engine) ThinkWithContextDynamicsAt(cycles int, context map[knowledge.NodeID]float64, now time.Time, dynamics knowledge.DynamicsEncoding) ThoughtResult {
	return e.thinkWithContextDynamicsAt(cycles, context, now, dynamics, 0)
}

// ThinkContinuingAt consumes internally selected predictions with the current
// recurrent dynamics. Replay of earlier journal records uses the older transition.
func (e *Engine) ThinkContinuingAt(cycles int, context map[knowledge.NodeID]float64, now time.Time, dynamics knowledge.DynamicsEncoding) ThoughtResult {
	return e.thinkWithContextDynamicsAt(cycles, context, now, dynamics, 2)
}

func (e *Engine) ThinkWithEligibilityAt(cycles int, context map[knowledge.NodeID]float64, now time.Time, dynamics knowledge.DynamicsEncoding) ThoughtResult {
	return e.thinkWithContextDynamicsAt(cycles, context, now, dynamics, 3)
}

// ThinkContinuingV1At preserves the selection made by version-one WAL records.
func (e *Engine) ThinkContinuingV1At(cycles int, context map[knowledge.NodeID]float64, now time.Time, dynamics knowledge.DynamicsEncoding) ThoughtResult {
	return e.thinkWithContextDynamicsAt(cycles, context, now, dynamics, 1)
}

func (e *Engine) thinkWithContextDynamicsAt(cycles int, context map[knowledge.NodeID]float64, now time.Time, dynamics knowledge.DynamicsEncoding, continuationVersion int) ThoughtResult {
	if cycles < 1 {
		cycles = 1
	}
	if now.IsZero() {
		now = time.Now().UTC()
	} else {
		now = now.UTC()
	}
	if dynamics.HasPhysicalMemory() {
		e.Memory.ApplyMemoryDynamicsWithEncoding(now, dynamics)
	}

	e.mu.RLock()
	state := cloneState(e.internalState)
	confidence := cloneState(e.internalConfidence)
	previousPrediction := cloneState(e.lastPrediction)
	trace := e.lastTrace.Clone()
	recurrentContext := e.contextState.Clone()
	var cursor *ThoughtContinuation
	var anchor time.Time
	if continuationVersion > 0 && dynamics.HasEvidenceProvenance() && trace != nil && len(trace.Stimulus) > 0 && e.observationPrediction != nil {
		anchor = e.observationPrediction.At
		if !now.Before(anchor) && now.Sub(anchor) <= knowledge.ContextMaxAge {
			cursor = e.thoughtContinuation.clone()
			if cursor == nil {
				cursor = &ThoughtContinuation{}
			}
			if !cursor.Stopped && len(cursor.Populations) > 0 {
				state = cloneState(previousPrediction)
				confidence = cloneState(e.lastPredictionConf)
			}
		}
	}
	e.mu.RUnlock()

	e.DCCT.resume()
	for id, boost := range context {
		if boost <= 0 {
			continue
		}
		if d := e.DCCT; d != nil {
			d.work.A[id] = dcAdd(dcRead(d.work.A, id, state[id]), dcConstant(boost))
			d.work.C[id] = dcMax(dcRead(d.work.C, id, confidence[id]), dcConstant(boost))
		}
		state[id] += boost
		confidence[id] = max(confidence[id], boost)
	}
	e.DCCT.normalize(state, confidence)
	state = normalize(state)
	confidence = normalize(confidence)

	if len(state) == 0 {
		return ThoughtResult{Result: Result{
			Activations: map[knowledge.NodeID]float64{},
			Confidence:  map[knowledge.NodeID]float64{},
		}}
	}

	actualState, actualConfidence := e.advance(state, confidence, now, cycles)
	actual := e.converge(actualState, actualConfidence, now)
	e.DCCT.frame("thought", actualState, actualConfidence)
	e.DCCT.retain()
	if dynamics.HasObservedFeedback() {
		e.ApplyActivityPlasticityWithDynamics(nil, nil, now, dynamics)
	} else {
		e.ApplyActivityPlasticityWithDynamics(state, actual.Activations, now, dynamics)
	}

	error := 0.0
	if len(previousPrediction) > 0 {
		error = stateDifference(previousPrediction, actual.Activations)
		if !dynamics.HasObservedFeedback() {
			e.ApplyPredictionErrorPlasticityWithDynamics(previousPrediction, actual.Activations, error, now, dynamics)
		}
	}

	e.DCCT.phase("thought-prediction", false)
	var pulses *activityFlow
	if continuationVersion >= 3 && cursor != nil && !cursor.Stopped {
		pulses = &activityFlow{record: true}
	}
	nextPrediction, nextPredictionConfidence := e.advanceFlow(actual.Activations, actual.Confidence, now, cycles, pulses)
	var thoughtAssessment *knowledge.PredictionAssessment
	var thoughtSteps int
	if cursor != nil {
		before := len(cursor.Populations)
		out, assessment, steps := e.continueThought(nextPrediction, nextPredictionConfidence, trace, recurrentContext.before(now, true), anchor, now, cursor, cycles, continuationVersion >= 2)
		nextPrediction, nextPredictionConfidence = out.State, out.Confidence
		thoughtAssessment, thoughtSteps = assessment, steps
		if pulses != nil && len(cursor.Populations) > before {
			cursor.Support = pulses.positiveSupport(cursor.Populations[before])
		}
	} else if dynamics.HasRecurrentContext() {
		nextPrediction, nextPredictionConfidence = e.applyRecurrentPatternPrediction(nextPrediction, nextPredictionConfidence, trace, recurrentContext, now, true)
	} else if dynamics == knowledge.OrderedDynamics {
		nextPrediction, nextPredictionConfidence = e.applyOrderedPatternPrediction(nextPrediction, nextPredictionConfidence, trace)
	}

	e.mu.Lock()
	e.internalState = cloneState(actual.Activations)
	e.internalConfidence = cloneState(actual.Confidence)
	e.DCCT.frame("thought-prediction", nextPrediction, nextPredictionConfidence)
	e.thoughtContinuation = cursor
	e.lastPrediction = cloneState(nextPrediction)
	e.lastPredictionConf = cloneState(nextPredictionConfidence)
	e.mu.Unlock()

	return ThoughtResult{
		Result:            actual,
		Prediction:        Prediction{State: nextPrediction, Confidence: nextPredictionConfidence},
		PredictionError:   error,
		ThoughtAssessment: thoughtAssessment,
		ThoughtSteps:      thoughtSteps,
	}
}

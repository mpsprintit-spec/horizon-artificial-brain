package activation

import (
	"errors"
	"math"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// ObservedSupport is eligible for one observed transition only.
type ObservedSupport struct {
	At      time.Time                    `json:"at"`
	Cue     *knowledge.ObservationTrace  `json:"cue"`
	Support map[knowledge.NodeID]float64 `json:"support"`
}

// ObservationPrediction preserves one forecast made at a real observation.
// Thought may evolve lastPrediction, but cannot rewrite this evidence boundary.
// These are detached numeric continuation references to the existing substrate.
type ObservationPrediction struct {
	Stream     string                          `json:"sensor_stream,omitempty"`
	Sample     string                          `json:"sensor_sample,omitempty"`
	Prior      *ObservedSupport                `json:"prior_support,omitempty"`
	EpisodeID  string                          `json:"episode_id,omitempty"`
	At         time.Time                       `json:"observed_at"`
	Source     map[knowledge.NodeID]float64    `json:"source"`
	Prediction map[knowledge.NodeID]float64    `json:"prediction"`
	Patterns   map[knowledge.PatternID]float64 `json:"pattern_credit,omitempty"`
}

func (s *ObservationPrediction) Clone() *ObservationPrediction {
	if s == nil {
		return nil
	}
	out := &ObservationPrediction{Stream: s.Stream, Sample: s.Sample, EpisodeID: s.EpisodeID, At: s.At, Source: cloneState(s.Source), Prediction: cloneState(s.Prediction)}
	if p := s.Prior; p != nil {
		out.Prior = &ObservedSupport{p.At, p.Cue.Clone(), cloneState(p.Support)}
	}
	if s.Patterns != nil {
		out.Patterns = make(map[knowledge.PatternID]float64, len(s.Patterns))
		for id, q := range s.Patterns {
			out.Patterns[id] = q
		}
	}
	return out
}

func (s *ObservationPrediction) Validate(known func(knowledge.NodeID) bool, patterns map[knowledge.PatternID]bool) error {
	if s == nil {
		return nil
	}
	if (s.Stream == "") != (s.Sample == "") || s.Stream != "" && s.EpisodeID == "" {
		return errors.New("invalid sensor identity")
	}
	if p := s.Prior; p != nil {
		if s.Stream == "" || p.At.IsZero() || !s.At.After(p.At) || s.At.Sub(p.At) >= knowledge.ContextMaxAge || p.Cue == nil || p.Cue.Validate(known) != nil || len(p.Support) == 0 || len(p.Support) > knowledge.ContextMaxMembers {
			return errors.New("invalid prior observation")
		}
		for id, m := range p.Support {
			if id <= 0 || !known(id) || !(m > 0 && m <= 1) {
				return errors.New("invalid prior support")
			}
		}
	}
	if s.At.IsZero() || len(s.Source) == 0 {
		return errors.New("invalid observation prediction time/source")
	}
	for _, state := range []map[knowledge.NodeID]float64{s.Source, s.Prediction} {
		for id, value := range state {
			if id <= 0 || !known(id) || value < 0 || math.IsNaN(value) || math.IsInf(value, 0) {
				return errors.New("invalid observation prediction neuron/value")
			}
		}
	}
	for id, q := range s.Patterns {
		if !patterns[id] || q <= 0 || q > 1 || math.IsNaN(q) {
			return errors.New("invalid observation pattern credit")
		}
	}
	return nil
}

func observedPopulation(trace *knowledge.ObservationTrace) map[knowledge.NodeID]float64 {
	out := map[knowledge.NodeID]float64{}
	if trace != nil {
		for _, frame := range trace.Stimulus {
			for _, id := range frame {
				out[id] = 1
			}
		}
	}
	return out
}

// LastObservedPopulation is detached direct input, excluding propagation and
// internal thought. It supports causal outcome validation at the runtime edge.
func (e *Engine) LastObservedPopulation() map[knowledge.NodeID]float64 {
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.observationPrediction == nil {
		return map[knowledge.NodeID]float64{}
	}
	return cloneState(e.observationPrediction.Source)
}

// ApplyObservedActionFeedback is called only after the runtime has validated
// an executed inquiry's binding. Its sources come from that binding, rather
// than from inferred prediction members or the last unrelated observation.
func (e *Engine) ApplyObservedActionFeedback(sources []knowledge.NodeID, prediction Prediction, actual map[knowledge.NodeID]float64, now time.Time) {
	e.ApplyObservedActionFeedbackWithDynamics(sources, prediction, actual, now, knowledge.LegacyDynamics)
}

func (e *Engine) ApplyObservedActionFeedbackWithDynamics(sources []knowledge.NodeID, prediction Prediction, actual map[knowledge.NodeID]float64, now time.Time, dynamics knowledge.DynamicsEncoding) {
	source := map[knowledge.NodeID]float64{}
	for _, id := range sources {
		source[id] = 1
	}
	credit := e.Memory.Patterns.ObservedActionCredit(source, prediction.State)
	e.applyObservedFeedback(&ObservationPrediction{At: now, Source: source, Patterns: credit}, prediction.State, actual, now, dynamics)
}

// applyObservedFeedback credits the previous actual source, not propagated
// target activity. Missing source or episode/clock discontinuity supplies no
// causal evidence. Each real observation replaces this single-use boundary.
func (e *Engine) applyObservedFeedback(previous *ObservationPrediction, predicted, actual map[knowledge.NodeID]float64, now time.Time, dynamics knowledge.DynamicsEncoding) float64 {
	if previous == nil || len(actual) == 0 || now.Before(previous.At) || now.Sub(previous.At) > knowledge.ContextMaxAge {
		return 0
	}
	return e.reviseObservedPrediction(previous, predicted, actual, now, false, dynamics.HasMonotoneWeightUpdates())
}

func (e *Engine) reviseObservedPrediction(previous *ObservationPrediction, predicted, actual map[knowledge.NodeID]float64, now time.Time, scoped, monotone bool, floor ...float64) float64 {
	lower := predictionMinWeight
	if len(floor) > 0 {
		lower = floor[0]
	}
	errorSignal := stateDifference(predicted, actual)
	eligibility := math.Exp2(-now.Sub(previous.At).Seconds())
	e.Memory.Lock()
	defer e.Memory.Unlock()
	native := e.Memory.NativeOwnershipLocked()
	for _, sourceID := range sortedNodeIDs(previous.Source) {
		source := e.Memory.Registry.GetByID(sourceID)
		if source == nil {
			continue
		}
		for _, s := range source.OutboundAll() {
			if s == nil || s.Inhibitory || (native.Enabled() && (native.Has(sourceID) || native.Has(s.TargetID))) {
				continue
			}
			observation, measured := actual[s.TargetID]
			if scoped && !measured {
				continue
			}
			direction := clamp01(observation) - clamp01(predicted[s.TargetID])
			if abs(direction) < .001 {
				continue
			}
			delta := predictionLearningRate * errorSignal * abs(direction) * eligibility * clamp01(previous.Source[sourceID])
			if delta == 0 {
				continue
			}
			if direction < 0 {
				delta = -delta
			}
			s.Dynamic.Weight = weightAfterPlasticity(s.Dynamic.Weight, delta, lower, predictionMaxWeight, monotone)
			s.Dynamic.Confidence = clamp01(s.Dynamic.Confidence + delta*.5)
			s.Dynamic.LastModification = now
			s.Dynamic.Eligibility = max(decayEligibility(s.Dynamic.Eligibility, s.Dynamic.LastEligibilityUpdate, now), eligibility*clamp01(previous.Source[sourceID]))
			if s.Dynamic.LastEligibilityUpdate.IsZero() || now.After(s.Dynamic.LastEligibilityUpdate) {
				s.Dynamic.LastEligibilityUpdate = now
			}
			s.Weight, s.Confidence = s.Dynamic.Weight, s.Dynamic.Confidence
		}
	}
	if scoped {
		discrepancy := make(map[knowledge.NodeID]float64)
		for id, observed := range actual {
			direction := clamp01(observed) - clamp01(predicted[id])
			if abs(direction) >= .001 {
				discrepancy[id] = direction
			}
		}
		e.Memory.Patterns.ApplyMeasuredPatternFeedback(previous.Patterns, discrepancy, errorSignal)
	} else {
		e.Memory.Patterns.ApplyObservedPatternFeedback(previous.Patterns, actual, errorSignal)
	}
	return errorSignal
}

// applyMeasurementFeedback compares only complete fields with at least one
// forecast member. Unrelated inputs can still be learned as observations.
func (e *Engine) applyMeasurementFeedback(previous *ObservationPrediction, measurements []knowledge.ObservedMeasurement, now time.Time, dynamics knowledge.DynamicsEncoding, floor ...float64) (float64, bool) {
	if previous == nil || now.Before(previous.At) || now.Sub(previous.At) > knowledge.ContextMaxAge {
		return 0, false
	}
	predicted, actual := map[knowledge.NodeID]float64{}, map[knowledge.NodeID]float64{}
	type comparison struct {
		predicted, actual map[knowledge.NodeID]float64
	}
	var compared []comparison
	for _, measurement := range measurements {
		if measurement.CapturedAt.Before(previous.At) {
			continue
		}
		fieldPrediction := make(map[knowledge.NodeID]float64)
		for id := range measurement.Actual {
			if value := previous.Prediction[id]; value > 0 {
				fieldPrediction[id] = value
			}
		}
		if len(fieldPrediction) == 0 {
			continue
		}
		fieldActual := make(map[knowledge.NodeID]float64)
		for id, value := range measurement.Actual {
			if _, forecast := fieldPrediction[id]; forecast || value > 0 {
				actual[id] = value
			}
			if value > 0 {
				fieldActual[id] = value
			}
		}
		for id, value := range fieldPrediction {
			predicted[id] = value
		}
		compared = append(compared, comparison{fieldPrediction, fieldActual})
	}
	if len(actual) == 0 {
		return 0, false
	}
	errorSignal := e.reviseObservedPrediction(previous, predicted, actual, now, true, dynamics.HasMonotoneWeightUpdates(), floor...)
	for _, field := range compared {
		localError := stateDifference(field.predicted, field.actual)
		e.Memory.ApplyPredictionErrorRepresentationPlasticityWithDynamics(field.predicted, field.actual, localError, .20, now, dynamics)
	}
	return errorSignal, true
}

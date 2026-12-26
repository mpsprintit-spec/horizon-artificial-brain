package activation

import (
	"errors"
	"maps"
	"slices"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// ThoughtContinuation retains the accepted populations of the current thought
// on the same substrate. It is reset by input and is never observed evidence.
type ThoughtContinuation struct {
	Support     map[knowledge.NodeID]float64 `json:"pulse_support,omitempty"`
	Populations [][]knowledge.NodeID         `json:"populations,omitempty"`
	Stopped     bool                         `json:"stopped,omitempty"`
}

func (c *ThoughtContinuation) clone() *ThoughtContinuation {
	if c == nil {
		return nil
	}
	return &ThoughtContinuation{Support: maps.Clone(c.Support), Populations: knowledge.ClonePopulationFrames(c.Populations), Stopped: c.Stopped}
}

func (c *ThoughtContinuation) Validate(known func(knowledge.NodeID) bool) error {
	if c == nil {
		return nil
	}
	if len(c.Support) > knowledge.ContextMaxMembers || len(c.Support) > 0 && len(c.Populations) == 0 {
		return errors.New("invalid support length")
	}
	for id, m := range c.Support {
		if !(m > 0 && m <= 1) || known != nil && !known(id) {
			return errors.New("invalid pulse")
		}
	}
	if len(c.Populations) > knowledge.ContextMaxFrames || len(c.Populations) == 0 && !c.Stopped {
		return errors.New("invalid thought continuation length")
	}
	count := 0
	for i, frame := range c.Populations {
		count += len(frame)
		if count > knowledge.ContextMaxMembers || !slices.IsSorted(frame) ||
			slices.ContainsFunc(c.Populations[:i], func(prior []knowledge.NodeID) bool { return slices.Equal(frame, prior) }) {
			return errors.New("invalid thought continuation population")
		}
		for j := 1; j < len(frame); j++ {
			if frame[j] == frame[j-1] {
				return errors.New("duplicate thought population member")
			}
		}
	}
	return (&knowledge.ObservationTrace{Stimulus: c.Populations}).Validate(known)
}

// A hypothetical trace borrows the real cue's lifetime. Internal generations
// never refresh that eligibility or add frames to the observation history.
func (c *ThoughtContinuation) patternInput(trace *knowledge.ObservationTrace, history []knowledge.ContextSample, anchor time.Time) (*knowledge.ObservationTrace, []knowledge.ContextSample) {
	if len(c.Populations) == 0 {
		return trace, history
	}
	input := &knowledge.ObservationTrace{Data: trace.Data, Stimulus: c.Populations[len(c.Populations)-1:]}
	history = slices.Clone(history)
	for _, frames := range [][][]knowledge.NodeID{trace.Context, trace.Stimulus, c.Populations[:len(c.Populations)-1]} {
		for _, frame := range frames {
			history = append(history, knowledge.ContextSample{Population: frame, At: anchor})
		}
	}
	members := 0
	for i := len(history) - 1; i >= 0; i-- {
		members += len(history[i].Population)
		if len(history)-i > knowledge.ContextMaxFrames || members > knowledge.ContextMaxMembers {
			return input, history[i+1:]
		}
	}
	return input, history
}

// continueThought reuses the ordered matcher, channel application and
// population assessment. Only a supported, distinct native selection may
// become the next cue. The first propagation block is supplied by the caller.
func (e *Engine) continueThought(predicted, confidence map[knowledge.NodeID]float64, trace *knowledge.ObservationTrace, history []knowledge.ContextSample, anchor, now time.Time, cursor *ThoughtContinuation, cycles int, requireConfidence bool) (Prediction, *knowledge.PredictionAssessment, int) {
	out := Prediction{State: predicted, Confidence: confidence}
	selected := knowledge.UnknownPredictionAssessment()
	selected.Scope = "hypothetical-next-population"
	if cursor.Stopped {
		return out, selected, 0
	}
	steps := 0
	members := 0
	for _, frame := range cursor.Populations {
		members += len(frame)
	}
	for steps < cycles {
		if len(cursor.Populations) >= knowledge.ContextMaxFrames {
			cursor.Stopped = true
			break
		}
		if steps > 0 {
			predicted, confidence = e.advance(out.State, out.Confidence, now, 1)
		}
		input, context := cursor.patternInput(trace, history, anchor)
		channels := e.Memory.Patterns.PredictRecurrent(input, context, now)
		predicted, confidence = e.applyPatternChannels(predicted, confidence, channels)
		assess := e.Memory.Patterns.AssessObservedPrediction
		if requireConfidence {
			assess = e.Memory.Patterns.AssessThoughtPrediction
		}
		assessment := assess(channels.Credit, predicted)
		assessment.Scope = "hypothetical-next-population"
		e.DCCT.assess(assessment, channels.Credit, predicted, requireConfidence)
		steps++
		next := assessment.NodeIDs
		if len(next) == 0 || assessment.Confidence <= knowledge.PopulationContinuationConfidence ||
			members+len(next) > knowledge.ContextMaxMembers ||
			slices.ContainsFunc(trace.Stimulus, func(prior []knowledge.NodeID) bool { return slices.Equal(prior, next) }) ||
			slices.ContainsFunc(cursor.Populations, func(prior []knowledge.NodeID) bool { return slices.Equal(prior, next) }) {
			cursor.Stopped = true
			break
		}
		cursor.Populations = append(cursor.Populations, slices.Clone(next))
		members += len(next)
		out, selected = Prediction{State: predicted, Confidence: confidence}, assessment
	}
	return out, selected, steps
}

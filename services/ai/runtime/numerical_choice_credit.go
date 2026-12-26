//go:build horizon_direct_handoff

package runtime

import (
	"errors"
	"math"
	"slices"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

const (
	maxNumericalChoices = 8
	// Both roles address learned relations using the option population as context.
	// They live after the full range of numerical successor arity landmarks.
	numericalChoiceOperation = numericalSuccessorArity + maxNumericalReads + 1
	numericalChoiceEstimate  = numericalChoiceOperation + 1
)

// NumericalChoiceRequest names a grounded affordance cue and a pre-action
// measurement. Option identities and estimator addresses are learned L1
// populations. Sample is an explicit experimental exploration variate.
type NumericalChoiceRequest struct {
	Cue         []k.NodeID
	SampleID    string
	Measurement k.CompositionInput
	Sample      *float64
	UseEstimate bool
}

type NumericalChoiceOption struct {
	Population []k.NodeID
	Operation  NumericalRelationshipUse
	Estimator  NumericalRelationshipUse
	Estimate   *k.CompositionReadout
}

type NumericalChoiceEvidence struct {
	Status      string
	Selected    int
	Options     []NumericalChoiceOption
	Forecast    []k.NodeID
	SampleID    string
	Measurement k.CompositionInput
	EstimateNS  int64 `json:",omitempty"`
}

func (c *NumericalChoiceRequest) validate(at time.Time) error {
	if c == nil {
		return nil
	}
	if c.SampleID == "" || len(c.SampleID) > 256 || len(c.Measurement.Words) != 0 ||
		!c.Measurement.Scene.ObservedAt.Equal(at) || c.Measurement.RequiredPrecision == nil ||
		c.Sample != nil && (c.UseEstimate || math.IsNaN(*c.Sample) || *c.Sample < 0 || *c.Sample >= 1) {
		return errors.New("invalid numerical choice measurement or sampling")
	}
	if err := validateContinuationSeed(&k.ObservationTrace{Stimulus: [][]k.NodeID{c.Cue}}, 1); err != nil {
		return err
	}
	return c.Measurement.Validate()
}

// chooseNumericalLocked uses the same Brain for L1 affordances, exact learned
// relation addresses, and V6 predictions of realized net return. Unknown
// estimates preserve the established L1 forecast. None of these detached
// internal reads is a second CognitiveProcess or an observed outcome.
func (r *BrainRuntime) chooseNumericalLocked(req NumericalExecutionRequest, prior *k.PredictionAssessment, out *NumericalExecution) ([]k.NodeID, bool, error) {
	c := req.Choice
	if c == nil || (c.Sample == nil && !c.UseEstimate) {
		return nil, false, nil
	}
	var forecast []k.NodeID
	if prior != nil {
		forecast = slices.Clone(prior.NodeIDs)
	}
	choice := &NumericalChoiceEvidence{Status: "unavailable-affordances", Selected: -1,
		Forecast: forecast, SampleID: c.SampleID, Measurement: c.Measurement}
	out.Choice = choice
	catalog := r.activation.PreviewLearnedPopulation(&k.ObservationTrace{Stimulus: [][]k.NodeID{c.Cue}}, req.At)
	out.RelationshipReads++
	if len(catalog.Alternatives) < 2 || len(catalog.Alternatives) > maxNumericalChoices {
		return nil, false, nil
	}
	for _, a := range catalog.Alternatives {
		link := r.numericalRelationLocked(numericalChoiceOperation, a.NodeIDs, req.At, out)
		if link.Status != "bound" {
			return nil, false, nil
		}
		if len(r.brain.HandoffGroupFromForecast(link.Output)) == 0 {
			stop, err := r.numericalStop(link.Output)
			if err != nil || !stop {
				return nil, false, err
			}
		}
		choice.Options = append(choice.Options, NumericalChoiceOption{Population: slices.Clone(a.NodeIDs), Operation: link})
	}
	if c.Sample != nil {
		choice.Selected = int(*c.Sample * float64(len(choice.Options)))
		choice.Status = "exploratory"
		return choice.Options[choice.Selected].Operation.Output, true, nil
	}
	choice.Status = "unavailable-estimate"
	best := 0
	for i := range choice.Options {
		o := &choice.Options[i]
		o.Estimator = r.numericalRelationLocked(numericalChoiceEstimate, o.Population, req.At, out)
		if o.Estimator.Status != "bound" {
			return nil, false, nil
		}
		start := time.Now()
		read, err := r.brain.DirectHandoffRead(r.composition.Config, o.Estimator.Output, c.Measurement, req.At)
		choice.EstimateNS += time.Since(start).Nanoseconds()
		out.NumericalReads++
		if err != nil {
			return nil, false, err
		}
		o.Estimate = &read
		if !read.Accepted || read.NResolution == nil || math.IsNaN(read.NResolution.Value) || math.IsInf(read.NResolution.Value, 0) {
			return nil, false, nil
		}
		if value, incumbent := read.NResolution.Value, choice.Options[best].Estimate.NResolution.Value; value > incumbent || (value == incumbent && slices.Equal(o.Operation.Output, forecast)) {
			best = i
		}
	}
	choice.Selected, choice.Status = best, "estimated"
	return choice.Options[best].Operation.Output, true, nil
}

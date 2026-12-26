//go:build horizon_direct_handoff

package runtime

import (
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

const (
	maxNumericalFrames = 16
	maxNumericalReads  = 16
)

// NumericalLane names a position in the native V6 observation sequence.
type NumericalLane struct {
	Frame      int
	Coordinate int
}

// NumericalSensorFrame is an observation from a grounded instrument. Open
// lanes describe unobserved coordinates. They can only be filled by native
// results after a learned source address has been dereferenced.
type NumericalSensorFrame struct {
	Address                            []knowledge.NodeID
	SampleID, ObservationID, ContextID string
	Revision                           uint64
	Input                              knowledge.CompositionInput
	Open                               []NumericalLane
}

type NumericalSelectionMode uint8

const (
	NumericalContinuation NumericalSelectionMode = iota
	NumericalSingleCycle
	NumericalCycleAndContinuation
	NumericalSequentialCycles
)

type NumericalExecutionRequest struct {
	ObservationID, ContextID string
	Revision                 uint64
	ObservedAt, At           time.Time
	Seed                     *knowledge.ObservationTrace
	Frames                   []NumericalSensorFrame
	Selection                NumericalSelectionMode
	Steps                    int
	Choice                   *NumericalChoiceRequest
	// SelectedReadsOnly isolates execution from downstream transfer.
	SelectedReadsOnly bool
}

type NumericalFact struct {
	Reader                                   []knowledge.NodeID
	Value, AbsError                          float64
	Accepted                                 bool
	Status                                   string
	SourceSampleID, ObservationID, ContextID string
	Revision                                 uint64
	ObservedAt, ProducedAt                   time.Time
	Parents                                  []int // Indices into this readout's invocations.
}

type NumericalConsumption struct {
	Lane            NumericalLane
	Fact            int // Index into this readout's invocations.
	Value, AbsError float64
	Witnesses       []knowledge.PatternID
}

// NumericalInvocation records consumption only after submitting the input to
// V6. Fact and Read are nil for a blocked operation.
type NumericalInvocation struct {
	Reader, FrameAddress []knowledge.NodeID
	InvocationWitnesses  []knowledge.PatternID
	InputSample          string
	Input                *knowledge.CompositionInput
	Consumed             []NumericalConsumption
	Read                 *knowledge.CompositionReadout
	Fact                 *NumericalFact
	Status               string
	Derived              bool
}

type NumericalRelationshipUse struct {
	Cue, Address, Output []knowledge.NodeID
	Witnesses            []knowledge.PatternID
	Confidence           float64
	Status               string
}

type NumericalExecution struct {
	BrainIdentity, ObservationID, ContextID, Status                   string
	InitialRevision, FinalRevision                                    uint64
	Selection                                                         *ContinuationReadout
	Choice                                                            *NumericalChoiceEvidence `json:",omitempty"`
	CognitiveForecasts                                                []ContinuationForecast
	CognitiveComposition                                              []*knowledge.CompositionReadout
	Relationships                                                     []NumericalRelationshipUse
	Invocations                                                       []NumericalInvocation
	Conclusions                                                       []int // Last released frontier after a supported termination.
	ExternalCalls, CognitiveCycles, SelectionSteps, RelationshipReads int
	NumericalReads, ProducedFacts, ConsumedFacts                      int
	Microsteps                                                        uint64
	SelectionCostNS, InvocationCostNS, TransferCostNS, ElapsedNS      int64
}

func (req NumericalExecutionRequest) validate() error {
	if req.ObservationID == "" || req.ContextID == "" || req.ObservedAt.IsZero() ||
		req.At.Before(req.ObservedAt) || len(req.Frames) > maxNumericalFrames ||
		req.Selection > NumericalSequentialCycles {
		return errors.New("invalid numerical observation or execution budget")
	}
	if err := validateContinuationSeed(req.Seed, req.Steps); err != nil {
		return err
	}
	if req.Choice != nil && req.Selection != NumericalSingleCycle {
		return errors.New("numerical choice requires one cognitive cycle")
	}
	if err := req.Choice.validate(req.ObservedAt); err != nil {
		return err
	}
	used := make(map[string]bool, len(req.Frames))
	for _, f := range req.Frames {
		if err := validateContinuationSeed(&knowledge.ObservationTrace{Stimulus: [][]knowledge.NodeID{f.Address}}, 1); err != nil {
			return err
		}
		if f.SampleID == "" || f.ObservationID == "" || f.ContextID == "" || len(f.Input.Words) != 0 ||
			len(f.Input.Sequence) == 0 || len(f.Open) > 6 || f.Input.RequiredPrecision == nil {
			return errors.New("invalid instrument observation")
		}
		if err := f.Input.Validate(); err != nil {
			return err
		}
		key := numericalPopulationKey(f.Address)
		if used[key] {
			return errors.New("ambiguous instrument address")
		}
		used[key] = true
		lanes := make(map[NumericalLane]bool, len(f.Open))
		for _, lane := range f.Open {
			if lane.Frame < 0 || lane.Frame >= len(f.Input.Sequence) || lane.Coordinate < 0 || lane.Coordinate >= 6 ||
				lanes[lane] || f.Input.Sequence[lane.Frame][6] != 1 || f.Input.Sequence[lane.Frame][lane.Coordinate] != 0 ||
				len(f.Input.MeasurementError) > 0 && f.Input.MeasurementError[lane.Frame][lane.Coordinate] != 0 {
				return errors.New("invalid unobserved numerical lane")
			}
			lanes[lane] = true
		}
	}
	return nil
}

// ExecuteLearnedNumerical runs the Brain's selected native heads and consumes
// only results produced in this observation. The caller supplies all sensor
// frames before selection, with no reader or successor addresses in them.
func (r *BrainRuntime) ExecuteLearnedNumerical(req NumericalExecutionRequest) (out NumericalExecution, err error) {
	if r == nil || r.brain == nil || r.activation == nil {
		return out, errors.New("brain runtime is unavailable")
	}
	if err := req.validate(); err != nil {
		return out, err
	}
	req, err = freezeComposition(req)
	if err != nil {
		return out, err
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.ensureWritableLocked(); err != nil {
		return out, err
	}
	if r.composition == nil || r.composition.Config.Version != knowledge.NeuralCompositionMetricV6 {
		return out, errors.New("numerical execution requires native V6")
	}
	known := func(id knowledge.NodeID) bool { return r.brain.Registry.GetByID(id) != nil }
	if err := req.Seed.Validate(known); err != nil {
		return out, err
	}
	if req.Choice != nil {
		cue := &knowledge.ObservationTrace{Stimulus: [][]knowledge.NodeID{req.Choice.Cue}}
		if err := cue.Validate(known); err != nil {
			return out, err
		}
	}
	start, before := time.Now(), r.activation.Microsteps()
	out = NumericalExecution{BrainIdentity: BrainIdentity, ObservationID: req.ObservationID,
		ContextID: req.ContextID, InitialRevision: r.seq, ExternalCalls: 1}
	defer func() {
		out.FinalRevision = r.seq
		out.Microsteps = r.activation.Microsteps() - before
		out.ElapsedNS = time.Since(start).Nanoseconds()
	}()
	switch {
	case req.Revision != r.seq:
		out.Status = "stale-revision"
		return out, nil
	case req.At.Sub(req.ObservedAt) > time.Duration(r.composition.Config.MaxSceneAgeNS):
		out.Status = "stale-observation"
		return out, nil
	}
	selected, status, err := r.numericalSelectionLocked(req, &out)
	if err != nil {
		return out, err
	}
	if status != "complete" {
		out.Status = status
		return out, nil
	}
	err = r.applyNumericalRelationshipsLocked(req, selected, &out)
	return out, err
}

func (r *BrainRuntime) numericalSelectionLocked(req NumericalExecutionRequest, out *NumericalExecution) ([][]knowledge.NodeID, string, error) {
	start := time.Now()
	defer func() { out.SelectionCostNS = time.Since(start).Nanoseconds() }()
	selectByContinuation := req.Selection == NumericalContinuation || req.Selection == NumericalCycleAndContinuation
	seed := req.Seed.Clone()
	var groups [][]knowledge.NodeID
	if req.Selection != NumericalContinuation {
		for i := 0; i < req.Steps; i++ {
			c, err := r.cognitiveProcessLocked(Event{ID: fmt.Sprintf("numerical-execution/%s/%d", req.ObservationID, i),
				EpisodeID: req.ObservationID, Timestamp: req.At, Cycles: 1, ResetContext: true, NeuralTrace: seed})
			if err != nil {
				return nil, "selection-error", err
			}
			out.CognitiveCycles++
			if c.Composition != nil {
				out.CognitiveComposition = append(out.CognitiveComposition, c.Composition)
				if c.Composition.NResolution != nil {
					out.NumericalReads++
				}
			}
			a := c.PredictionAssessment
			out.CognitiveForecasts = append(out.CognitiveForecasts, summarizeContinuationForecast(a))
			if req.Selection == NumericalCycleAndContinuation {
				break
			}
			if req.Choice != nil {
				population, chosen, err := r.chooseNumericalLocked(req, a, out)
				if err != nil {
					return nil, "selection-error", err
				}
				if chosen {
					return r.brain.HandoffGroupFromForecast(population), "complete", nil
				}
			}
			if a == nil || len(a.NodeIDs) == 0 || a.Confidence <= ContinuationConfidenceGate ||
				len(a.NodeIDs) > MaxContinuationMembers {
				return nil, "selection-unavailable", nil
			}
			readers := r.brain.HandoffGroupFromForecast(a.NodeIDs)
			groups = append(groups, readers...)
			if req.Selection == NumericalSingleCycle {
				return groups, "complete", nil
			}
			stop, err := r.numericalStop(a.NodeIDs)
			if err != nil || stop {
				return groups, "complete", err
			}
			seed.Stimulus = append(seed.Stimulus, slices.Clone(a.NodeIDs))
			if err := validateContinuationSeed(seed, 1); err != nil {
				return nil, "selection-step-limit", nil
			}
		}
	}
	if !selectByContinuation {
		return nil, "selection-step-limit", nil
	}
	native, err := r.readLearnedContinuationLocked(seed, req.Steps, req.At)
	out.Selection = &native
	out.SelectionSteps = len(native.Steps)
	if err != nil || native.Status != ContinuationComplete {
		return nil, "selection-" + string(native.Status), err
	}
	// The final empty spelling is the native continuation STOP.
	for _, step := range native.Steps[:len(native.Steps)-1] {
		groups = append(groups, r.brain.HandoffGroupFromForecast(step.Forecast.NodeIDs)...)
	}
	return groups, "complete", nil
}

func (r *BrainRuntime) numericalStop(pop []knowledge.NodeID) (bool, error) {
	spelling, err := r.brain.ReadLearnedSpelling(pop)
	return spelling.Status == knowledge.SpellingDecoded && len(spelling.Scalars) == 0, err
}

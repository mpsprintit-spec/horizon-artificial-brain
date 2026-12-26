//go:build horizon_direct_handoff

package runtime

import (
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

const (
	numericalInvocationLandmark = 0
	numericalSuccessorLandmark  = 1
	numericalLaneLandmark       = 2
	numericalSuccessorArity     = numericalLaneLandmark + 6*knowledge.MaxCompositionSequence
)

// Landmarks identify structural roles in the observation codec. They carry no
// source/receiver identities. Grounding and all associations use normal WAL
// commands, and the landmarks are recovered from the Brain's projections.
func numericalRelationLandmark(index int) knowledge.NeuralVector {
	v := make([]float64, 128)
	if index >= numericalSuccessorArity {
		v[3], v[100+index-numericalSuccessorArity] = 1, 1
	} else if index < numericalLaneLandmark {
		v[index] = 1
	} else {
		lane := index - numericalLaneLandmark
		v[numericalLaneLandmark] = 1
		v[8+lane/6] = 1
		v[80+lane%6] = 1
	}
	return knowledge.NewNeuralVector(v)
}

func numericalSuccessorIndex(sources int) int {
	if sources == 1 {
		return numericalSuccessorLandmark
	}
	return numericalSuccessorArity + sources
}

func numericalLaneIndex(lane NumericalLane) int {
	return numericalLaneLandmark + 6*lane.Frame + lane.Coordinate
}

func numericalPopulationUnion(groups ...[]knowledge.NodeID) []knowledge.NodeID {
	var ids []knowledge.NodeID
	for _, group := range groups {
		ids = append(ids, group...)
	}
	slices.Sort(ids)
	return slices.Compact(ids)
}

func numericalPopulationKey(ids []knowledge.NodeID) string {
	return fmt.Sprint(numericalPopulationUnion(ids))
}

func (r *BrainRuntime) numericalRelationLocked(role int, ids []knowledge.NodeID, at time.Time, out *NumericalExecution) NumericalRelationshipUse {
	marker := r.brain.GroundedNumericalRelation(numericalRelationLandmark(role))
	relation := NumericalRelationshipUse{Status: "unbound"}
	if len(marker) != 0 && len(ids) > 0 && len(ids) <= MaxContinuationMembers {
		address := numericalPopulationUnion(ids)
		relation.Cue = marker
		relation.Address = address
		seed := &knowledge.ObservationTrace{Stimulus: [][]knowledge.NodeID{marker}, Context: [][]knowledge.NodeID{address}}
		a, witnesses := r.activation.PreviewCreditWitness(seed, at)
		out.RelationshipReads++
		relation.Output, relation.Confidence = slices.Clone(a.NodeIDs), a.Confidence
		relation.Witnesses = r.brain.Patterns.ExactNumericalRelationWitnesses(witnesses, marker, address)
		if len(relation.Witnesses) > 0 && a.Confidence > ContinuationConfidenceGate && len(a.NodeIDs) <= MaxContinuationMembers {
			relation.Status = "bound"
		}
	}
	out.Relationships = append(out.Relationships, relation)
	return relation
}

func (r *BrainRuntime) applyNumericalRelationshipsLocked(req NumericalExecutionRequest, frontier [][]knowledge.NodeID, out *NumericalExecution) error {
	frames := make(map[string]NumericalSensorFrame, len(req.Frames))
	for _, f := range req.Frames {
		frames[numericalPopulationKey(f.Address)] = f
	}
	seen := make(map[string]int)
	out.Status = "complete"
	if len(frontier) == 0 {
		return nil
	}
	for derived := false; ; derived = true {
		var released []int
		for _, reader := range frontier {
			key := numericalPopulationKey(reader)
			if _, ok := seen[key]; ok {
				out.Status = "repeated-invocation"
				return nil
			}
			if len(out.Invocations) >= maxNumericalReads {
				out.Status = "execution-budget"
				return nil
			}
			op, err := r.invokeNumericalLocked(req, reader, frames, seen, derived, out)
			index := len(out.Invocations)
			seen[key] = index
			out.Invocations = append(out.Invocations, op)
			if err != nil {
				out.Status = "read-error"
				return err
			}
			if op.Fact == nil || !op.Fact.Accepted {
				if out.Status == "complete" {
					out.Status = op.Status
				}
			} else {
				released = append(released, index)
			}
		}
		if out.Status != "complete" {
			return nil
		}
		if req.SelectedReadsOnly {
			out.Conclusions = released
			return nil
		}
		start := time.Now()
		next := r.numericalRelationLocked(numericalSuccessorIndex(len(frontier)), numericalPopulationUnion(frontier...), req.At, out)
		out.TransferCostNS += time.Since(start).Nanoseconds()
		if next.Status != "bound" {
			out.Status = "receiver-unavailable"
			return nil
		}
		stop, err := r.numericalStop(next.Output)
		if err != nil {
			out.Status = "termination-error"
			return err
		}
		if stop {
			out.Conclusions = released
			return nil
		}
		frontier = r.brain.HandoffGroupFromForecast(next.Output)
		if len(frontier) == 0 {
			out.Status = "receiver-not-learned"
			return nil
		}
	}
}

func (r *BrainRuntime) invokeNumericalLocked(req NumericalExecutionRequest, reader []knowledge.NodeID,
	frames map[string]NumericalSensorFrame, seen map[string]int, derived bool, out *NumericalExecution) (op NumericalInvocation, err error) {
	start, priorTransfer := time.Now(), out.TransferCostNS
	defer func() {
		out.InvocationCostNS += time.Since(start).Nanoseconds() - (out.TransferCostNS - priorTransfer)
	}()
	op = NumericalInvocation{Reader: slices.Clone(reader), Derived: derived, Status: "invocation-unbound"}
	link := r.numericalRelationLocked(numericalInvocationLandmark, reader, req.At, out)
	op.InvocationWitnesses = link.Witnesses
	if link.Status != "bound" {
		return op, nil
	}
	op.FrameAddress = link.Output
	f, ok := frames[numericalPopulationKey(link.Output)]
	if !ok {
		op.Status = "missing-sensor-frame"
		return op, nil
	}
	op.InputSample = f.SampleID
	if f.ObservationID != req.ObservationID || f.ContextID != req.ContextID ||
		f.Revision != req.Revision || !f.Input.Scene.ObservedAt.Equal(req.ObservedAt) {
		op.Status = "sensor-provenance-mismatch"
		return op, nil
	}
	in, err := freezeComposition(f.Input)
	if err != nil {
		return op, err
	}
	if derived != (len(f.Open) > 0) {
		op.Status = "unavailable-input-contract"
		return op, nil
	}
	var consumed []NumericalConsumption
	if derived {
		transferredAt := time.Now()
		consumed, op.Status = r.bindNumericalLanesLocked(req, reader, f.Open, &in, seen, out)
		out.TransferCostNS += time.Since(transferredAt).Nanoseconds()
		if op.Status != "bound" {
			return op, nil
		}
	}
	op.Input = &in
	read, err := r.brain.DirectHandoffRead(r.composition.Config, reader, in, req.At)
	out.NumericalReads++
	if err != nil {
		return op, err
	}
	op.Consumed = consumed
	out.ConsumedFacts += len(consumed)
	read.Sequence, read.BrainIdentity = r.seq, BrainIdentity
	op.Read, op.Status = &read, read.Status
	if read.NResolution == nil || read.NResolution.EstimatedAbsError == nil {
		return op, nil
	}
	value, uncertainty := read.NResolution.Value, *read.NResolution.EstimatedAbsError
	accepted := read.Accepted && !math.IsNaN(value) && !math.IsInf(value, 0) &&
		!math.IsNaN(uncertainty) && !math.IsInf(uncertainty, 0)
	if accepted != read.Accepted {
		op.Status = "invalid-numerical-result"
	}
	op.Fact = &NumericalFact{Reader: op.Reader, Value: value, AbsError: uncertainty, Accepted: accepted,
		Status: op.Status, SourceSampleID: f.SampleID, ObservationID: req.ObservationID, ContextID: req.ContextID,
		Revision: r.seq, ObservedAt: req.ObservedAt, ProducedAt: req.At}
	for _, c := range consumed {
		op.Fact.Parents = append(op.Fact.Parents, c.Fact)
	}
	if accepted {
		out.ProducedFacts++
	}
	return op, nil
}

func (r *BrainRuntime) bindNumericalLanesLocked(req NumericalExecutionRequest, reader []knowledge.NodeID, lanes []NumericalLane,
	in *knowledge.CompositionInput, seen map[string]int, out *NumericalExecution) ([]NumericalConsumption, string) {
	if len(in.MeasurementError) == 0 {
		in.MeasurementError = make([][]float64, len(in.Sequence))
		for i := range in.MeasurementError {
			in.MeasurementError[i] = make([]float64, 6)
		}
	}
	var used []NumericalConsumption
	for _, lane := range lanes {
		mapping := r.numericalRelationLocked(numericalLaneIndex(lane), reader, req.At, out)
		if mapping.Status != "bound" {
			return nil, "input-unbound"
		}
		idx, ok := seen[numericalPopulationKey(mapping.Output)]
		if !ok {
			return nil, "prediction-unavailable"
		}
		fact := out.Invocations[idx].Fact
		if fact == nil || !fact.Accepted || math.Abs(fact.Value) > 1 {
			return nil, "prediction-unusable"
		}
		if fact.Revision != r.seq || fact.ObservationID != req.ObservationID ||
			fact.ContextID != req.ContextID || !fact.ObservedAt.Equal(req.ObservedAt) || !fact.ProducedAt.Equal(req.At) {
			return nil, "prediction-provenance-mismatch"
		}
		in.Sequence[lane.Frame][lane.Coordinate] = fact.Value
		in.MeasurementError[lane.Frame][lane.Coordinate] = fact.AbsError
		used = append(used, NumericalConsumption{Lane: lane, Fact: idx,
			Value: fact.Value, AbsError: fact.AbsError, Witnesses: mapping.Witnesses})
	}
	return used, "bound"
}

package activation

import (
	"encoding/json"
	"errors"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// StateSnapshot captures the engine's internal recurrent state. It is runtime
// state, not a second memory substrate, and is persisted only so a checkpoint
// can resume the same ongoing neural process.
type StateSnapshot struct {
	Expired               json.RawMessage                     `json:"dcct_expired,omitempty"`
	CreditReceipts        json.RawMessage                    `json:"dcct_receipts,omitempty"`
	CaptureStatus         json.RawMessage                      `json:"dcct_status,omitempty"`
	Pending               map[string]PendingContribution `json:"pending_contributions,omitempty"`
	ObservationPrediction *ObservationPrediction         `json:"observation_prediction,omitempty"`
	ThoughtContinuation   *ThoughtContinuation           `json:"thought_continuation,omitempty"`
	ContextState          *ContextState                  `json:"recurrent_context,omitempty"`
	LastTrace             *knowledge.ObservationTrace    `json:"last_observation_trace,omitempty"`
	InternalState         map[knowledge.NodeID]float64   `json:"internal_state,omitempty"`
	InternalConfidence    map[knowledge.NodeID]float64   `json:"internal_confidence,omitempty"`
	LastPrediction        map[knowledge.NodeID]float64   `json:"last_prediction,omitempty"`
	LastPredictionConf    map[knowledge.NodeID]float64   `json:"last_prediction_confidence,omitempty"`
}

func (e *Engine) SnapshotState() StateSnapshot {
	if e == nil {
		return StateSnapshot{}
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	return StateSnapshot{Pending: clonePending(e.pending),
		LastTrace:             e.lastTrace.Clone(),
		ObservationPrediction: e.observationPrediction.Clone(),
		ContextState:          e.contextState.Clone(),
		ThoughtContinuation:   e.thoughtContinuation.clone(),
		InternalState:         cloneState(e.internalState),
		InternalConfidence:    cloneState(e.internalConfidence),
		LastPrediction:        cloneState(e.lastPrediction),
		LastPredictionConf:    cloneState(e.lastPredictionConf),
	}
}

func (e *Engine) RestoreState(snapshot StateSnapshot) {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.pending = clonePending(snapshot.Pending)
	e.internalState = cloneState(snapshot.InternalState)
	e.internalConfidence = cloneState(snapshot.InternalConfidence)
	e.lastPrediction = cloneState(snapshot.LastPrediction)
	e.lastPredictionConf = cloneState(snapshot.LastPredictionConf)
	e.lastTrace = snapshot.LastTrace.Clone()
	e.contextState = snapshot.ContextState.Clone()
	e.thoughtContinuation = snapshot.ThoughtContinuation.clone()
	e.observationPrediction = snapshot.ObservationPrediction.Clone()
}

// PredictionSnapshot returns the current expected neural state at the exact
// boundary before an external event. The returned maps are defensive copies.
func (e *Engine) PredictionSnapshot() Prediction {
	if e == nil {
		return Prediction{State: map[knowledge.NodeID]float64{}, Confidence: map[knowledge.NodeID]float64{}}
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	return Prediction{State: cloneState(e.lastPrediction), Confidence: cloneState(e.lastPredictionConf)}
}

// PredictionError compares a captured prediction with the resulting neural
// state without mutating the substrate.
func (e *Engine) PredictionError(prediction Prediction, actual map[knowledge.NodeID]float64) float64 {
	if e == nil {
		return 0
	}
	return stateDifference(prediction.State, actual)
}

// ValidateNoExperimentalCredit rejects archives that contain active or historical
// experimental pulse-credit state. Import those only in the archived research build.
func (s StateSnapshot) ValidateNoExperimentalCredit() error {
	if len(s.Expired)+len(s.CreditReceipts)+len(s.CaptureStatus) != 0 {
		return errors.New("experimental pulse-credit state requires archived research build")
	}
	for _, p := range s.Pending {
		if len(p.Witness) != 0 {
			return errors.New("experimental pulse-credit witness requires archived research build")
		}
	}
	return nil
}

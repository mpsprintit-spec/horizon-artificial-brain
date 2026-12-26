//go:build horizon_direct_handoff && horizon_universal_credit_experiment

package runtime

import (
	"errors"
	"math"
	"slices"
	"sync"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// Numerical commands are bound to the selected conclusion of the same
// execution. The actuator echoes this ticket after consuming the command.
type ucNumericalCommand struct {
	Episode, Context, Brain, Digest string
	Revision                        uint64
	Conclusion                      int
	ObservedAt, ProducedAt          time.Time
	Value, AbsError                 float64
}

type ucNumericalActuation struct {
	Command    ucNumericalCommand
	ID, Device string
	Applied    float64
	At         time.Time
}

type ucNumericalOutcome struct {
	Action   ucNumericalActuation
	SampleID string
	At       time.Time
	Residual float64
}

type ucNumericalSource struct {
	Use  NumericalConsumption
	Fact NumericalFact
}

type ucNumericalEvidence struct {
	Receiver  NumericalFact
	Sources   []ucNumericalSource
	Witnesses []k.PatternID
	Input     k.CompositionInput
}

type ucNumericalReceipt struct {
	Evidence ucNumericalEvidence
	Outcome  ucNumericalOutcome
	Digest   string
}

type ucNumericalPending struct {
	command  ucNumericalCommand
	evidence ucNumericalEvidence
	action   *ucNumericalActuation
}

// This session transports usage evidence to the native learner. It contains
// no model parameters and does not choose a reader or change the readout.
type ucNumericalSession struct {
	r       *BrainRuntime
	mu      sync.Mutex
	pending map[string]ucNumericalPending
	used    map[string]struct{}
}

func ucNewNumerical(r *BrainRuntime) *ucNumericalSession {
	return &ucNumericalSession{r: r, pending: make(map[string]ucNumericalPending), used: make(map[string]struct{})}
}

func (s *ucNumericalSession) execute(req NumericalExecutionRequest) (NumericalExecution, *ucNumericalCommand, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if _, used := s.used[req.ObservationID]; used {
		return NumericalExecution{}, nil, errors.New("consumed episode already committed")
	}
	if _, open := s.pending[req.ObservationID]; open || len(req.ObservationID) > 128 ||
		len(s.pending) >= ucMaxPending || len(s.used) >= ucMaxCommitted {
		return NumericalExecution{}, nil, errors.New("invalid or full numerical credit session")
	}
	run, err := s.r.ExecuteLearnedNumerical(req)
	if err != nil || run.Status != "complete" || len(run.Conclusions) != 1 {
		return run, nil, err
	}
	i := run.Conclusions[0]
	evidence, err := ucUsedNumerical(run, i)
	if err != nil {
		return run, nil, err
	}
	// A terminal reader can produce a legitimate command without consuming
	// another fact. It is outside this consumption-credit protocol.
	if len(evidence.Sources) == 0 {
		return run, nil, nil
	}
	evidence, err = freezeComposition(evidence)
	if err != nil {
		return run, nil, err
	}
	cmd := ucNumericalCommand{Episode: run.ObservationID, Context: run.ContextID, Brain: run.BrainIdentity,
		Revision: run.FinalRevision, Conclusion: i, ObservedAt: req.ObservedAt.UTC(), ProducedAt: req.At.UTC(),
		Value: evidence.Receiver.Value, AbsError: evidence.Receiver.AbsError}
	cmd.Digest = k.NativeDigest([]any{cmd, evidence})
	s.pending[req.ObservationID] = ucNumericalPending{command: cmd, evidence: evidence}
	return run, &cmd, nil
}

func ucUsedNumerical(run NumericalExecution, index int) (ucNumericalEvidence, error) {
	var evidence ucNumericalEvidence
	if index < 0 || index >= len(run.Invocations) {
		return evidence, errors.New("numerical conclusion is not an invocation")
	}
	op := run.Invocations[index]
	valid := func(f *NumericalFact) bool {
		return f != nil && f.Accepted && f.ObservationID == run.ObservationID && f.ContextID == run.ContextID &&
			f.Revision == run.FinalRevision && f.SourceSampleID != "" && !f.ObservedAt.IsZero() && !f.ProducedAt.Before(f.ObservedAt)
	}
	if !slices.Contains(run.Conclusions, index) || !valid(op.Fact) || op.Input == nil || op.Read == nil ||
		len(op.InvocationWitnesses) == 0 || len(op.Consumed) != len(op.Fact.Parents) {
		return evidence, errors.New("no released numerical consumption endpoint")
	}
	evidence.Receiver = *op.Fact
	evidence.Input = *op.Input
	evidence.Witnesses = op.InvocationWitnesses
	for i, use := range op.Consumed {
		lane := use.Lane
		if use.Fact < 0 || use.Fact >= index || op.Fact.Parents[i] != use.Fact || len(use.Witnesses) == 0 ||
			lane.Frame < 0 || lane.Frame >= len(op.Input.Sequence) || lane.Frame >= len(op.Input.MeasurementError) ||
			lane.Coordinate < 0 || lane.Coordinate >= len(op.Input.Sequence[lane.Frame]) ||
			lane.Coordinate >= len(op.Input.MeasurementError[lane.Frame]) {
			return ucNumericalEvidence{}, errors.New("numerical source has no consumed coordinate")
		}
		parent := run.Invocations[use.Fact].Fact
		if !valid(parent) || !parent.ProducedAt.Equal(op.Fact.ProducedAt) || !parent.ObservedAt.Equal(op.Fact.ObservedAt) ||
			parent.Value != use.Value || parent.AbsError != use.AbsError ||
			op.Input.Sequence[lane.Frame][lane.Coordinate] != use.Value ||
			op.Input.MeasurementError[lane.Frame][lane.Coordinate] != use.AbsError {
			return ucNumericalEvidence{}, errors.New("numerical consumption disagrees with its source")
		}
		evidence.Sources = append(evidence.Sources, ucNumericalSource{Use: use, Fact: *parent})
	}
	return evidence, nil
}

func (s *ucNumericalSession) acknowledge(action ucNumericalActuation) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, ok := s.pending[action.Command.Episode]
	if !ok || p.action != nil || p.command != action.Command || action.ID == "" || len(action.ID) > 256 ||
		action.Device == "" || len(action.Device) > 128 || !action.At.After(p.command.ProducedAt) ||
		action.At.Sub(p.command.ProducedAt) > ucTTL || !ucBounded(action.Applied) {
		return errors.New("no matching numerical command consumption")
	}
	p.action = &action
	s.pending[action.Command.Episode] = p
	return nil
}

func ucBounded(v float64) bool { return !math.IsNaN(v) && math.Abs(v) <= 1 }

func (s *ucNumericalSession) observe(o ucNumericalOutcome) (ucNumericalReceipt, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	episode := o.Action.Command.Episode
	p, ok := s.pending[episode]
	if !ok || p.action == nil || *p.action != o.Action || o.SampleID == "" || len(o.SampleID) > 256 ||
		!o.At.After(o.Action.At) || o.At.Sub(p.command.ProducedAt) > ucTTL ||
		!ucBounded(o.Residual) || !ucBounded(o.Residual+o.Action.Applied) {
		return ucNumericalReceipt{}, errors.New("no matching numerical action consequence")
	}
	s.r.mu.Lock()
	defer s.r.mu.Unlock()
	if err := s.r.ensureWritableLocked(); err != nil {
		return ucNumericalReceipt{}, err
	}
	if s.r.seq != p.command.Revision {
		return ucNumericalReceipt{}, errors.New("numerical action revision changed before consequence")
	}
	receipt := ucNumericalReceipt{Evidence: p.evidence, Outcome: o}
	receipt.Digest = k.NativeDigest(receipt)
	s.used[episode] = struct{}{}
	delete(s.pending, episode)
	return receipt, nil
}

// Discard closes an episode for which the instrument has no outcome to supply.
// No open ticket survives a closed experimental transport session.
func (s *ucNumericalSession) discard(episode string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.pending, episode)
}

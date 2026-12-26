//go:build horizon_direct_handoff && horizon_universal_credit_experiment

package runtime

import (
	"errors"
	"sync"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// A choice can issue zero or several commands. Each released command carries
// the same V6 consumption evidence used by the existing single-receiver path.
type ucChoiceTicket struct {
	Episode, Context, Brain, Digest string
	Revision                        uint64
	ProducedAt                      time.Time
}

type ucChoiceAction struct {
	Ticket     ucChoiceTicket
	ID, Device string
	At         time.Time
}

type ucChoiceObservation struct {
	Action    ucChoiceAction
	SampleID  string
	At        time.Time
	NetReturn float64
}

type ucChoiceReceipt struct {
	Option      NumericalChoiceOption
	Measurement k.CompositionInput
	Released    []ucNumericalEvidence
	Observation ucChoiceObservation
	Digest      string
}

type ucChoiceSession struct {
	r       *BrainRuntime
	mu      sync.Mutex
	ticket  ucChoiceTicket
	pending ucChoiceReceipt
	action  *ucChoiceAction
}

// execute opens one factual episode. The execution produces the option and
// operand identities. A caller cannot submit a preferred or fabricated option.
func (s *ucChoiceSession) execute(req NumericalExecutionRequest) (NumericalExecution, *ucChoiceTicket, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ticket.Digest != "" || len(req.ObservationID) > 128 {
		return NumericalExecution{}, nil, errors.New("another numerical choice is pending or its identity is invalid")
	}
	run, err := s.r.ExecuteLearnedNumerical(req)
	if err != nil || run.Status != "complete" || run.Choice == nil || run.Choice.Selected < 0 {
		return run, nil, err
	}
	p := ucChoiceReceipt{Option: run.Choice.Options[run.Choice.Selected], Measurement: run.Choice.Measurement}
	for _, i := range run.Conclusions {
		used, err := ucUsedNumerical(run, i)
		if err != nil {
			return run, nil, err
		}
		p.Released = append(p.Released, used)
	}
	p, err = freezeComposition(p)
	if err != nil {
		return run, nil, err
	}
	ticket := ucChoiceTicket{Episode: run.ObservationID, Context: run.ContextID,
		Brain: run.BrainIdentity, Revision: run.FinalRevision, ProducedAt: req.At.UTC()}
	ticket.Digest = k.NativeDigest([]any{ticket, p})
	s.ticket, s.pending = ticket, p
	return run, &ticket, nil
}

func (s *ucChoiceSession) acknowledge(action ucChoiceAction) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.ticket.Digest == "" || s.action != nil || action.Ticket != s.ticket ||
		action.ID == "" || len(action.ID) > 256 || action.Device == "" || len(action.Device) > 128 ||
		!action.At.After(s.ticket.ProducedAt) || action.At.Sub(s.ticket.ProducedAt) > ucTTL {
		return errors.New("no matching actuation of the numerical choice")
	}
	s.action = &action
	return nil
}

func (s *ucChoiceSession) observe(o ucChoiceObservation) (ucChoiceReceipt, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.action == nil || *s.action != o.Action || o.SampleID == "" || len(o.SampleID) > 256 ||
		!o.At.After(o.Action.At) || o.At.Sub(s.ticket.ProducedAt) > ucTTL || !ucBounded(o.NetReturn) {
		return ucChoiceReceipt{}, errors.New("no matching physical consequence for the numerical choice")
	}
	s.r.mu.Lock()
	defer s.r.mu.Unlock()
	if err := s.r.ensureWritableLocked(); err != nil {
		return ucChoiceReceipt{}, err
	}
	if s.r.seq != s.ticket.Revision {
		return ucChoiceReceipt{}, errors.New("numerical choice revision changed before consequence")
	}
	p := s.pending
	p.Observation = o
	p.Digest = k.NativeDigest(p)
	s.clearLocked()
	return p, nil
}

func (s *ucChoiceSession) clearLocked() {
	s.ticket, s.pending, s.action = ucChoiceTicket{}, ucChoiceReceipt{}, nil
}

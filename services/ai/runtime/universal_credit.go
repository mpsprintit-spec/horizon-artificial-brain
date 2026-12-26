//go:build horizon_universal_credit_experiment

package runtime

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

const (
	ucMaxPending   = 8
	ucMaxBytes     = 16 << 10
	ucMaxCommitted = 256 // Do not silently evict dedup keys during a run.
	ucTTL          = 30 * time.Second
)

// ucSession is opt-in experimental engine instrumentation. Not registered on a
// production runtime or exposed to agents/adapters as a route-selection API.
type ucSession struct {
	mu   sync.Mutex
	r    *BrainRuntime
	open map[string]*ucEpisode
	used map[string]ucReceipt
}
type ucEpisode struct {
	at        time.Time
	seq       uint64
	cue       *k.ObservationTrace
	pop       []k.NodeID
	relations []k.PatternID
	received  time.Time
	payload   []byte
	frames    [][]k.NodeID
}
type ucOutcome struct {
	Source string
	Raw    []byte // Original sensor bytes, not reconstructed from projected frames.
	Frames [][]k.NodeID
	At     time.Time
}
type ucReceipt struct {
	Revision                    uint64
	Relations                   []k.PatternID
	Payload, Raw                []byte
	Context                     *k.ObservationTrace
	Output                      [][]k.NodeID
	Source                      string
	Emitted, Consumed, Observed time.Time
	SHA                         string
}

func ucNew(r *BrainRuntime) *ucSession {
	return &ucSession{r: r, open: make(map[string]*ucEpisode), used: make(map[string]ucReceipt)}
}
func (c *ucSession) preview(id string, cue *k.ObservationTrace, at time.Time) (*k.PredictionAssessment, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(id) == 0 || len(id) > 128 || at.IsZero() || len(c.open) >= ucMaxPending || len(c.used) >= ucMaxCommitted || c.open[id] != nil || c.used[id].Revision != 0 {
		return nil, errors.New("invalid or full credit session")
	}
	if err := validateContinuationSeed(cue, 1); err != nil {
		return nil, err
	}
	c.r.mu.Lock()
	defer c.r.mu.Unlock()
	if err := cue.Validate(func(n k.NodeID) bool { return c.r.brain.Registry.GetByID(n) != nil }); err != nil {
		return nil, err
	}
	out, ids := c.r.activation.PreviewCreditWitness(cue, at)
	if len(ids) > 0 && len(ids) <= 64 && out.Confidence > ContinuationConfidenceGate {
		c.open[id] = &ucEpisode{at: at, seq: c.r.seq, cue: cue.Clone(), pop: slices.Clone(out.NodeIDs), relations: ids}
	}
	return out, nil
}

// Called by the experimental receiver only after it has consumed the payload.
// Equality to emitted population checks dispatch integrity, not relevance.
func (c *ucSession) consumed(id string, pop []k.NodeID, value []byte, frames [][]k.NodeID, at time.Time) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	e := c.open[id]
	if e == nil || !e.received.IsZero() || !at.After(e.at) || at.Sub(e.at) > ucTTL || !slices.Equal(e.pop, pop) || len(value) == 0 || len(value) > ucMaxBytes {
		return errors.New("no matching consumed credit witness")
	}
	if len(frames) == 0 || len(frames) > 8 {
		return errors.New("invalid consumed frames")
	}
	for _, f := range frames {
		if len(f) == 0 || len(f) > 64 {
			return errors.New("invalid consumed population")
		}
	}
	e.frames = k.ClonePopulationFrames(frames)
	e.received = at
	e.payload = slices.Clone(value)
	return nil
}
func (c *ucSession) discard(id string) { c.mu.Lock(); defer c.mu.Unlock(); delete(c.open, id) }

// observe never treats an outcome as a measure of usefulness. It applies the
// historical native ordered learner on the recorded relation's emitted
// population and structured continuation. No historical controller changes.
func (c *ucSession) observe(id string, o ucOutcome) (ucReceipt, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	e := c.open[id]
	if e == nil || e.received.IsZero() || !o.At.After(e.received) || o.At.Sub(e.at) > ucTTL || len(o.Source) == 0 || len(o.Source) > 128 || len(o.Raw) == 0 || len(o.Raw) > ucMaxBytes || len(o.Frames) == 0 || len(o.Frames) > 12 || len(c.used) >= ucMaxCommitted {
		return ucReceipt{}, errors.New("no matching observed credit witness")
	}
	for _, frame := range o.Frames {
		if len(frame) == 0 || len(frame) > 64 {
			return ucReceipt{}, errors.New("invalid outcome population")
		}
	}
	c.r.mu.Lock()
	defer c.r.mu.Unlock()
	if c.r.seq != e.seq {
		return ucReceipt{}, errors.New("experimental Brain revision changed during episode")
	}
	if err := c.r.ensureWritableLocked(); err != nil {
		return ucReceipt{}, err
	}
	sum := sha256.Sum256(o.Raw)
	h := hex.EncodeToString(sum[:])
	// The initiating cue is retained as context, not taught as a cue→chosen
	// route action. Replaying every chosen route regardless of its outcome
	// would reinforce behavior by frequency alone.
	trace := [][]k.NodeID{slices.Clone(e.pop)}
	context := append(k.ClonePopulationFrames(e.cue.Context), k.ClonePopulationFrames(e.cue.Stimulus)...)
	trace = append(trace, k.ClonePopulationFrames(o.Frames)...)
	x := learning.Experience{NeuralSequence: trace, NeuralContext: context, NeuralData: append(k.ClonePopulationFrames(e.cue.Data), k.ClonePopulationFrames(e.frames)...), Source: o.Source, Modality: "observed-transition", Reliability: 1, EpisodeID: id, ExperienceID: "uc:" + id, IndependenceGroup: id, CausalGroup: id, CausalLink: fmt.Sprintf("uc:%v:%s", e.relations, h)}
	in, err := freezeExperience(x)
	if err != nil {
		return ucReceipt{}, err
	}
	if err = c.r.validateExperienceLocked(in); err != nil {
		return ucReceipt{}, err
	}
	err = c.r.runJournalCommandLocked(LoggedEvent{Type: EventTypeLearn, Timestamp: o.At, Experience: &in}, func() error {
		c.r.learning.LearnExperienceWithDynamics(in, o.At, c.r.surfaceEncoding, c.r.dynamicsEncoding)
		c.r.seq++
		return nil
	})
	if err != nil {
		return ucReceipt{}, err
	}
	b := ucReceipt{Revision: c.r.seq, Relations: slices.Clone(e.relations), Payload: slices.Clone(e.payload), Raw: slices.Clone(o.Raw), Context: e.cue.Clone(), Output: k.ClonePopulationFrames(o.Frames), Source: o.Source, Emitted: e.at, Consumed: e.received, Observed: o.At, SHA: h}
	c.used[id] = b
	delete(c.open, id)
	b.Raw = slices.Clone(b.Raw)
	b.Payload = slices.Clone(b.Payload)
	b.Relations = slices.Clone(b.Relations)
	b.Context = b.Context.Clone()
	b.Output = k.ClonePopulationFrames(b.Output)
	return b, nil
}

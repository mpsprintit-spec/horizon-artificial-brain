//go:build horizon_block_experiment

package runtime

import (
	"encoding/binary"
	"fmt"
	"slices"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// BlockEffector is a mechanical binding, not a learned choice. The caller
// supplies receptor/effector wiring at setup, never a suggested action to Step.
type BlockEffector struct {
	Nodes []k.NodeID
	Op    string
	Delta int
}
type BlockBitPort [8][2]k.NodeID
type BlockSourcePort struct {
	Source, Origin string
	Nodes          []k.NodeID
}
type BlockCircuit struct {
	store     *InfoBlocks
	brain     *BrainRuntime
	bits      BlockBitPort
	effectors []BlockEffector
	sources   []BlockSourcePort
	maxRead   int
}
type BlockCursor struct {
	View     BlockRef
	Position int
	Closed   bool
}
type BlockHop struct {
	Trigger   []k.NodeID
	Payload   TypedInformation
	Native    *k.PredictionAssessment
	Operation string
	readReady bool // Issued only after a native read within this local session.
}

func NewBlockCircuit(r *BrainRuntime, s *InfoBlocks, b BlockBitPort, effects []BlockEffector, sources []BlockSourcePort, maxRead int) (*BlockCircuit, error) {
	if r == nil || s == nil || maxRead <= 0 || maxRead > MaxContinuationInputFrames-10 {
		return nil, errBlockRange
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	known := func(id k.NodeID) bool { return id > 0 && r.brain.Registry.GetByID(id) != nil }
	ids := map[k.NodeID]bool{}
	for _, two := range b {
		for _, id := range two {
			if !known(id) || ids[id] {
				return nil, errBlockRange
			}
			ids[id] = true
		}
	}
	effects = slices.Clone(effects)
	sources = slices.Clone(sources)
	check := func(nodes []k.NodeID) ([]k.NodeID, error) {
		if len(nodes) == 0 || len(nodes) > MaxContinuationMembers {
			return nil, errBlockRange
		}
		nodes = slices.Clone(nodes)
		slices.Sort(nodes)
		for _, n := range nodes {
			if !known(n) || ids[n] {
				return nil, errBlockRange
			}
			ids[n] = true
		}
		return nodes, nil
	}
	for i := range effects {
		e := &effects[i]
		switch e.Op {
		case "read", "stop":
			if e.Delta != 0 {
				return nil, errBlockRange
			}
		case "move":
			if e.Delta == 0 {
				return nil, errBlockRange
			}
		default:
			return nil, errBlockRange
		}
		var err error
		e.Nodes, err = check(e.Nodes)
		if err != nil {
			return nil, err
		}
	}
	for i := range sources {
		for j := 0; j < i; j++ {
			if sources[j].Source == sources[i].Source && sources[j].Origin == sources[i].Origin {
				return nil, errBlockRange
			}
		}
		var err error
		sources[i].Nodes, err = check(sources[i].Nodes)
		if err != nil {
			return nil, err
		}
	}
	return &BlockCircuit{store: s, brain: r, bits: b, effectors: effects, sources: sources, maxRead: maxRead}, nil
}

// A byte has a distinct population made of one member per binary receptor
// pair. Frame order preserves byte order. No classifier is involved.
func (c *BlockCircuit) dataFrames(p []byte) [][]k.NodeID {
	out := make([][]k.NodeID, len(p))
	for i, v := range p {
		out[i] = make([]k.NodeID, 8)
		for b, pair := range c.bits {
			out[i][b] = pair[(v>>b)&1]
		}
	}
	return out
}

// Prepare a payload for the current learned population. Reference transport
// is opaque unless the native effector has explicitly performed a read.
func (c *BlockCircuit) seed(h BlockHop, cur BlockCursor, actual []byte) (*k.ObservationTrace, error) {
	trace := &k.ObservationTrace{Stimulus: [][]k.NodeID{h.Trigger}}
	d, err := c.store.Descriptor(cur.View.ID)
	if err != nil {
		return nil, err
	}
	for _, s := range c.sources {
		if d.Meta.Source == s.Source && d.Meta.Origin == s.Origin {
			trace.Context = [][]k.NodeID{s.Nodes}
			break
		}
	}
	if h.Payload.Kind == "f64" {
		var b [8]byte
		binary.LittleEndian.PutUint64(b[:], h.Payload.NumberBits)
		trace.Data = c.dataFrames(b[:])
	}
	if actual != nil {
		trace.Data = c.dataFrames(actual)
	}
	return trace, nil
}
func (c *BlockCircuit) Begin(root BlockID, cue []k.NodeID, scalar *float64) (BlockCursor, BlockHop, error) {
	d, err := c.store.Descriptor(root)
	if err != nil {
		return BlockCursor{}, BlockHop{}, err
	}
	if err = validateContinuationSeed(&k.ObservationTrace{Stimulus: [][]k.NodeID{cue}}, 1); err != nil {
		return BlockCursor{}, BlockHop{}, err
	}
	ref := BlockRef{ID: root, Length: d.Size}
	p := ReferenceInformation(ref)
	if scalar != nil {
		p = NumberInformation(*scalar)
	}
	return BlockCursor{View: ref}, BlockHop{Trigger: slices.Clone(cue), Payload: p}, nil
}

// Run samples a native successor at each step. A supported effector may read
// or move this cursor; an ordinary native continuation forwards the payload.
// No default scan, no guessed action, no engine-selected network or target.
// The read byte frames are hypothetical context for decision, not episodes
// presented as a new sensor acquisition. This is a detached experiment API.
func (c *BlockCircuit) Run(cur BlockCursor, start BlockHop, limit int, at time.Time) ([]BlockHop, BlockCursor, error) {
	if cur.Closed || limit <= 0 || limit > MaxContinuationSteps {
		return nil, cur, errBlockRange
	}
	if cur.Position < 0 || cur.Position >= cur.View.Length || cur.View.Offset != 0 || start.Payload.Kind != "block" && start.Payload.Kind != "f64" {
		return nil, cur, errBlockRange
	}
	d, err := c.store.Descriptor(cur.View.ID)
	if err != nil {
		return nil, cur, err
	}
	if cur.View.Length != d.Size || start.Payload.Kind == "block" && (start.Payload.Ref.ID != cur.View.ID || start.Payload.Ref.Offset < 0 || start.Payload.Ref.Length <= 0 || start.Payload.Ref.Offset > d.Size || start.Payload.Ref.Length > d.Size-start.Payload.Ref.Offset) {
		return nil, cur, errBlockRange
	}
	r := c.brain
	r.mu.Lock()
	defer r.mu.Unlock()
	if err := r.ensureWritableLocked(); err != nil {
		return nil, cur, err
	}
	if at.IsZero() {
		at = r.nowLocked()
	}
	h := start
	var data []byte
	if h.readReady && h.Payload.Kind == "block" {
		if h.Payload.Ref.Length > c.maxRead {
			return nil, cur, errBlockRange
		}
		data, err = c.store.resolve(h.Payload.Ref)
		if err != nil {
			return nil, cur, err
		}
	}
	out := make([]BlockHop, 0, limit)
	for i := 0; i < limit; i++ {
		prefix, err := c.seed(h, cur, data)
		if err != nil {
			return out, cur, err
		}
		if err = validateContinuationSeed(prefix, 1); err != nil {
			return out, cur, err
		}
		if err = prefix.Validate(func(id k.NodeID) bool { return r.brain.Registry.GetByID(id) != nil }); err != nil {
			return out, cur, err
		}
		a := r.activation.PreviewLearnedPopulation(prefix, at)
		if len(a.NodeIDs) == 0 || a.Confidence <= ContinuationConfidenceGate {
			break
		}
		h = BlockHop{Trigger: slices.Clone(a.NodeIDs), Payload: h.Payload, Native: a.Clone(), readReady: h.readReady}
		key := slices.Clone(a.NodeIDs)
		slices.Sort(key)
		for _, e := range c.effectors {
			if !slices.Equal(key, e.Nodes) {
				continue
			}
			h.Operation = e.Op
			switch e.Op {
			case "stop":
				cur.Closed = true
			case "move":
				if e.Delta < -cur.Position || e.Delta >= cur.View.Length-cur.Position {
					return out, cur, fmt.Errorf("native move outside view: %w", errBlockRange)
				}
				cur.Position += e.Delta
			case "read":
				view := BlockRef{ID: cur.View.ID, Offset: cur.Position, Length: min(c.maxRead, cur.View.Length-cur.Position)}
				data, err = c.store.resolve(view)
				if err != nil {
					return out, cur, err
				}
				h.Payload = ReferenceInformation(view)
				h.readReady = true
			}
			break
		}
		out = append(out, h)
		if cur.Closed {
			break
		}
	}
	return out, cur, nil
}

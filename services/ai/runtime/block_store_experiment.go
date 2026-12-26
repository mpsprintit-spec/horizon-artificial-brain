//go:build horizon_block_experiment

package runtime

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"math"
	"slices"
	"sync"
	"time"
)

var (
	errBlockMissing = errors.New("information block unavailable")
	errBlockBudget  = errors.New("information block byte budget exhausted")
	errBlockRange   = errors.New("invalid block or range")
)

// BlockAxis describes one axis of the digital layout. Strides and offsets
// refer to native bytes; planes permit packed RGB, planar video, or PCM.
// Store semantics are opaque and never require transforming the digital data.
type BlockAxis struct {
	Name          string
	Count, Stride int
}
type BlockPlane struct {
	Name                string
	Offset, SampleBytes int
	Axes                []BlockAxis
}
type BlockMeta struct {
	Source, Format                                   string
	Origin                                           string // observation, virtual, recall, imagination, inference
	Sequence                                         uint64
	Captured                                         time.Time
	SamplePeriodNumeratorNS, SamplePeriodDenominator int64
	Planes                                           []BlockPlane
	Parents                                          []BlockID
}
type BlockID [32]byte
type BlockRef struct {
	ID             BlockID
	Offset, Length int
}
type BlockDescriptor struct {
	ID   BlockID
	Size int
	Meta BlockMeta
}
type storedInfoBlock struct {
	desc  BlockDescriptor
	bytes []byte
}

// Experimental bounded memory. No implicit eviction, no journaling yet.
// The store and its handle namespace belong to one experimental session.
type InfoBlocks struct {
	mu            sync.RWMutex
	entries       map[BlockID]storedInfoBlock
	budget, bytes int
}

func NewInfoBlocks(maxBytes int) *InfoBlocks {
	return &InfoBlocks{entries: map[BlockID]storedInfoBlock{}, budget: maxBytes}
}
func copyBlockMeta(m BlockMeta) BlockMeta {
	m.Planes = slices.Clone(m.Planes)
	for i := range m.Planes {
		m.Planes[i].Axes = slices.Clone(m.Planes[i].Axes)
	}
	m.Parents = slices.Clone(m.Parents)
	return m
}
func (s *InfoBlocks) Admit(meta BlockMeta, raw []byte) (BlockDescriptor, error) {
	if len(raw) == 0 || meta.Source == "" || meta.Format == "" || meta.Captured.IsZero() || len(meta.Planes) == 0 || len(meta.Planes) > 64 || meta.SamplePeriodNumeratorNS < 0 || meta.SamplePeriodDenominator < 0 || ((meta.SamplePeriodNumeratorNS == 0) != (meta.SamplePeriodDenominator == 0)) {
		return BlockDescriptor{}, errBlockRange
	}
	switch meta.Origin {
	case "observation", "virtual", "recall", "imagination", "inference":
	default:
		return BlockDescriptor{}, errBlockRange
	}
	if len(meta.Source) > 256 || len(meta.Format) > 256 || len(meta.Parents) > 64 {
		return BlockDescriptor{}, errBlockRange
	}
	for _, p := range meta.Planes {
		if p.Name == "" || len(p.Name) > 128 || p.SampleBytes <= 0 || p.Offset < 0 || p.Offset > len(raw) || p.SampleBytes > len(raw)-p.Offset || len(p.Axes) > 8 {
			return BlockDescriptor{}, errBlockRange
		}
		available := len(raw) - p.Offset - p.SampleBytes
		seen := map[string]bool{}
		for _, a := range p.Axes {
			if a.Name == "" || len(a.Name) > 128 || seen[a.Name] || a.Count <= 0 || a.Stride <= 0 || a.Count-1 > available/a.Stride {
				return BlockDescriptor{}, errBlockRange
			}
			seen[a.Name] = true
			available -= (a.Count - 1) * a.Stride
		}
	}
	meta.Captured = meta.Captured.UTC()
	meta = copyBlockMeta(meta)
	enc, err := json.Marshal(meta)
	if err != nil {
		return BlockDescriptor{}, err
	}
	raw = slices.Clone(raw)
	h := sha256.New()
	h.Write(enc)
	h.Write([]byte{0})
	h.Write(raw)
	var id BlockID
	copy(id[:], h.Sum(nil))
	s.mu.Lock()
	defer s.mu.Unlock()
	if old, ok := s.entries[id]; ok {
		d := old.desc
		d.Meta = copyBlockMeta(d.Meta)
		return d, nil
	}
	if len(raw) > s.budget-s.bytes {
		return BlockDescriptor{}, errBlockBudget
	}
	d := BlockDescriptor{ID: id, Size: len(raw), Meta: meta}
	s.entries[id] = storedInfoBlock{d, raw}
	s.bytes += len(raw)
	d.Meta = copyBlockMeta(d.Meta)
	return d, nil
}
func (s *InfoBlocks) Descriptor(id BlockID) (BlockDescriptor, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	e, ok := s.entries[id]
	if !ok {
		return BlockDescriptor{}, errBlockMissing
	}
	d := e.desc
	d.Meta = copyBlockMeta(d.Meta)
	return d, nil
}
func (s *InfoBlocks) resolve(ref BlockRef) ([]byte, error) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	e, ok := s.entries[ref.ID]
	if !ok {
		return nil, errBlockMissing
	}
	if ref.Offset < 0 || ref.Length <= 0 || ref.Offset > len(e.bytes) || ref.Length > len(e.bytes)-ref.Offset {
		return nil, errBlockRange
	}
	return slices.Clone(e.bytes[ref.Offset : ref.Offset+ref.Length]), nil
}

// TypedInformation is independent of trigger population. A number or view
// is transported unchanged; the engine does not attach a semantic recipient.
type TypedInformation struct {
	Kind       string
	NumberBits uint64
	Ref        BlockRef
}

func NumberInformation(v float64) TypedInformation {
	return TypedInformation{Kind: "f64", NumberBits: math.Float64bits(v)}
}
func ReferenceInformation(r BlockRef) TypedInformation {
	return TypedInformation{Kind: "block", Ref: r}
}
func (p TypedInformation) Number() (float64, bool) {
	return math.Float64frombits(p.NumberBits), p.Kind == "f64"
}

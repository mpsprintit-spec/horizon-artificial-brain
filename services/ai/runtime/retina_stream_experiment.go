//go:build horizon_block_experiment && horizon_retina_stream

package runtime

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"slices"
	"sync"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

var errRetina = errors.New("unsupported or expired retina stream reference")

type RetinaSensor struct {
	ID, Format                         string
	Width, Height, Channels, TileBytes int
}
type RetinaRef struct {
	Sensor               int
	Version              uint64
	Capture              time.Time
	Tile, Offset, Length int
	Kind                 string
	Full                 bool
}
type RetinaStats struct {
	Frames, Full, Sparse, Idle, ScannedBytes, ThresholdOps, Enqueued, Coalesced, Delivered, Heartbeat uint64
	HighWater, Pending                                                                                int
}
type retinalField struct {
	meta                    RetinaSensor
	current, previous       []byte
	dirty, notify           []uint8
	noise                   []uint16
	phase                   []uint16
	version                 uint64
	at, previousAt          time.Time
	scan, periodic, pending int
	full, heartbeat         bool
}

// Two generations per physically registered input. Per-tile flags form a
// coalescing ready set, never a growing queue. No sample identity in Brain's
// durable event index. Caller controls pump rate. Capture and dispatch clocks
// are distinct; we keep capture timestamp with the window.
type RetinaStream struct {
	mu              sync.Mutex
	fields          []retinalField
	next            int
	fullPct         int
	denseDescriptor bool
	adaptive        bool
	stats           RetinaStats
}

func NewRetinaStream(sensors []RetinaSensor, densePercent int, adaptive bool) (*RetinaStream, error) {
	if len(sensors) == 0 || len(sensors) > 32 || densePercent < 1 || densePercent > 100 {
		return nil, errRetina
	}
	s := &RetinaStream{fields: make([]retinalField, len(sensors)), fullPct: densePercent, adaptive: adaptive}
	var budget int
	for i, m := range sensors {
		if m.ID == "" || m.Width < 1 || m.Height < 1 || m.Width > 8192 || m.Height > 8192 || m.Channels < 1 || m.Channels > 16 || m.TileBytes < 1 || m.TileBytes > 4096 {
			return nil, errRetina
		}
		for j := 0; j < i; j++ {
			if sensors[j].ID == m.ID {
				return nil, errRetina
			}
		}
		width := 1
		switch m.Format {
		case "u8":
		case "f64le":
			width = 8
			if m.TileBytes%8 != 0 {
				return nil, errRetina
			}
		default:
			return nil, errRetina
		}
		n := m.Width * m.Height * m.Channels * width
		if n > 32<<20 || n > 128<<20-budget {
			return nil, errRetina
		}
		budget += n
		T := (n + m.TileBytes - 1) / m.TileBytes
		s.fields[i] = retinalField{meta: m, current: make([]byte, n), previous: make([]byte, n), dirty: make([]uint8, T), notify: make([]uint8, T), noise: make([]uint16, T), phase: make([]uint16, T)}
	}
	return s, nil
}
func (s *RetinaStream) CapacityBytes() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, f := range s.fields {
		n += cap(f.current) + cap(f.previous) + cap(f.dirty) + cap(f.notify) + 2*cap(f.noise) + 2*cap(f.phase)
	}
	return n
}
func (s *RetinaStream) Stats() RetinaStats { s.mu.Lock(); defer s.mu.Unlock(); return s.stats }

// Publish receives exactly one complete native frame. Versions provided by
// the trusted capture interface allow gaps to be detected (no replay of old raw).
func (s *RetinaStream) Publish(which int, version uint64, raw []byte, at time.Time) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if which < 0 || which >= len(s.fields) || version == 0 || at.IsZero() {
		return errRetina
	}
	f := &s.fields[which]
	if len(raw) != len(f.current) || version <= f.version || !f.at.IsZero() && !at.After(f.at) {
		return errRetina
	}
	contiguous := f.version != 0 && version == f.version+1
	s.stats.Frames++
	s.stats.Coalesced += uint64(f.pending)
	s.stats.Pending -= f.pending
	f.pending = 0
	f.current, f.previous = f.previous, f.current
	copy(f.current, raw)
	f.previousAt = f.at
	if !contiguous {
		f.previousAt = time.Time{}
	}
	f.version, f.at = version, at
	clear(f.dirty)
	clear(f.notify)
	f.heartbeat = false
	tilesChanged := 0
	n := len(raw)
	if !contiguous {
		for i := range f.dirty {
			f.dirty[i] = 1
		}
		tilesChanged = len(f.dirty)
	} else {
		for t := range f.dirty {
			start := t * f.meta.TileBytes
			end := min(start+f.meta.TileBytes, n)
			s.stats.ScannedBytes += uint64(end - start) // logical upper bound for byte-equality work
			if !bytes.Equal(f.current[start:end], f.previous[start:end]) {
				tilesChanged++
				f.dirty[t] = 1
			}
		}
	}
	f.full = tilesChanged*100 >= s.fullPct*len(f.dirty)
	if f.full {
		s.stats.Full++
		if s.denseDescriptor {
			f.notify[f.scan] = 1
		} else {
			for t := range f.notify {
				f.notify[t] = 1
			}
		}
	} else {
		if tilesChanged == 0 {
			s.stats.Idle++
		} else {
			s.stats.Sparse++
		}
		for t, x := range f.dirty {
			if x == 0 {
				if s.adaptive {
					f.noise[t] = 7 * f.noise[t] / 8
				}
				continue
			}
			start := t * f.meta.TileBytes
			end := min(start+f.meta.TileBytes, n)
			if f.meta.Format != "u8" || !s.adaptive {
				f.notify[t] = 1
				continue
			}
			mv, total := 0, 0
			for i := start; i < end; i++ {
				v := int(f.current[i]) - int(f.previous[i])
				if v < 0 {
					v = -v
				}
				total += v
				mv = max(v, mv)
			}
			s.stats.ThresholdOps += uint64(end - start)
			cut := max(2, min(16, 2+int(f.noise[t])/8))
			if mv >= cut {
				f.notify[t] = 1
			}
			avg := total * 8 / (end - start)
			f.noise[t] = uint16((int(f.noise[t])*7 + avg) / 8)
		}
		// A deterministic, content-independent rotating pass. Static and
		// sub-threshold content can enter Brain without a query. This emits one
		// tile per sparse/idle frame in addition to notifications, not a learned
		// search. When a busy producer coalesces work, coverage is not guaranteed.
		f.notify[f.periodic] = 1
		f.periodic = (f.periodic + 1) % len(f.notify)
		f.heartbeat = true
		s.stats.Heartbeat++
	}
	for _, v := range f.notify {
		f.pending += int(v)
	}
	s.stats.Enqueued += uint64(f.pending)
	s.stats.Pending += f.pending
	s.stats.HighWater = max(s.stats.HighWater, s.stats.Pending)
	return nil
}

// Pop copies one published head into caller-owned bounded scratch. It never
// chooses semantic relevance or reads a caller-provided address.
func (s *RetinaStream) Pop(dst []byte) (RetinaRef, bool, error) {
	return s.pop(dst, 0, nil)
}
func (s *RetinaStream) pop(dst []byte, maxWindow int, derived *[5]byte) (RetinaRef, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := 0; i < len(s.fields); i++ {
		u := (s.next + i) % len(s.fields)
		f := &s.fields[u]
		if f.pending == 0 {
			continue
		}
		for f.notify[f.scan] == 0 {
			f.scan = (f.scan + 1) % len(f.notify)
		}
		b := f.scan
		start := b * f.meta.TileBytes
		n := min(f.meta.TileBytes, len(f.current)-start)
		if f.meta.Format == "u8" && maxWindow > 0 {
			step := min(n, maxWindow)
			begin := int(f.phase[b])
			if begin >= n {
				begin = 0
			}
			start += begin
			n = min(step, n-begin)
			if len(dst) < n {
				return RetinaRef{}, false, errRetina
			}
			f.phase[b] = uint16(begin + n)
		}
		if len(dst) < n {
			return RetinaRef{}, false, errRetina
		}
		copy(dst, f.current[start:start+n])
		if derived != nil && f.meta.Format == "u8" {
			*derived = [5]byte{}
			if !f.previousAt.IsZero() {
				derived[0] = 1
				binary.LittleEndian.PutUint16(derived[1:3], uint16(retinaFilterAt(f, start, true)))
			}
			binary.LittleEndian.PutUint16(derived[3:5], uint16(retinaFilterAt(f, start, false)))
		}
		f.notify[b] = 0
		f.scan = (b + 1) % len(f.notify)
		f.pending--
		s.stats.Pending--
		s.stats.Delivered++
		s.next = (u + 1) % len(s.fields)
		return RetinaRef{u, f.version, f.at, b, start, n, f.meta.Format, f.full}, true, nil
	}
	return RetinaRef{}, false, nil
}
func (s *RetinaStream) Read(ref RetinaRef, offset int, dst []byte) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if ref.Sensor < 0 || ref.Sensor >= len(s.fields) || offset < 0 {
		return errRetina
	}
	f := &s.fields[ref.Sensor]
	v := f.current
	if ref.Version != f.version || !ref.Capture.Equal(f.at) {
		contiguous := f.version > 1 && ref.Version == f.version-1 && ref.Capture.Equal(f.previousAt) && !f.previousAt.IsZero()
		if !contiguous {
			return errRetina
		}
		v = f.previous
	}
	if offset > len(v) || len(dst) > len(v)-offset {
		return errRetina
	}
	copy(dst, v[offset:offset+len(dst)])
	return nil
}

// Direct native afferent. For normalized f64 only, an exact match may
// re-excite an existing generic numeric population. No new populations are
// created and no recognized object, handoff group or network is prescribed.
// Other inputs preserve byte order on the existing precise bit port.
type RetinaAfferent struct {
	brain   *BrainRuntime
	bits    BlockBitPort
	sources [][]k.NodeID
	fixed   []byte
}

func NewRetinaAfferent(r *BrainRuntime, bits BlockBitPort, sources [][]k.NodeID, maxTile int) (*RetinaAfferent, error) {
	if r == nil || r.brain == nil || maxTile < 1 || maxTile > 4096 {
		return nil, errRetina
	}
	seen := map[k.NodeID]bool{}
	for _, pair := range bits {
		for _, id := range pair {
			if id <= 0 || seen[id] || r.brain.Registry.GetByID(id) == nil {
				return nil, errRetina
			}
			seen[id] = true
		}
	}
	for _, f := range sources {
		for _, id := range f {
			if id <= 0 || seen[id] || r.brain.Registry.GetByID(id) == nil {
				return nil, errRetina
			}
			seen[id] = true
		}
	}
	return &RetinaAfferent{r, bits, k.ClonePopulationFrames(sources), make([]byte, maxTile)}, nil
}
func (a *RetinaAfferent) prefix(ref RetinaRef, raw []byte) (*k.ObservationTrace, bool) {
	prefix := &k.ObservationTrace{}
	if ref.Sensor < len(a.sources) && len(a.sources[ref.Sensor]) != 0 {
		prefix.Data = [][]k.NodeID{a.sources[ref.Sensor]}
	}
	var tags [21]byte
	binary.LittleEndian.PutUint32(tags[:4], uint32(ref.Offset))
	binary.LittleEndian.PutUint64(tags[4:12], ref.Version)
	binary.LittleEndian.PutUint64(tags[12:20], uint64(ref.Capture.UnixNano()))
	if ref.Full {
		tags[20] = 1
	}
	for _, v := range tags {
		f := make([]k.NodeID, 8)
		for b, pair := range a.bits {
			f[b] = pair[(v>>b)&1]
		}
		prefix.Data = append(prefix.Data, f)
	}
	if ref.Kind == "f64le" && len(raw)%8 == 0 {
		var found []k.NodeID
		for _, p := range a.brain.brain.ProjectionPopulations {
			if p.Scope != nil || p.Domain != "" || len(p.Prototype)*8 != len(raw) {
				continue
			}
			same := true
			for i, v := range p.Prototype {
				x := math.Float64frombits(binary.LittleEndian.Uint64(raw[i*8:]))
				if x != v || math.IsNaN(x) {
					same = false
					break
				}
			}
			if same {
				nodes := make([]k.NodeID, len(p.Units))
				for i, u := range p.Units {
					nodes[i] = u.NodeID
				}
				if found != nil {
					found = nil
					break
				}
				found = nodes
			}
		}
		if found != nil {
			prefix.Stimulus = [][]k.NodeID{found}
			return prefix, true
		}
	}
	// Bound neural broadcast window; transport does not delete the rest.
	// Each byte is represented exactly on fixed bit pairs. This experimental
	// inlet has no native coordinate/time binding beyond the typed reference.
	n := min(len(raw), 8)
	prefix.Stimulus = make([][]k.NodeID, n)
	for i, v := range raw[:n] {
		prefix.Stimulus[i] = make([]k.NodeID, 8)
		for b, p := range a.bits {
			prefix.Stimulus[i][b] = p[(v>>b)&1]
		}
	}
	return prefix, false
}

// Pump is intentionally single-consumer; locks serialize the native runtime.
// This volatile inlet is opt-in on detached experiments (no production WAL).
func (a *RetinaAfferent) Pump(s *RetinaStream, dispatch time.Time, episode string) (RetinaRef, CognitiveOutput, bool, bool, error) {
	r := a.brain
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.eventLog != nil {
		return RetinaRef{}, CognitiveOutput{}, false, false, errRetina
	}
	if err := r.ensureWritableLocked(); err != nil {
		return RetinaRef{}, CognitiveOutput{}, false, false, err
	}
	var derived [5]byte
	ref, ok, err := s.pop(a.fixed, 8, &derived)
	if err != nil || !ok {
		return ref, CognitiveOutput{}, false, false, err
	}
	p, match := a.prefix(ref, a.fixed[:ref.Length])
	// Two additional signed channels in a fixed order. Only the first site
	// of this scheduled window is pushed on these ports, all values remain
	// readable by the structural Filter operation on the fresh generation.
	if ref.Kind == "u8" {
		for _, v := range derived {
			bits := make([]k.NodeID, 8)
			for b, pair := range a.bits {
				bits[b] = pair[(v>>b)&1]
			}
			p.Data = append(p.Data, bits)
		}
	}
	o, err := r.cognitiveProcessWithPersistenceLocked(Event{EpisodeID: episode, Timestamp: dispatch, Cycles: 1, NeuralTrace: p}, false)
	return ref, o, match, true, err
}

// Cognition may decide to inspect the typed window. The afferent only
// dispatches a preexisting learned READ effector, not the view's semantics.
// A missing forecast has no fallback to a hidden address.
func (a *RetinaAfferent) PullAfterForecast(s *RetinaStream, ref RetinaRef, forecast *k.PredictionAssessment, read []k.NodeID, dst []byte) (bool, error) {
	if forecast == nil || forecast.Confidence <= ContinuationConfidenceGate || len(read) == 0 {
		return false, nil
	}
	x, y := slices.Clone(forecast.NodeIDs), slices.Clone(read)
	slices.Sort(x)
	slices.Sort(y)
	if !slices.Equal(x, y) {
		return false, nil
	}
	if len(dst) > ref.Length {
		return false, errRetina
	}
	return true, s.Read(ref, ref.Offset, dst)
}

// Filter returns exact signed current-minus-previous (temporal) or
// centre-minus-neighbours (spatial) values without new receptor state.
// Offset and element count describe a source window, no external semantics.
func (s *RetinaStream) Filter(ref RetinaRef, offset int, temporal bool, dst []int16) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if ref.Sensor < 0 || ref.Sensor >= len(s.fields) || offset < 0 {
		return errRetina
	}
	f := &s.fields[ref.Sensor]
	if ref.Version != f.version || !ref.Capture.Equal(f.at) || f.meta.Format != "u8" || offset > len(f.current) || len(dst) > len(f.current)-offset {
		return errRetina
	}
	if temporal && f.previousAt.IsZero() {
		return errRetina
	}
	for j := range dst {
		dst[j] = retinaFilterAt(f, offset+j, temporal)
	}
	return nil
}
func retinaFilterAt(f *retinalField, i int, temporal bool) int16 {
	if temporal {
		return int16(f.current[i]) - int16(f.previous[i])
	}
	w, h, c := f.meta.Width, f.meta.Height, f.meta.Channels
	x, y := (i/c)%w, (i/c)/w
	l, r, t, b := i, i, i, i
	if x > 0 {
		l -= c
	}
	if x < w-1 {
		r += c
	}
	if y > 0 {
		t -= c * w
	}
	if y < h-1 {
		b += c * w
	}
	return 4*int16(f.current[i]) - int16(f.current[l]) - int16(f.current[r]) - int16(f.current[t]) - int16(f.current[b])
}

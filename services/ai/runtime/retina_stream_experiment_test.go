//go:build horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"encoding/binary"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"os"
	"path/filepath"
	gort "runtime"
	"slices"
	"testing"
	"time"
)

func prepRetina(t *testing.T, count int, maxTile int) (*BrainRuntime, *RetinaAfferent) {
	cp := os.Getenv("RETSTREAM_PARENT")
	data, e := os.ReadFile(cp)
	s1Check(t, e)
	if s1Digest(data) != "49368c4beccb104ed003e4467ba34d9dd8f4ab87140cac3e75046bcb8539c1ac" {
		t.Fatal("wrong detached 82325 parent")
	}
	r := l1Load(t, cp)
	var b BlockBitPort
	for i := range b {
		for j := range b[i] {
			name := "experiment-block-port:bit" + string(rune('0'+i)) + "-" + string(rune('0'+j))
			n := r.brain.Registry.Get(name)
			if n == nil {
				t.Fatal("missing fixed input", name)
			}
			b[i][j] = n.ID
		}
	}
	sources := [][]k.NodeID{}
	for _, name := range []string{"new-camera-receptor", "new-microphone-receptor"}[:count] {
		n := r.brain.Registry.Get("experiment-block-port:" + name)
		if n == nil {
			t.Fatal("missing source")
		}
		sources = append(sources, []k.NodeID{n.ID})
	}
	a, e := NewRetinaAfferent(r, b, sources, maxTile)
	s1Check(t, e)
	return r, a
}
func TestRetinaContinuous(t *testing.T) {
	r, a := prepRetina(t, 2, 32)
	s, e := NewRetinaStream([]RetinaSensor{{"camera", "u8", 32, 16, 3, 32}, {"contact-mic", "u8", 128, 1, 1, 16}}, 30, true)
	s1Check(t, e)
	frame, other := make([]byte, 32*16*3), make([]byte, 128)
	readback := make([]byte, len(frame))
	for i := range frame {
		frame[i] = 111
	}
	for i := range other {
		other[i] = 67
	}
	const n = 240
	times := make([]float64, 0, n*2)
	now := s1Base.Add(11 * time.Second)
	capacity := s.CapacityBytes()
	nodes := len(r.brain.Registry.Nodes())
	b0 := len(r.processedEvents)
	count := func() int {
		n := 0
		for _, p := range r.brain.Registry.Nodes() {
			for _, e := range p.Synapses {
				n += len(e)
			}
		}
		return n
	}
	oldEdges := count()
	gort.GC()
	var mem0, memM, mem1 gort.MemStats
	gort.ReadMemStats(&mem0)
	var peak uint64 = mem0.HeapAlloc
	match, read, wrongRead := 0, 0, 0
	for i := 1; i <= n; i++ {
		// Four balanced regimes: stable (including subthreshold), local,
		// global flash, and simulated independent noisy audio.
		shift := i % 60
		if shift == 12 {
			frame[130]++
		}
		if 20 <= shift && shift < 35 {
			frame[(i*23)%len(frame)] ^= 123
		}
		if 40 <= shift && shift < 45 {
			for j := range frame {
				frame[j] = byte(18 + 180*(i%2))
			}
		}
		if i%3 == 0 {
			other[(i*7)%len(other)] ^= 1
		}
		st := time.Now()
		at := now.Add(time.Duration(i) * time.Second / 30)
		s1Check(t, s.Publish(0, uint64(i), frame, at))
		s1Check(t, s.Publish(1, uint64(i), other, at))
		for j := 0; j < 2; j++ {
			ref, o, matched, ok, err := a.Pump(s, at, "retina-continuous")
			s1Check(t, err)
			if !ok || ref.Sensor != j || ref.Version != uint64(i) || !ref.Capture.Equal(at) {
				t.Fatal("non-fair fresh dispatch", i, j, ref)
			}
			if matched {
				match++
			}
			if len(o.Activations) == 0 {
				t.Fatal("no neural activity")
			}
			readID := r.brain.Registry.Get("experiment-block-port:read").ID
			var b [1]byte
			used, e := a.PullAfterForecast(s, ref, o.PredictionAssessment, []k.NodeID{readID}, b[:])
			s1Check(t, e)
			if used {
				read++
				expect := frame[ref.Offset]
				if j == 1 {
					expect = other[ref.Offset]
				}
				if b[0] != expect {
					wrongRead++
				}
			}
			times = append(times, float64(time.Since(st).Microseconds())/1000)
		}
		if i%16 == 0 {
			gort.ReadMemStats(&memM)
			peak = max(peak, memM.HeapAlloc)
		}
	}
	ref := RetinaRef{Sensor: 0, Version: n, Capture: now.Add(time.Duration(n) * time.Second / 30)}
	s1Check(t, s.Read(ref, 0, readback))
	if !bytes.Equal(frame, readback) || s.CapacityBytes() != capacity || len(r.processedEvents) != b0 || len(r.brain.Registry.Nodes()) != nodes || oldEdges != count() || wrongRead != 0 {
		t.Fatal("live input grew, lost data, or mutated roster")
	}
	gort.GC()
	gort.ReadMemStats(&mem1)
	slices.Sort(times)
	q := func(p float64) float64 { return times[int(math.Ceil(float64(len(times))*p))-1] }
	t.Logf("two virtual sensors cadence=30Hz (simulated) frame deliveries=%d nodes=%d->%d edges=%d->%d frame_store=%d bytes allocations_total=%d heap_before_after_gc=%d/%d peak_sample_heap=%d activation dispatch latency ms p50/p95/p99=%.3f/%.3f/%.3f matches=%d pulls=%d stats=%+v", len(times), nodes, len(r.brain.Registry.Nodes()), oldEdges, count(), capacity, mem1.TotalAlloc-mem0.TotalAlloc, mem0.HeapAlloc, mem1.HeapAlloc, peak, q(.5), q(.95), q(.99), match, read, s.Stats())
	if dir := os.Getenv("RETSTREAM_OUT"); dir != "" {
		s1Check(t, r.Checkpoint(filepath.Join(dir, "diagnostic-after-stream.json")))
	}
}
func TestRetinaHiddenAndMemory(t *testing.T) {
	s, e := NewRetinaStream([]RetinaSensor{{"camera", "u8", 64, 48, 3, 24}}, 25, true)
	s1Check(t, e)
	raw := make([]byte, 64*48*3)
	chunk := make([]byte, 24)
	check := make([]byte, len(raw))
	at := s1Base.Add(8 * time.Second)
	clock := func(v uint64) time.Time { return at.Add(time.Duration(v) * time.Millisecond) }
	for i := range raw {
		raw[i] = 120
	}
	s1Check(t, s.Publish(0, 1, raw, clock(1)))
	for {
		_, ok, e := s.Pop(chunk)
		s1Check(t, e)
		if !ok {
			break
		}
	}
	observedSmall := false
	observedLocal := false
	const hidden = 1687 // world-only, not passed to Pop
	for v := uint64(2); v < 2+uint64(len(raw)/24); v++ {
		if v == 2 {
			raw[hidden]++
		}
		if v == 3 {
			raw[411] ^= 63
		}
		s1Check(t, s.Publish(0, v, raw, clock(v)))
		for {
			ref, ok, e := s.Pop(chunk)
			s1Check(t, e)
			if !ok {
				break
			}
			if ref.Offset <= hidden && hidden < ref.Offset+ref.Length && chunk[hidden-ref.Offset] == 121 {
				observedSmall = true
			}
			if v == 3 && ref.Offset <= 411 && 411 < ref.Offset+ref.Length {
				observedLocal = true
			}
		}
	}
	if !observedSmall || !observedLocal {
		t.Fatal("missed spontaneous probe", observedSmall, observedLocal)
	}
	v := uint64(2 + len(raw)/24)
	raw[8]++
	s1Check(t, s.Publish(0, v, raw, clock(v)))
	var vals [1]int16
	s1Check(t, s.Filter(RetinaRef{0, v, clock(v), 0, 0, 24, "u8", false}, 8, true, vals[:]))
	if vals[0] != 1 {
		t.Fatal("subthreshold delta lost")
	}
	s1Check(t, s.Filter(RetinaRef{0, v, clock(v), 0, 0, 24, "u8", false}, 8, false, vals[:]))
	if vals[0] != 3 {
		t.Fatal("edge stencil mismatch at border", vals[0])
	}
	cap0 := s.CapacityBytes()
	nalloc := testing.AllocsPerRun(1000, func() {
		v++
		raw[41] ^= 7
		if s.Publish(0, v, raw, clock(v)) != nil {
			panic("publication")
		}
		if _, _, e := s.Pop(chunk); e != nil {
			panic(e)
		}
	})
	for i := 0; i < 100000; i++ {
		v++
		raw[i%len(raw)] ^= 8
		s1Check(t, s.Publish(0, v, raw, clock(v)))
		_, _, e := s.Pop(chunk)
		s1Check(t, e)
	}
	s1Check(t, s.Read(RetinaRef{Sensor: 0, Version: v, Capture: clock(v)}, 0, check))
	if !bytes.Equal(raw, check) || s.CapacityBytes() != cap0 || nalloc != 0 {
		t.Fatal("unbounded frontend")
	}
	if e := s.Read(RetinaRef{Sensor: 0, Version: v - 2, Capture: clock(v - 2)}, 0, chunk); e == nil {
		t.Fatal("stale bytes accepted")
	}
	v += 2
	s1Check(t, s.Publish(0, v, raw, clock(v)))
	if e := s.Filter(RetinaRef{Sensor: 0, Version: v, Capture: clock(v)}, 0, true, vals[:]); e == nil {
		t.Fatal("signed delta fabricated across missing frame")
	}
	t.Logf("frontend 100000 frames, cap_exact_bytes=%d, heap allocs/frame=%.2f, latest byte-perfect, hidden 1-LSB and local notified, temporal continuity gap explicit, stats=%+v", cap0, nalloc, s.Stats())
}
func TestRetinaAEL1Blind(t *testing.T) {
	r, a := prepRetina(t, 1, 128)
	parent := os.Getenv("RETSTREAM_PARENT")
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	// Construct physical vectors from independently authenticated old sensor
	// calibration. IDs are used only for selecting fixture exemplars and score.
	physical := map[int][]byte{}
	for i := range pop {
		for _, p := range r.brain.ProjectionPopulations {
			ids := []k.NodeID{}
			for _, u := range p.Units {
				ids = append(ids, u.NodeID)
			}
			if len(p.Prototype) == 16 && handIDS(ids, pop[i]) {
				v := make([]byte, 128)
				for j, b := range p.Prototype {
					binary.LittleEndian.PutUint64(v[j*8:], math.Float64bits(b))
				}
				physical[i] = v
				break
			}
		}
	}
	now := s1Base.Add(12 * time.Second)
	s, e := NewRetinaStream([]RetinaSensor{{"virtual-meter", "f64le", 16, 1, 1, 128}}, 20, false)
	s1Check(t, e)
	at := now
	v := uint64(0)
	modes, selector, l1, pulls := 0, 0, 0, 0
	// The frame source always excites the same mechanical inlet; there are no
	// chosen addresses or selected consideration routes at the native call.
	for i := 0; i < 16; i++ {
		ep := "scope-" + string(rune('A'+i))
		side := i % 2
		for j, k0 := range []int{3 + side, 5} {
			raw := physical[k0]
			v++
			at = at.Add(time.Millisecond)
			s1Check(t, s.Publish(0, v, raw, at))
			ref, o, m, ok, e := a.Pump(s, at, ep)
			s1Check(t, e)
			if !ok || !m {
				t.Fatal("native numeric ingress unsupported", i, j, k0)
			}
			if j == 0 {
				for _, id := range pop[k0] {
					if o.Activations[id] > .25 {
						modes++
						break
					}
				}
				continue
			}
			pa := o.PredictionAssessment
			if pa != nil && pa.Confidence > ContinuationConfidenceGate {
				if handIDS(pa.NodeIDs, pop[6+side]) {
					selector++
				}
				l1 += len(r.brain.HandoffGroupFromForecast(pa.NodeIDs))
			}
			read := r.brain.Registry.Get("experiment-block-port:read").ID
			var b [1]byte
			fired, e := a.PullAfterForecast(s, ref, pa, []k.NodeID{read}, b[:])
			s1Check(t, e)
			if fired {
				pulls++
			}
		}
	}
	t.Logf("A-E1 compatible captures activation=%d/16 context-dependent B correct=%d/16 usable spontaneous L1 forecast=%d native pulls=%d", modes, selector, l1, pulls)
	// Existing READ positive control. The test supplies a known observation
	// seed, not a wanted pixel; this is excluded from spontaneous scores.
	rp := l1Load(t, parent)
	cue := rp.brain.Registry.Get("experiment-block-port:old-reader-assay").ID
	cx := rp.brain.Registry.Get("experiment-block-port:new-camera-receptor").ID
	ra := rp.activation.PreviewLearnedPopulation(&k.ObservationTrace{Stimulus: [][]k.NodeID{{cue}}, Context: [][]k.NodeID{{cx}}}, at)
	read := rp.brain.Registry.Get("experiment-block-port:read").ID
	var bytebuf [8]byte
	used, e := a.PullAfterForecast(s, RetinaRef{Sensor: 0, Version: v, Capture: at, Length: 128}, ra, []k.NodeID{read}, bytebuf[:])
	s1Check(t, e)
	if !used || !bytes.Equal(bytebuf[:], physical[5][:8]) {
		t.Fatal("native read positive control failed", ra)
	}
	t.Log("existing native READ effect positive=1/1; spontaneous routing and learned location are separate")
}

func TestRetinaHDConcurrent(t *testing.T) {
	for _, mode := range []string{"full-per-tile", "frame-descriptor"} {
		t.Run(mode, func(t *testing.T) { runRetinaHDConcurrent(t, mode == "frame-descriptor") })
	}
}
func runRetinaHDConcurrent(t *testing.T, descriptor bool) {
	_, a := prepRetina(t, 2, 768)
	s, e := NewRetinaStream([]RetinaSensor{{"cam-HD", "u8", 1920, 1080, 3, 768}, {"audio", "u8", 1600, 1, 2, 32}}, 30, true)
	s1Check(t, e)
	s.denseDescriptor = descriptor
	const frames = 60
	base := s1Base.Add(15 * time.Second)
	wall := time.Now()
	goClock := func() time.Time { return base.Add(time.Since(wall)) }
	failed := make(chan error, 2)
	finished := make(chan int, 2)
	send := func(index, size int) {
		raw := make([]byte, size)
		for i := range raw {
			raw[i] = 60
		}
		start := wall.Add(50 * time.Millisecond)
		for j := 1; j <= frames; j++ {
			time.Sleep(time.Until(start.Add(time.Duration(j) * time.Second / 30)))
			if index == 0 {
				if j == 20 || j == 21 || j == 45 {
					for p := range raw {
						raw[p] ^= 180
					}
				} else if (j/7)%2 == 1 {
					pos := (j * 97176) % len(raw)
					for k := pos; k < min(pos+170, len(raw)); k++ {
						raw[k] ^= 45
					}
				}
			} else {
				raw[(j*17)%len(raw)] ^= 1
				if j%20 == 0 {
					raw[(j*13)%len(raw)] ^= 190
				}
			}
			if err := s.Publish(index, uint64(j), raw, goClock()); err != nil {
				failed <- err
				return
			}
		}
		finished <- index
	}
	gort.GC()
	var a0, a1, mem gort.MemStats
	gort.ReadMemStats(&a0)
	peak := a0.HeapAlloc
	go send(0, 1920*1080*3)
	go send(1, 3200)
	var times []float64
	received := map[int]map[uint64]bool{0: {}, 1: {}}
	samples := map[int]int{0: 0, 1: 0}
	epochs := 0
	trigger := time.NewTicker(time.Second / 75)
	defer trigger.Stop()
	for epochs < 2 {
		select {
		case e := <-failed:
			t.Fatal(e)
		case <-finished:
			epochs++
		case <-trigger.C:
			ref, o, _, ok, err := a.Pump(s, goClock(), "two-host-capture")
			s1Check(t, err)
			if ok {
				if len(o.Activations) == 0 {
					t.Fatal("no native input")
				}
				samples[ref.Sensor]++
				received[ref.Sensor][ref.Version] = true
				times = append(times, float64(goClock().Sub(ref.Capture).Microseconds())/1000)
			}
			if (len(times) & 15) == 0 {
				gort.ReadMemStats(&mem)
				peak = max(peak, mem.HeapAlloc)
			}
		}
	}
	gort.GC()
	gort.ReadMemStats(&a1)
	slices.Sort(times)
	if len(times) == 0 || samples[0] == 0 || samples[1] == 0 {
		t.Fatal("one source never got a native pulse")
	}
	q := func(p float64) float64 { return times[int(math.Ceil(float64(len(times))*p))-1] }
	t.Logf("concurrent paced 1080p+simulated audio frame_versions_with_native_pulse=%d/%d & %d/%d samples=%v ms end-to-end p50/p95/p99=%.3f/%.3f/%.3f arena=%d heap_gc_before_after=%d/%d max_sampled_heap=%d total_alloc=%d stats=%+v", len(received[0]), frames, len(received[1]), frames, samples, q(.5), q(.95), q(.99), s.CapacityBytes(), a0.HeapAlloc, a1.HeapAlloc, peak, a1.TotalAlloc-a0.TotalAlloc, s.Stats())
}

func TestRetinaBContribution(t *testing.T) {
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	for _, mode := range []string{"intact", "B-off", "A-sham", "reloaded"} {
		r, a := prepRetina(t, 1, 128)
		muted := 0
		switch mode {
		case "B-off":
			muted = integratedMask(r, func(p *k.PatternSynapse) bool { return p.ID >= 9 && p.ID <= 16 })
		case "A-sham":
			muted = integratedMask(r, func(p *k.PatternSynapse) bool { return p.ID >= 1 && p.ID <= 8 })
		}
		raw := map[int][]byte{}
		for _, index := range []int{3, 4, 5} {
			for _, p := range r.brain.ProjectionPopulations {
				ids := []k.NodeID{}
				for _, u := range p.Units {
					ids = append(ids, u.NodeID)
				}
				if len(p.Prototype) != 16 || !handIDS(pop[index], ids) {
					continue
				}
				v := make([]byte, 128)
				for j, x := range p.Prototype {
					binary.LittleEndian.PutUint64(v[j*8:], math.Float64bits(x))
				}
				raw[index] = v
				break
			}
		}
		s, e := NewRetinaStream([]RetinaSensor{{"virtual-meter", "f64le", 16, 1, 1, 128}}, 25, false)
		s1Check(t, e)
		n := 0
		now := s1Base.Add(15 * time.Second)
		v := uint64(0)
		for i := 0; i < 4; i++ {
			side := i % 2
			ep := mode + "-" + string(rune('A'+i))
			for step, k0 := range []int{3 + side, 5} {
				v++
				now = now.Add(time.Millisecond)
				s1Check(t, s.Publish(0, v, raw[k0], now))
				_, o, m, ok, e := a.Pump(s, now, ep)
				s1Check(t, e)
				if !ok || !m {
					t.Fatal("lost factual port")
				}
				if step == 1 {
					p := o.PredictionAssessment
					if p != nil && p.Confidence > ContinuationConfidenceGate && handIDS(p.NodeIDs, pop[6+side]) {
						n++
					}
				}
			}
		}
		want := 4
		if mode == "B-off" {
			want = 0
		}
		if n != want {
			t.Fatal(mode, n, want)
		}
		t.Logf("native compatibility path condition=%s patterns-muted=%d correct-B=%d/4", mode, muted, n)
	}
}

func TestRetinaDescriptorFairCoverage(t *testing.T) {
	s, e := NewRetinaStream([]RetinaSensor{{"camera", "u8", 8, 8, 3, 24}}, 30, false)
	s1Check(t, e)
	s.denseDescriptor = true
	b := make([]byte, 8*8*3)
	var raw [8]byte
	observed := map[int]bool{}
	at := s1Base.Add(17 * time.Second)
	for v := uint64(1); v <= 24; v++ {
		for i := range b {
			b[i] = byte((i % 127) + (int(v)%2)*125)
		}
		t0 := at.Add(time.Duration(v) * time.Millisecond)
		s1Check(t, s.Publish(0, v, b, t0))
		r, ok, e := s.pop(raw[:], 8, nil)
		s1Check(t, e)
		if !ok || !r.Full || !bytes.Equal(raw[:r.Length], b[r.Offset:r.Offset+r.Length]) {
			t.Fatal("probe failed", r)
		}
		for i := r.Offset; i < r.Offset+r.Length; i++ {
			observed[i] = true
		}
		if s.Stats().Pending != 0 {
			t.Fatal("dense work must not accumulate")
		}
	}
	if len(observed) != len(b) {
		t.Fatal("round robin starvation", len(observed))
	}
	t.Logf("24 consecutive dense frames rotating front reached %d/%d different byte positions across versions (not within one frame), pending high=%d", len(observed), len(b), s.Stats().HighWater)
}

func TestRetinaHiddenBitReachesNativeTrace(t *testing.T) {
	r, a := prepRetina(t, 1, 24)
	s, e := NewRetinaStream([]RetinaSensor{{"virtual-camera", "u8", 8, 8, 3, 24}}, 25, true)
	s1Check(t, e)
	s.denseDescriptor = true
	img := make([]byte, 8*8*3)
	for i := range img {
		img[i] = 100
	}
	const hidden = 153 // evaluator only; no address passed to pump
	rec := []int{}
	now := s1Base.Add(18 * time.Second)
	for v := uint64(1); v <= 32; v++ {
		if v == 2 {
			img[hidden]++
		}
		at := now.Add(time.Duration(v) * time.Second / 30)
		s1Check(t, s.Publish(0, v, img, at))
		ref, o, _, ok, e := a.Pump(s, at, "spontaneous-hidden-pixel")
		s1Check(t, e)
		if !ok || len(o.Activations) == 0 {
			t.Fatal("native inlet did not fire")
		}
		if v < 2 || hidden < ref.Offset || hidden >= ref.Offset+ref.Length {
			continue
		}
		// Decode the observed stimulus frame, not the raw backing store or
		// a reading injected later by the test harness.
		tr := r.activation.SnapshotState().LastTrace
		ids := tr.Stimulus[hidden-ref.Offset]
		value := 0
		for bit, p := range a.bits {
			hi, lo := slices.Contains(ids, p[1]), slices.Contains(ids, p[0])
			if hi == lo {
				t.Fatal("byte not recoverable from neural trace")
			}
			if hi {
				value |= 1 << bit
			}
		}
		rec = append(rec, value)
	}
	if len(rec) == 0 || rec[0] != 101 {
		t.Fatal("hidden detail never reached Brain", rec)
	}
	t.Logf("unsupplied 1-LSB location, values decoded in actual Brain trace=%v (activity only, not recognition or learned selection)", rec)
}

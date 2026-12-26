//go:build horizon_block_experiment && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"errors"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

func cameraBlock(w, h int, at time.Time) BlockMeta {
	return BlockMeta{Source: "camera-a", Format: "rgb8", Origin: "virtual", Captured: at, Sequence: 1, Planes: []BlockPlane{{Name: "rgb", SampleBytes: 1, Axes: []BlockAxis{{"y", h, w * 3}, {"x", w, 3}, {"channel", 3, 1}}}}}
}
func TestExperimentBlockFidelity(t *testing.T) {
	for _, d := range [][2]int{{2, 2}, {1280, 720}, {1920, 1080}, {3840, 2160}} {
		w, h := d[0], d[1]
		n := w * h * 3
		raw := make([]byte, n)
		for i := range raw {
			raw[i] = byte((i*11 + i/13) & 255)
		}
		s := NewInfoBlocks(n)
		at := time.Unix(99, 123).UTC()
		m := cameraBlock(w, h, at)
		start := time.Now()
		r, e := s.Admit(m, raw)
		s1Check(t, e)
		write := time.Since(start)
		start = time.Now()
		v, e := s.resolve(BlockRef{r.ID, 0, n})
		s1Check(t, e)
		read := time.Since(start)
		if !bytes.Equal(v, raw) || !r.Meta.Captured.Equal(at) {
			t.Fatal("loss")
		}
		raw[0] ^= 255
		v[0] ^= 255
		original, e := s.resolve(BlockRef{r.ID, 0, 1})
		s1Check(t, e)
		if original[0] != 0 {
			t.Fatal("alias")
		}
		m.Source = "different"
		if _, e = s.Admit(m, raw); !errors.Is(e, errBlockBudget) {
			t.Fatal("capacity not enforced", e)
		}
		if _, e = s.resolve(BlockRef{r.ID, n, 1}); !errors.Is(e, errBlockRange) {
			t.Fatal(e)
		}
		t.Logf("%dx%d bytes=%d admit_ms=%.3f full_copy_ms=%.3f", w, h, n, write.Seconds()*1000, read.Seconds()*1000)
	}
	s := NewInfoBlocks(100)
	raw := []byte{0, 0, 255, 127, 0, 128, 11, 4}
	m := BlockMeta{Source: "mic-a", Origin: "observation", Format: "pcm16le", Sequence: 2, Captured: time.Unix(2, 0), SamplePeriodNumeratorNS: 1000000000, SamplePeriodDenominator: 48000, Planes: []BlockPlane{{Name: "pcm", SampleBytes: 2, Axes: []BlockAxis{{"sample", 2, 4}, {"channel", 2, 2}}}}}
	a, e := s.Admit(m, raw)
	s1Check(t, e)
	m.Origin = "inference"
	m.Parents = []BlockID{a.ID}
	b, e := s.Admit(m, raw)
	s1Check(t, e)
	m.Source = "mic-b"
	d, e := s.Admit(m, raw)
	s1Check(t, e)
	if a.ID == b.ID || b.ID == d.ID {
		t.Fatal("provenance alias")
	}
	bv, e := s.resolve(BlockRef{b.ID, 0, len(raw)})
	s1Check(t, e)
	if !bytes.Equal(raw, bv) || b.Meta.SamplePeriodDenominator != 48000 {
		t.Fatal("pcm fidelity")
	}
	t.Log("PCM exact; identical bytes have distinct source/origin handles")
}

func TestExperimentBlockNative(t *testing.T) {
	parent := os.Getenv("INPUT_PARENT")
	r := l1Load(t, parent)
	at := s1Base.Add(time.Second)
	mk := func(name string) []k.NodeID {
		n, _, e := r.brain.Registry.GetOrCreate("experiment-block-port:" + name)
		s1Check(t, e)
		return []k.NodeID{n.ID}
	}
	var bits BlockBitPort
	for i := range bits {
		for v := range bits[i] {
			bits[i][v] = mk(fmt.Sprintf("bit%d-%d", i, v))[0]
		}
	}
	cam, mic := mk("new-camera-receptor"), mk("new-microphone-receptor")
	src, src2, endo := mk("source-A"), mk("source-B"), mk("source-inference")
	cue, read, move, stop, reread, back := mk("cue"), mk("read"), mk("move"), mk("stop"), mk("reread"), mk("back")
	stage1, stage2, stage3 := mk("stage-1"), mk("stage-2"), mk("stage-3")
	store := NewInfoBlocks(32000)
	c, e := NewBlockCircuit(r, store, bits, []BlockEffector{{read, "read", 0}, {move, "move", 1}, {stop, "stop", 0}, {reread, "read", 0}, {back, "move", -1}}, []BlockSourcePort{{"a", "virtual", src}, {"b", "virtual", src2}, {"a", "inference", endo}, {"camera", "virtual", cam}, {"microphone", "virtual", mic}}, 1)
	s1Check(t, e)
	load := func(source, origin string, data []byte) (BlockCursor, BlockHop) {
		format := "u8"
		if source == "camera" {
			format = "pixel-channel-u8"
		}
		if source == "microphone" {
			format = "pcm8"
		}
		m := BlockMeta{Source: source, Format: format, Origin: origin, Captured: at, Planes: []BlockPlane{{Name: "sample", SampleBytes: 1, Axes: []BlockAxis{{"column", len(data), 1}}}}}
		d, e := store.Admit(m, data)
		s1Check(t, e)
		cur, h, e := c.Begin(d.ID, cue, nil)
		s1Check(t, e)
		return cur, h
	}
	before, seed := load("a", "virtual", []byte{0, 0, 255})
	early, cur, e := c.Run(before, seed, 12, at)
	s1Check(t, e)
	if len(early) != 0 || cur.Closed {
		t.Fatal("untrained effectors moved", early)
	}
	// Mechanical demonstration only: directed operation examples on encoded bytes,
	// not empirical evidence of discovery or the positions used for evaluation.
	// No A-E1 or L1 lesson is repeated. This supervision does NOT prove the
	// discovery of these relations.
	n := 0
	teach := func(context, from, to []k.NodeID, data [][]k.NodeID) {
		for repeat := 0; repeat < 10; repeat++ {
			n++
			id := fmt.Sprintf("experimental-input-feedback-%d", n)
			_, e := r.LearnExperience(learning.Experience{NeuralSequence: [][]k.NodeID{from, to}, NeuralContext: [][]k.NodeID{context}, NeuralData: data, Weight: .9, Confidence: .98, Source: "bench-operation-demonstration", Modality: "numeric", ExperienceID: id, IndependenceGroup: id, CausalGroup: id, Reliability: 1}, at)
			s1Check(t, e)
		}
	}
	teach(src, cue, read, nil)
	teach(src2, cue, stop, nil)
	teach(endo, cue, stop, nil)
	teach(src, read, move, c.dataFrames([]byte{0}))
	teach(src, read, stop, c.dataFrames([]byte{255}))
	teach(src, read, reread, c.dataFrames([]byte{0x55}))
	teach(src, reread, stop, c.dataFrames([]byte{0x55}))
	teach(src, move, read, c.dataFrames([]byte{0}))
	teach(src, stage1, stage2, nil)
	teach(src, stage2, stage3, nil)
	teach(src, stage3, read, nil)
	teach(src, read, back, c.dataFrames([]byte{0xaa}))
	teach(src, back, reread, c.dataFrames([]byte{0xaa}))
	teach(src, reread, stop, c.dataFrames([]byte{0}))
	scalarCue, scalarTerminal := mk("scalar-cue"), mk("scalar-terminal")
	var exactScalar = NumberInformation(math.Float64frombits(1 << 63))
	scalarCur, scalarSeed := load("a", "virtual", []byte{7})
	scalarSeed.Trigger = scalarCue
	scalarSeed.Payload = exactScalar
	scalarFrames, err := c.seed(scalarSeed, scalarCur, nil)
	s1Check(t, err)
	teach(src, scalarCue, scalarTerminal, scalarFrames.Data)
	scalarHops, _, err := c.Run(scalarCur, scalarSeed, 1, at)
	s1Check(t, err)
	if len(scalarHops) != 1 || scalarHops[0].Payload != exactScalar || scalarHops[0].Trigger[0] != scalarTerminal[0] {
		t.Fatal("scalar native hop failed")
	}

	trace := func(v []byte, source, origin string, initial []k.NodeID) ([]BlockHop, BlockCursor) {
		cur, seed := load(source, origin, v)
		seed.Trigger = initial
		t0 := time.Now()
		h, cur, e := c.Run(cur, seed, 16, at)
		s1Check(t, e)
		ops := []string{}
		ofs := []int{}
		for _, q := range h {
			ops = append(ops, q.Operation)
			if q.Operation == "read" {
				ofs = append(ofs, q.Payload.Ref.Offset)
			}
		}
		t.Logf("source=%s origin=%s values=%v ops=%v read_offsets=%v stop=%v duration_us=%d", source, origin, v, ops, ofs, cur.Closed, time.Since(t0).Microseconds())
		return h, cur
	}
	passed := 0
	for offset := 0; offset <= 5; offset++ {
		v := make([]byte, 7)
		v[offset] = 255
		hops, cur := trace(v, "a", "virtual", cue)
		if cur.Closed && cur.Position == offset && len(hops) == 2+2*offset {
			passed++
		}
	}
	// Source intervention with identical bytes and signal seed.
	_, alt := trace([]byte{0, 255}, "b", "virtual", cue)
	_, hyp := trace([]byte{0, 255}, "a", "inference", cue)
	hops, re := trace([]byte{0x55}, "a", "virtual", cue)
	h, after := trace([]byte{255}, "a", "virtual", stage1)
	t.Logf("education=%d unseen-position=%d/6; source-switch-stop=%v; origin-switch-stop=%v; reread_stop=%v/%d; typed_chain=%d/%v", n, passed, alt.Closed, hyp.Closed, re.Closed, len(hops), len(h), after.Closed)
	if passed != 6 || !alt.Closed || alt.Position != 0 || !hyp.Closed || !re.Closed || len(hops) != 3 || len(h) != 4 || !after.Closed {
		t.Fatal("native probe incomplete")
	}
	for i := 1; i < 2; i++ {
		if h[i].Payload != h[0].Payload {
			t.Fatal("reference changed in hop")
		}
	}
	// Negative control: remove the discovered detail, not the route or cue.
	x, seed := load("a", "virtual", []byte{0, 0, 0, 0, 0})
	hm, x, err := c.Run(x, seed, 7, at)
	s1Check(t, err)
	if x.Closed || len(hm) != 7 {
		t.Fatal("ablation failed to remove STOP")
	}
	fh, fc := trace([]byte{0, 0xaa}, "a", "virtual", cue)
	if !fc.Closed || fc.Position != 0 || len(fh) != 6 {
		t.Fatal("backward movement failed")
	}
	numeric := NumberInformation(math.Float64frombits(1 << 63))
	if v, ok := numeric.Number(); !ok || math.Float64bits(v) != 1<<63 {
		t.Fatal("f64 not preserved")
	}
	// Restart between L1 hops; the native read carries its bound bytes into the next step.
	pc, ph := load("a", "virtual", []byte{0, 255})
	p0, pc, err := c.Run(pc, ph, 1, at)
	s1Check(t, err)
	p1, pc, err := c.Run(pc, p0[0], 2, at)
	s1Check(t, err)
	p2, pc, err := c.Run(pc, p1[1], 1, at)
	s1Check(t, err)
	if !pc.Closed || pc.Position != 1 || len(p2) != 1 {
		t.Fatal("cannot resume exact window at receiver")
	}
	t.Log("detached L1 continuation: binding preserved across calls")
	// Old numeric reader assessment: teach the read actuator for each source
	// first; check that this alone does not retrieve the appropriate old reader.
	spec := longSetup(t)
	reuseCue := mk("old-reader-assay")
	for _, context := range [][]k.NodeID{cam, mic} {
		teach(context, reuseCue, read, nil)
	}
	q := spec.Q[3]
	cold := 0
	for _, source := range []string{"camera", "microphone"} {
		ph, _ := trace([]byte{255}, source, "virtual", reuseCue)
		if len(ph) > 1 && handIDS(ph[1].Trigger, q) {
			cold++
		}
	}
	// Explicitly demonstrated association: a positive control for accessibility,
	// NOT evidence of independent cross-modal discovery. The receiver is
	// supplied by native forecast; the fixture only binds one numeric coordinate.
	for _, context := range [][]k.NodeID{cam, mic} {
		for _, value := range []byte{255, 0} {
			teach(context, read, q, c.dataFrames([]byte{value}))
		}
	}
	reused := 0
	for _, source := range []string{"camera", "microphone"} {
		oracle := [2]float64{}
		reads := 0
		for i, value := range []byte{0, 255} {
			ph, _ := trace([]byte{value}, source, "virtual", reuseCue)
			if len(ph) < 2 || !handIDS(ph[1].Trigger, q) {
				continue
			}
			raw, err := store.resolve(ph[1].Payload.Ref)
			s1Check(t, err)
			var x handFrame
			for j := range x {
				x[j] = .60 * (float64(raw[0])*2/255 - 1)
			}
			got, ok := longMeasured(t, spec, r, ph[1].Trigger, x, nil)
			if ok {
				reads++
				oracle[i] = got.NResolution.Value
			}
		}
		t.Logf("old reader source=%s outputs=%v valid=%d/2", source, oracle, reads)
		if reads == 2 && math.Abs(oracle[0]-oracle[1]) > .1 {
			reused++
		}
	}
	t.Logf("old reader cold=%d/2; reused supervised=%d/2; total demonstration experiences=%d", cold, reused, n)
	dst := os.Getenv("BLOCK_OUT")
	if dst != "" {
		s1Check(t, r.SaveBrain(filepath.Join(dst, "experimental-brain.json")))
	}
	// Artifact naming aside, no source checkpoint is saved or promoted.
}
func TestExperimentBlockHistorics(t *testing.T) {
	s := longSetup(t)
	r := l1Load(t, os.Getenv("BLOCK_CHECK"))
	var private [3][]k.NodeID
	for a := range private {
		for _, g := range r.brain.ProjectionPopulations {
			if len(g.Prototype) == 57 && g.Prototype[54+a] == 1 {
				count := 0
				for _, v := range g.Prototype {
					if v != 0 {
						count++
					}
				}
				if count == 1 {
					for _, u := range g.Units {
						private[a] = append(private[a], u.NodeID)
					}
				}
			}
		}
		if len(private[a]) != 4 {
			t.Fatal("historical control IDs unavailable")
		}
	}
	goals := [][]k.NodeID{longGroundLookup(t, r, 51), longGroundLookup(t, r, 52)}
	z := longZeroMask(t, s, r)
	rr := rand.New(rand.NewSource(823909853))
	stops := 0
	for i := 0; i < 216; i++ {
		reg := i % 3
		x := handDraw(rr, reg == 1)
		if reg == 2 {
			x[2] = .63*x[0] + .2*x[2]
			x[3] = .51*x[2] + .22*x[3]
		}
		for _, g := range goals {
			a := integratedRun(t, s, r, s.Q[4], x, integratedOptions{Goal: g, Drop: -1, Cap: 14, Zeros: z, PrivateSigns: private})
			if a.Why == "learned-stop" {
				stops++
			}
		}
	}
	t.Logf("historical learned stops=%d/432 (existing scalar harness; not raw blocks)", stops)
	if stops != 432 {
		t.Fail()
	}
}

func TestExperimentBlockAERetention(t *testing.T) {
	parent, child := os.Getenv("INPUT_PARENT"), os.Getenv("BLOCK_CHECK")
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	a, b := e1Retention(t, parent, pop), e1Retention(t, child, pop)
	x, y := e1Measure(t, parent, pop), e1Measure(t, child, pop)
	dst := os.Getenv("BLOCK_OUT")
	s1Write(t, filepath.Join(dst, "retention.json"), map[string]any{"old_ad": a, "new_ad": b, "old_e1": x, "new_e1": y})
	t.Logf("A-D full metrics identical: %v; E1 full metrics identical: %v", reflect.DeepEqual(a, b), reflect.DeepEqual(x, y))
}

func BenchmarkExperimentBlock(b *testing.B) {
	for _, d := range [][2]int{{1920, 1080}, {3840, 2160}} {
		w, h := d[0], d[1]
		n := w * h * 3
		raw := make([]byte, n)
		m := cameraBlock(w, h, time.Unix(99, 123))
		b.Run(fmt.Sprintf("admit-%dx%d", w, h), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(n))
			for i := 0; i < b.N; i++ {
				if _, err := NewInfoBlocks(n).Admit(m, raw); err != nil {
					b.Fatal(err)
				}
			}
		})
		st := NewInfoBlocks(n)
		desc, err := st.Admit(m, raw)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(fmt.Sprintf("read-64x64-bytes-%dx%d", w, h), func(b *testing.B) {
			b.ReportAllocs()
			const chunk = 64 * 64 * 3
			b.SetBytes(chunk)
			for i := 0; i < b.N; i++ {
				if _, err := st.resolve(BlockRef{desc.ID, 0, chunk}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

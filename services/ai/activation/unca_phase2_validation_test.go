package activation

// Research harness only. All neural computation and adaptation below call the
// existing Engine/Brain primitives; this file adds no learning law.
import (
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"testing"
	"time"
)

type p2Circuit struct {
	E                               *Engine
	Source, Receiver, Context, Gate [3]k.NodeID
	Detector, Neutral               k.NodeID
}
type p2Input struct {
	Context   int
	Amplitude [3]float64
}
type p2World struct {
	Input         p2Input
	First, Second map[k.NodeID]float64
	O, R          [][]k.NodeID
}

func p2New(world bool) p2Circuit {
	kb := k.NewKnowledgeBase()
	c := p2Circuit{E: NewEngine(kb)}
	for i := 0; i < 3; i++ {
		c.Source[i] = kb.Store(fmt.Sprint("source", i)).ID
		c.Receiver[i] = kb.Store(fmt.Sprint("receiver", i)).ID
		c.Context[i] = kb.Store(fmt.Sprint("context", i)).ID
		c.Gate[i] = kb.Store(fmt.Sprint("shutter", i)).ID
	}
	c.Detector = kb.Store("detector").ID
	c.Neutral = kb.Store("unlit").ID
	for i := 0; i < 3; i++ {
		kb.Connect(kb.Registry.GetByID(c.Source[i]), kb.Registry.GetByID(c.Receiver[i]), .6, 1, false)
		kb.Connect(kb.Registry.GetByID(c.Receiver[i]), kb.Registry.GetByID(c.Detector), .6, 1, false)
		if world {
			kb.Connect(kb.Registry.GetByID(c.Gate[i]), kb.Registry.GetByID(c.Receiver[i]), 1, 1, true)
		}
	}
	return c
}
func (c p2Circuit) cue(x p2Input) *k.ObservationTrace {
	return &k.ObservationTrace{Context: [][]k.NodeID{{c.Context[x.Context]}}, Stimulus: [][]k.NodeID{{c.Source[0], c.Source[1], c.Source[2]}}}
}
func (c p2Circuit) states(x p2Input) (map[k.NodeID]float64, map[k.NodeID]float64) {
	a, b := map[k.NodeID]float64{}, map[k.NodeID]float64{}
	for i, id := range c.Source {
		a[id] = x.Amplitude[i]
		b[id] = .8
	}
	return a, b
}
func p2Physical(x p2Input, at time.Time) p2World {
	c := p2New(true)
	s, cf := c.states(x)
	for i, g := range c.Gate {
		if i != x.Context {
			s[g] = 2
			cf[g] = 1
		}
	}
	a, b := c.E.advance(s, cf, at, 1)
	z, _ := c.E.advance(a, b, at, 1)
	w := p2World{Input: x, First: a, Second: z}
	// Read sensors of the actual physical operation. No evaluator relevance list.
	var payload []k.NodeID
	for _, id := range c.Receiver {
		if a[id] > 1e-12 {
			payload = append(payload, id)
		}
	}
	if len(payload) > 0 {
		w.R = [][]k.NodeID{payload}
	}
	if z[c.Detector] > 1e-12 {
		w.O = [][]k.NodeID{{c.Detector}}
	}
	return w
}
func (c p2Circuit) run(x p2Input, at time.Time, id string, d *DCTrace) (map[k.NodeID]float64, PendingContribution, DCStatus) {
	c.E.DCCT = d
	defer func() { c.E.DCCT = nil }()
	d.start()
	s, cf := c.states(x)
	flow := newFlow(c.E.Memory.Patterns, c.cue(x), false)
	a, b := c.E.advanceFlow(s, cf, at, 1, flow)
	d.frame("activation", a, b)
	d.phase("prediction", false)
	z, q := c.E.advanceFlow(a, b, at, 1, flow)
	d.frame("prediction", z, q)
	p, status := d.forwardCredit(Request{Now: at, ContributionID: id}, c.cue(x))
	return a, p, status
}
func p2Encoding(arm string, w p2World) *k.ObservationTrace {
	switch arm {
	case "B":
		return &k.ObservationTrace{Stimulus: k.ClonePopulationFrames(w.O)}
	case "C", "F":
		return &k.ObservationTrace{Stimulus: k.ClonePopulationFrames(w.R)}
	default:
		return &k.ObservationTrace{Stimulus: append(k.ClonePopulationFrames(w.O), k.ClonePopulationFrames(w.R)...)}
	}
}
func p2Write(t *testing.T, path string, x any) {
	t.Helper()
	b, e := json.Marshal(x)
	if e != nil {
		t.Fatal(e)
	}
	if e = os.WriteFile(path, b, 0600); e != nil {
		t.Fatal(e)
	}
}
func p2Identity(t *testing.T, c p2Circuit) string {
	t.Helper()
	b, e := c.E.Memory.CanonicalJSON()
	if e != nil {
		t.Fatal(e)
	}
	return k.NativeDigest([]any{json.RawMessage(b), c.E.SnapshotState()})
}
func (c p2Circuit) read(x p2Input, at time.Time) (int, map[k.NodeID]float64, []float64) {
	s, cf := c.states(x)
	flow := newFlow(c.E.Memory.Patterns, c.cue(x), false)
	a, _ := c.E.previewAdvance(s, cf, at, 1, true, flow)
	best := 0
	for i := 1; i < 3; i++ {
		if a[c.Receiver[i]] > a[c.Receiver[best]]+1e-12 {
			best = i
		}
	}
	gains := make([]float64, 3)
	for i := 0; i < 3; i++ {
		syn := c.E.Memory.ConductedSynapse(k.ConductedEdge{Source: c.Source[i], Target: c.Receiver[i]})
		f := newFlow(c.E.Memory.Patterns, c.cue(x), false)
		if f == nil {
			gains[i] = 1
			continue
		}
		f.begin(s)
		gains[i] = c.E.Memory.Patterns.SynapticGain(syn.Dynamic.Conductance, c.cue(x), f.sensory, func(g k.ContributionGroup) bool { return f.ready(c.E.Memory, g) }, func(frame []k.NodeID) float64 { return c.E.Memory.LocalAlignment(syn.TargetID, frame) })
	}
	return best, a, gains
}
func p2Draw(seed int64, n int, general bool) []p2Input {
	r := rand.New(rand.NewSource(seed))
	out := make([]p2Input, n)
	for i := range out {
		out[i].Context = i % 3
		for j := 0; j < 3; j++ {
			v := .25 + .75*r.Float64()
			if general {
				v = .08 + .16*r.Float64()
				if (i+j)%2 == 0 {
					v = 1.01 + .34*r.Float64()
				}
			}
			out[i].Amplitude[j] = v
		}
	}
	return out
}
func p2Drop(c p2Circuit) func() {
	saved := map[*k.Synapse]*k.ConductanceHistory{}
	for _, n := range c.E.Memory.Registry.Nodes() {
		for _, s := range n.OutboundAll() {
			if s.Dynamic.Conductance != nil {
				saved[s] = s.Dynamic.Conductance
				s.Dynamic.Conductance = nil
			}
		}
	}
	return func() {
		for s, h := range saved {
			s.Dynamic.Conductance = h
		}
	}
}

func TestUNCAPhase2Accumulation(t *testing.T) {
	root := os.Getenv("P2_OUT")
	if root == "" {
		t.Skip("requires P2_OUT")
	}
	if e := os.MkdirAll(root, 0700); e != nil {
		t.Fatal(e)
	}
	primary, held := p2Draw(771002, 240, false), p2Draw(991027, 240, true)
	parent := p2New(false)
	parentFile := filepath.Join(root, "parent.brain.json")
	if err := parent.E.Memory.Save(parentFile); err != nil {
		t.Fatal(err)
	}
	p2Write(t, filepath.Join(root, "primary-inputs.json"), primary)
	p2Write(t, filepath.Join(root, "held-inputs.json"), held)
	raw, e := os.Create(filepath.Join(root, "experiences.jsonl"))
	if e != nil {
		t.Fatal(e)
	}
	defer raw.Close()
	enc := json.NewEncoder(raw)
	out, e := os.Create(filepath.Join(root, "measurements.jsonl"))
	if e != nil {
		t.Fatal(e)
	}
	defer out.Close()
	scores := json.NewEncoder(out)
	samplePoints := map[int]bool{0: true, 1: true, 5: true, 10: true, 25: true, 50: true, 100: true}
	now := time.Unix(1800000000, 0).UTC()
	for run := 0; run < 8; run++ {
		train := p2Draw(int64(34001+run), 100, false)
		for i := range train {
			train[i].Context = (i + run) % 3
		}
		p2Write(t, filepath.Join(root, fmt.Sprintf("train-%d.json", run)), train)
		for _, arm := range []string{"A", "B", "C", "D", "E", "F", "G", "H"} {
			c := parent
			kb := k.NewKnowledgeBase()
			if err := kb.LoadStandalone(parentFile); err != nil {
				t.Fatal(err)
			}
			c.E = NewEngine(kb)
			var mem0 runtime.MemStats
			runtime.ReadMemStats(&mem0)
			started := time.Now()
			measure := func(n int, at time.Time, phase string) {
				before := p2Identity(t, c)
				undo := func() {}
				if arm == "H" {
					undo = p2Drop(c)
				}
				for _, panel := range []struct {
					Name string
					Rows []p2Input
				}{{"primary", primary}, {"held", held}} {
					var decisions []int
					var gs [][]float64
					correct := 0
					for _, x := range panel.Rows {
						b, _, g := c.read(x, at)
						decisions = append(decisions, b)
						gs = append(gs, g)
						if b == x.Context {
							correct++
						}
					}
					if err := scores.Encode(map[string]any{"run": run, "arm": arm, "n": n, "phase": phase, "panel": panel.Name, "correct": correct, "total": len(panel.Rows), "decisions": decisions, "gains": gs}); err != nil {
						t.Fatal(err)
					}
				}
				undo()
				if before != p2Identity(t, c) {
					t.Fatal("probe changed parent")
				}
				b, _ := c.E.Memory.CanonicalJSON()
				st := c.E.SnapshotState()
				receipt, _ := json.Marshal(st.CreditReceipts)
				traceBytes := 0
				for _, r := range st.CreditReceipts {
					v, _ := json.Marshal(r.Pending.Witness)
					traceBytes += len(v)
				}
				var mem runtime.MemStats
				runtime.ReadMemStats(&mem)
				if err := scores.Encode(map[string]any{"resource": true, "run": run, "arm": arm, "n": n, "phase": phase, "brain_bytes": len(b), "receipt_bytes": len(receipt), "witness_bytes": traceBytes, "patterns": len(c.E.Memory.Patterns.All()), "elapsed_ns": time.Since(started).Nanoseconds(), "allocated_bytes": mem.TotalAlloc - mem0.TotalAlloc, "allocations": mem.Mallocs - mem0.Mallocs}); err != nil {
					t.Fatal(err)
				}
				if run == 0 && phase == "immediate" {
					stem := filepath.Join(root, fmt.Sprintf("checkpoint-%s-%03d", arm, n))
					if err := c.E.Memory.Save(stem + ".brain.json"); err != nil {
						t.Fatal(err)
					}
					p2Write(t, stem+".engine.json", st)
					kb := k.NewKnowledgeBase()
					if err := kb.LoadStandalone(stem + ".brain.json"); err != nil {
						t.Fatal(err)
					}
					e := NewEngine(kb)
					e.RestoreState(st)
					copy := c
					copy.E = e
					if p2Identity(t, copy) != p2Identity(t, c) {
						t.Fatal("checkpoint restoration differs")
					}
				}
			}
			measure(0, now, "immediate")
			for i, x := range train {
				at := now.Add(time.Duration(i) * 5 * time.Minute)
				id := fmt.Sprintf("run-%d-%s-%03d", run, arm, i)
				d := NewConvergingTrace(id)
				a, p, status := c.run(x, at, id, d)
				if status.State != "pending" || len(p.Witness.Origins) != 3 {
					t.Fatalf("capture %+v %+v", status, p)
				}
				c.E.remember(id, p)
				direct, _ := c.states(x)
				c.E.ApplyActivityPlasticityWithDynamics(direct, direct, at, k.CurrentDynamics)
				w := p2Physical(x, at)
				if len(w.R) != 1 || len(w.R[0]) != 1 || len(w.O) != 1 {
					t.Fatal("physical shutter did not isolate a payload", w)
				}
				usedWorld := w
				if arm == "E" {
					q := x
					q.Context = (q.Context + 1) % 3
					usedWorld = p2Physical(q, at)
				}
				tr := p2Encoding(arm, usedWorld)
				bound := false
				if arm != "A" {
					actual := map[k.NodeID]float64{}
					for _, f := range tr.Stimulus {
						for _, id := range f {
							actual[id] = 1
						}
					}
					c.E.ApplyActivityPlasticityWithDynamics(actual, actual, at.Add(time.Second), k.CurrentDynamics)
					c.E.Memory.Patterns.LearnOrderedTraceWithEvidence(tr, tr.Stimulus[len(tr.Stimulus)-1][0], .5, .5, k.ExperienceEvidence{ExperienceID: id + "-exposure", Timestamp: at.Add(time.Second), Modality: "physical-observation"})
					if arm != "F" && arm != "G" {
						if !c.E.ConfirmedConsumption(id, p.Output) {
							t.Fatal("missing consumption")
						}
						bound = c.E.ApplyConsequence(id, id+"-feedback", tr, at.Add(time.Second), 1)
						if !bound {
							t.Fatal("binding failed")
						}
					}
				}
				var receipt *DCReceipt
				st := c.E.SnapshotState()
				if bound {
					v := st.CreditReceipts[len(st.CreditReceipts)-1]
					receipt = &v
				}
				var theta []*k.Synapse
				for _, node := range c.E.Memory.Registry.Nodes() {
					theta = append(theta, node.OutboundAll()...)
				}
				if err := enc.Encode(map[string]any{"run": run, "arm": arm, "n": i + 1, "at": at, "input": x, "world": w, "delivered_world": usedWorld, "before_encoding": usedWorld, "after_encoding": tr, "activation": a, "trace": d, "pending": p, "bound": bound, "receipt": receipt, "synapses": theta}); err != nil {
					t.Fatal(err)
				}
				if samplePoints[i+1] {
					measure(i+1, at.Add(2*time.Second), "immediate")
				}
			}
			measure(100, now.Add(100*5*time.Minute+24*time.Hour), "24h")
			// A real, unrelated observation can update native plasticity; no freezing.
			extra := map[k.NodeID]float64{c.Neutral: 1}
			c.E.ApplyActivityPlasticityWithDynamics(extra, extra, now.Add(100*5*time.Minute+25*time.Hour), k.CurrentDynamics)
			measure(100, now.Add(100*5*time.Minute+25*time.Hour), "after-other-context")
			stem := filepath.Join(root, fmt.Sprintf("final-run-%d-%s", run, arm))
			if err := c.E.Memory.Save(stem + ".brain.json"); err != nil {
				t.Fatal(err)
			}
			p2Write(t, stem+".engine.json", c.E.SnapshotState())
			t.Logf("completed run=%d arm=%s", run, arm)
		}
	}
}

func TestUNCAPhase2InformationAudit(t *testing.T) {
	root := os.Getenv("P2_OUT")
	if root == "" {
		t.Skip("requires P2_OUT")
	}
	os.MkdirAll(root, 0700)
	at := time.Unix(1800000000, 0).UTC()
	x := p2Input{Context: 0, Amplitude: [3]float64{.4, .8, .6}}
	a := p2New(false)
	path := filepath.Join(root, "audit-parent.brain.json")
	if err := a.E.Memory.Save(path); err != nil {
		t.Fatal(err)
	}
	b := a
	kb := k.NewKnowledgeBase()
	if err := kb.LoadStandalone(path); err != nil {
		t.Fatal(err)
	}
	b.E = NewEngine(kb)
	_, pa, sa := a.run(x, at, "audit", NewConvergingTrace("audit"))
	_, pb, sb := b.run(x, at, "audit", NewConvergingTrace("audit"))
	if sa.State != "pending" || sb.State != "pending" {
		t.Fatal(sa, sb)
	}
	// Keep complete operational state and group equal. Only stored effect changes.
	pb.Witness.Origins[0].Signed *= .5
	for j := range pb.Witness.Origins[0].Uses {
		pb.Witness.Origins[0].Uses[j].Signed *= .5
	}
	if pa.validateDC("audit") != nil || pb.validateDC("audit") != nil {
		t.Fatal("invalid witness intervention")
	}
	a.E.remember("audit", pa)
	b.E.remember("audit", pb)
	w := p2Physical(x, at)
	tr := p2Encoding("D", w)
	if !a.E.ApplyConsequence("audit", "feedback", tr, at.Add(time.Second), 1) || !b.E.ApplyConsequence("audit", "feedback", tr, at.Add(time.Second), 1) {
		t.Fatal("audit bind failed")
	}
	ca, _ := a.E.Memory.CanonicalJSON()
	cb, _ := b.E.Memory.CanonicalJSON()
	da, aa, ga := a.read(x, at.Add(2*time.Second))
	db, ab, gb := b.read(x, at.Add(2*time.Second))
	if string(ca) != string(cb) || !reflect.DeepEqual(aa, ab) || !reflect.DeepEqual(ga, gb) || da != db {
		t.Fatal("witness magnitude unexpectedly read")
	}
	p2Write(t, filepath.Join(root, "witness-information-audit.json"), map[string]any{"first_pending": pa, "second_pending": pb, "first_receipts": a.E.SnapshotState().CreditReceipts, "second_receipts": b.E.SnapshotState().CreditReceipts, "adaptive_brain_identical": string(ca) == string(cb), "next_state": aa, "gains": ga, "receiver": da})
	// Distinct, fully retained feedback populations can be indistinguishable to a receiver.
	c := p2New(false)
	r := c.Receiver[0]
	f1, f2 := []k.NodeID{c.Context[1]}, []k.NodeID{c.Context[2]}
	v1, v2 := c.E.Memory.LocalAlignment(r, f1), c.E.Memory.LocalAlignment(r, f2)
	if v1 != 0 || v2 != 0 {
		t.Fatal("unexpected untrained projection")
	}
	// Closed form of current v1 conductance for a fixed projection score a.
	var limits []any
	for _, n := range []int{0, 1, 5, 10, 25, 50, 100} {
		a := .6
		limits = append(limits, map[string]any{"n": n, "alignment": a, "gain": (1 + float64(n)*a) / (1 + float64(n))})
	}
	p2Write(t, filepath.Join(root, "learning-signal-audit.json"), map[string]any{"receiver": r, "first_feedback": f1, "second_feedback": f2, "first_alignment": v1, "second_alignment": v2, "distinct_populations": !reflect.DeepEqual(f1, f2), "conductance_curve": limits, "theta_also_includes": "native weights, confidence, cue, temporal group readiness, binding frequencies and stored observation patterns"})
	if math.IsNaN(ga[0]) {
		t.Fatal("nonfinite gain")
	}
}

// A reversible post-baseline intervention identifies why a common physical
// observation can dilute discriminating confirmation under the existing law.
func TestUNCAPhase2CommonProjection(t *testing.T) {
	root := os.Getenv("P2_OUT")
	if root == "" {
		t.Skip("requires completed circuit outputs")
	}
	file, err := os.Create(filepath.Join(root, "common-projection-intervention.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	enc := json.NewEncoder(file)
	for _, n := range []int{5, 10, 25, 50, 100} {
		c := p2New(false)
		stem := filepath.Join(root, fmt.Sprintf("checkpoint-D-%03d", n))
		if err := c.E.Memory.LoadStandalone(stem + ".brain.json"); err != nil {
			t.Fatal(err)
		}
		var st StateSnapshot
		b, err := os.ReadFile(stem + ".engine.json")
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(b, &st); err != nil {
			t.Fatal(err)
		}
		c.E.RestoreState(st)
		at := time.Unix(1800000000, 0).UTC().Add(time.Duration(n-1)*5*time.Minute + 2*time.Second)
		before := p2Identity(t, c)
		for _, cut := range []bool{false, true} {
			undo := func() {}
			if cut {
				saved := map[*k.ConceptNode][]*k.Synapse{}
				for _, id := range c.Receiver {
					node := c.E.Memory.Registry.GetByID(id)
					saved[node] = slices.Clone(node.Synapses[c.Detector])
					delete(node.Synapses, c.Detector)
				}
				undo = func() {
					for node, v := range saved {
						node.Synapses[c.Detector] = v
					}
				}
			}
			var rows []any
			correct := 0
			for _, x := range p2Draw(991027, 240, true) {
				choice, state, gain := c.read(x, at)
				if choice == x.Context {
					correct++
				}
				rows = append(rows, map[string]any{"input": x, "choice": choice, "state": state, "gain": gain})
			}
			if err := enc.Encode(map[string]any{"n": n, "projection_removed": cut, "correct": correct, "total": len(rows), "rows": rows}); err != nil {
				t.Fatal(err)
			}
			undo()
			if before != p2Identity(t, c) {
				t.Fatal("projection intervention failed to restore")
			}
		}
	}
}

func TestUNCAPhase2SignalProjectionCollision(t *testing.T) {
	root := os.Getenv("P2_OUT")
	if root == "" {
		t.Skip("requires circuit parent")
	}
	at := time.Unix(1800000000, 0).UTC()
	x := p2Input{Context: 0, Amplitude: [3]float64{.4, .8, .6}}
	var states []map[k.NodeID]float64
	var gains [][]float64
	var evidence []any
	var brains [][]byte
	for _, which := range []int{1, 2} {
		c := p2New(false)
		if err := c.E.Memory.LoadStandalone(filepath.Join(root, "audit-parent.brain.json")); err != nil {
			t.Fatal(err)
		}
		_, pending, status := c.run(x, at, "collision", NewConvergingTrace("collision"))
		if status.State != "pending" {
			t.Fatal(status)
		}
		c.E.remember("collision", pending)
		feedback := &k.ObservationTrace{Stimulus: [][]k.NodeID{{c.Context[which]}}}
		if !c.E.ApplyConsequence("collision", "actual-feedback", feedback, at.Add(time.Second), 1) {
			t.Fatal("collision binding failed")
		}
		_, state, gain := c.read(x, at.Add(2*time.Second))
		states = append(states, state)
		gains = append(gains, gain)
		b, err := c.E.Memory.CanonicalJSON()
		if err != nil {
			t.Fatal(err)
		}
		brains = append(brains, b)
		evidence = append(evidence, map[string]any{"feedback": feedback, "pending": pending, "receipt": c.E.SnapshotState().CreditReceipts, "next_state": state, "gains": gain})
	}
	if !reflect.DeepEqual(states[0], states[1]) || !reflect.DeepEqual(gains[0], gains[1]) || string(brains[0]) == string(brains[1]) {
		t.Fatal("failed projection-collision contract")
	}
	p2Write(t, filepath.Join(root, "signal-projection-collision.json"), map[string]any{"stored_observations_differ": true, "conductance_and_propagation_identical": true, "evidence": evidence, "scope": "same existing local projection; not a proof that all Brain histories or later cues are indistinguishable"})
}

func BenchmarkUNCAPhase2Propagation(b *testing.B) {
	root := os.Getenv("P2_OUT")
	if root == "" {
		b.Skip("requires measured checkpoints")
	}
	for _, n := range []int{0, 100} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			c := p2New(false)
			stem := filepath.Join(root, fmt.Sprintf("checkpoint-D-%03d", n))
			if err := c.E.Memory.LoadStandalone(stem + ".brain.json"); err != nil {
				b.Fatal(err)
			}
			x := p2Input{Context: 0, Amplitude: [3]float64{.4, .8, .6}}
			at := time.Unix(1800000000, 0).UTC().Add(time.Duration(n) * 5 * time.Minute)
			s, cf := c.states(x)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				c.E.previewAdvance(s, cf, at, 1, true, newFlow(c.E.Memory.Patterns, c.cue(x), false))
			}
		})
	}
}

func BenchmarkUNCAPhase2Binding(b *testing.B) {
	root := os.Getenv("P2_OUT")
	if root == "" {
		b.Skip("requires measured checkpoints")
	}
	for _, n := range []int{0, 100} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			c := p2New(false)
			stem := filepath.Join(root, fmt.Sprintf("checkpoint-D-%03d", n))
			if err := c.E.Memory.LoadStandalone(stem + ".brain.json"); err != nil {
				b.Fatal(err)
			}
			x := p2Input{Context: 0, Amplitude: [3]float64{.4, .8, .6}}
			at := time.Unix(1800000000, 0).UTC().Add(time.Duration(n) * 5 * time.Minute)
			g := k.ContributionGroup{}
			for i := 0; i < 3; i++ {
				g.Edges = append(g.Edges, k.ConductedEdge{Source: c.Source[i], Target: c.Receiver[i]})
			}
			tr := p2Encoding("D", p2Physical(x, at))
			out := append(slices.Clone(c.Receiver[:]), c.Detector)
			cue := c.cue(x)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if !c.E.Memory.BindConsequence(g, cue, tr, out, at, "benchmark-binding", 1) {
					b.Fatal("binding failed")
				}
			}
		})
	}
}

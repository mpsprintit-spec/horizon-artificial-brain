package activation

import (
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"testing"
	"time"
)

func TestDCLimits(t *testing.T) {
	now := time.Unix(1720000000, 0).UTC()
	kb := k.NewKnowledgeBase()
	x := kb.Store("source")
	y := kb.Store("receiver")
	kb.Connect(x, y, .5, 1, false)
	kb.Connect(y, x, .5, 1, false)
	e := NewEngine(kb)
	trace := NewDCTrace("steps", false, nil)
	e.DCCT = trace
	trace.start()
	a := map[k.NodeID]float64{x.ID: .8, y.ID: .5}
	e.advance(a, a, now, 64)
	if !trace.Complete || trace.Steps != 64 {
		t.Fatal(trace.Issues)
	}
	e.advance(a, a, now, 1)
	if trace.Complete || len(trace.Issues) == 0 {
		t.Fatal("unmarked step overflow")
	}
	trace = NewDCTrace("pulses", false, nil)
	trace.start()
	step := trace.beginStep(now, nil)
	edge := k.ConductedEdge{Source: x.ID, Target: y.ID}
	for n := 0; n < maxRecordedPulses; n++ {
		step.pulse(edge, 1, 1, 1, 1, 1, 1, .55)
	}
	if !trace.Complete || trace.Count != maxRecordedPulses {
		t.Fatal("early pulse limit")
	}
	p, c := step.pulse(edge, 1, 1, .45, .6, .45, .6, .55)
	if p != .45 || c != .6 || trace.Complete || len(trace.Issues) == 0 {
		t.Fatal("pulse overflow changed channels or went unmarked")
	}
	// Exercise the actual capture boundary with a constructed large fan-in record.
	for _, n := range []int{1024, 1025} {
		d := NewDCTrace("address", true, nil)
		d.Frames = []DCFrame{{Name: "activation", Step: 0}}
		d.Steps = 2
		consumer := DCPulse{Address: DCAddress{Episode: "address", At: now, Step: 1, K: n + 1, Phase: "prediction", Edge: edge}, Signed: dcConstant(1)}
		for i := 1; i <= n; i++ {
			from := k.ConductedEdge{Source: k.NodeID(i + 10), Target: x.ID}
			d.Events = append(d.Events, DCPulse{Address: DCAddress{Episode: "address", At: now, K: i, Phase: "stimulus", Edge: from}, Signed: dcConstant(.5)})
			key := singleton(i, DCBoth)
			d.Groups[key] = DCGroup{Members: []int{i}, Mode: DCBoth}
			consumer.Signed.put(key, .2)
		}
		d.Events = append(d.Events, consumer)
		q, s := d.forwardCredit(Request{ContributionID: "address", Now: now}, &k.ObservationTrace{Stimulus: [][]k.NodeID{{x.ID}}})
		if n == 1024 && (s.State != "pending" || len(q.Group.Edges) != n) {
			t.Fatal("capacity rejected", s)
		}
		if n > 1024 && (s.State != "incomplete" || len(s.Issues) == 0 || len(q.Group.Edges) != 0) {
			t.Fatal("partial group admitted", s)
		}
	}
	e.DCCT = nil
	for i := 0; i < 8; i++ {
		id := fmt.Sprint(i)
		if err := e.CheckContribution(id, DCUse, "", now); err != nil {
			t.Fatal(err)
		}
		e.remember(id, PendingContribution{At: now, Group: k.ContributionGroup{Edges: []k.ConductedEdge{edge}}})
	}
	if e.CheckContribution("ninth", DCUse, "", now) == nil || e.CheckContribution("ninth", DCUse, "", now.Add(creditWindow+1)) != nil {
		t.Fatal("pending bound")
	}
	for _, age := range []time.Duration{0, time.Nanosecond, creditWindow, creditWindow + 1} {
		got := e.CheckContribution("f", "", "1", now.Add(age)) == nil
		if got != (age > 0 && age <= creditWindow) {
			t.Fatal("time boundary", age)
		}
	}
	t.Log("step 64/65; pulse 65536/65537; address 1024/1025; pending 8/9; 0, 1ns, 2min, 2min+1ns")
}

func TestDCSmallAndCollective(t *testing.T) {
	// A nonzero increment after a native inhibitory cancellation reaches a
	// downstream target even when all three levels stay below the rank gate.
	for _, complement := range []bool{false, true} {
		run := func(mask int) float64 {
			kb := k.NewKnowledgeBase()
			a := kb.Store("a")
			b := kb.Store("b")
			c := kb.Store("c")
			mid := kb.Store("m")
			dst := kb.Store("d")
			kb.Connect(a, mid, .001, 1, false)
			kb.Connect(b, mid, .001, 1, false)
			if complement {
				kb.Connect(c, mid, .0025, 1, true)
			}
			kb.Connect(mid, dst, .8, 1, false)
			e := NewEngine(kb)
			d := NewDCTrace("minor", false, nil)
			e.DCCT = d
			d.start()
			at := time.Unix(1700000000, 0).UTC()
			d.Cuts = map[DCAddress]DCMode{}
			for i, x := range []*k.ConceptNode{a, b} {
				if mask&(1<<i) != 0 {
					d.Cuts[DCAddress{Episode: "minor", At: at, K: i + 1, Phase: "stimulus", Edge: k.ConductedEdge{Source: x.ID, Target: mid.ID}}] = DCAmplitude
				}
			}
			state := map[k.NodeID]float64{a.ID: 1, b.ID: 1, c.ID: 1}
			final, _ := e.advance(state, state, at, 2)
			return final[dst.ID]
		}
		a, b, c, d := run(0), run(1), run(2), run(3)
		t.Logf("complement=%t intact=%g minus-a=%g minus-b=%g minus-both=%g", complement, a, b, c, d)
		if !(a > 0 && a < .001 && d == 0) || complement && (b != 0 || c != 0) || !complement && (b <= 0 || c <= 0) {
			t.Fatal("unexpected small-pulse interaction")
		}
	}
}

func TestDCExpiryIsVisible(t *testing.T) {
	e := NewEngine(k.NewKnowledgeBase())
	now := time.Unix(1720000000, 0).UTC()
	e.remember("one", PendingContribution{At: now, Witness: &DCWitness{Origins: []DCOrigin{{}}}, Group: k.ContributionGroup{Edges: []k.ConductedEdge{{Source: 1, Target: 2}}}})
	e.remember("two", PendingContribution{At: now.Add(creditWindow + 1)})
	s := e.SnapshotState()
	if len(s.Expired) != 1 || s.Expired[0].Episode != "one" || s.Expired[0].OriginCount != 1 || len(s.Pending) != 0 {
		t.Fatal("missing expiry notice")
	}
	next := NewEngine(k.NewKnowledgeBase())
	next.RestoreState(s)
	if next.SnapshotState().Expired[0] != s.Expired[0] {
		t.Fatal("lost expiry")
	}
}

func TestDCAutomaticConvergence(t *testing.T) {
	for _, c := range dcPanel {
		d := NewConvergingTrace(c.name)
		dcRunCircuit(c, d)
		groups := 0
		for key, g := range d.Groups {
			if key >= 0 || len(g.Members) < 2 {
				continue
			}
			groups++
			oracle := NewDCTrace(c.name, false, nil)
			oracle.Cuts = map[DCAddress]DCMode{}
			for _, m := range g.Members {
				oracle.Cuts[d.Events[m-1].Address] = g.Mode
			}
			dcRunCircuit(c, oracle)
			for j, f := range d.Frames {
				for id, v := range f.Field.A {
					err := v.V - oracle.Frames[j].Field.A[id].V - v.D[key]
					if err < -1e-10 || err > 1e-10 {
						t.Fatal(c.name, "automatic group mismatch", err)
					}
				}
			}
		}
		if (!c.apart && groups != 3) || (c.apart && groups != 0) {
			t.Fatal(c.name, groups)
		}
	}
}

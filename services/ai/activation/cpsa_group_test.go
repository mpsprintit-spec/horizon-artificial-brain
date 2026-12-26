package activation

import (
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

// A controlled circuit exercises real saturating inhibition and max confidence.
// It supplies no capability oracle and never changes an authentic checkpoint.
func cpsJointCircuit(d *DCTrace) (*Engine, Request, *k.ObservationTrace, k.NodeID, k.NodeID, map[k.NodeID]float64, map[k.NodeID]float64) {
	kb := k.NewKnowledgeBase()
	a := kb.Store("a")
	b := kb.Store("b")
	m := kb.Store("m")
	y := kb.Store("y")
	z := kb.Store("z")
	kb.Connect(a, m, 1, 1, true)
	kb.Connect(b, m, 1, 1, true)
	kb.Connect(m, y, .8, 1, false)
	e := NewEngine(kb)
	e.DCCT = d
	d.start()
	now := time.Unix(1720000000, 0).UTC()
	state := map[k.NodeID]float64{a.ID: 1, b.ID: 1, m.ID: .2}
	conf := map[k.NodeID]float64{a.ID: .8, b.ID: .8, m.ID: .1}
	x, c := e.advance(state, conf, now, 1)
	d.frame("activation", x, c)
	d.phase("prediction", false)
	x, c = e.advance(x, c, now, 1)
	d.frame("prediction", x, c)
	cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{{a.ID, b.ID}}}
	return e, Request{Now: now, ContributionID: "joint-only"}, cue, m.ID, z.ID, state, conf
}
func TestCPSJointNative(t *testing.T) {
	d := NewConvergingTrace("joint-only")
	e, req, cue, target, other, state, conf := cpsJointCircuit(d)
	p, status := d.forwardCredit(req, cue)
	if status.State != "pending" || len(p.Witness.Joint) == 0 {
		t.Fatal(status)
	}
	for _, o := range p.Witness.Origins {
		if len(o.Uses) != 0 {
			t.Fatal("fixture has individual effect")
		}
	}
	plain := NewDCTrace("joint-only", true, nil)
	_, _, _, _, _, _, _ = cpsJointCircuit(plain)
	_, s := plain.forwardCredit(req, cue)
	if s.State == "pending" {
		t.Fatal("individual-only control bound a joint-only event")
	}
	for key, g := range d.Groups {
		if key >= 0 {
			continue
		}
		alt := NewDCTrace("joint-only", false, nil)
		alt.Cuts = map[DCAddress]DCMode{}
		for _, m := range g.Members {
			alt.Cuts[d.Events[m-1].Address] = g.Mode
		}
		cpsJointCircuit(alt)
		for j, f := range d.Frames {
			for _, fields := range [][2]DCVector{{f.Field.A, alt.Frames[j].Field.A}, {f.Field.C, alt.Frames[j].Field.C}} {
				for id, v := range fields[0] {
					if math.Abs(v.V-fields[1][id].V-v.D[key]) > 1e-10 {
						t.Fatal("independent group intervention differs")
					}
				}
			}
		}
	}
	var results []any
	for _, swap := range []bool{false, true} {
		e, req, cue, target, other, state, conf = cpsJointCircuit(NewConvergingTrace("joint-only"))
		p, status = e.DCCT.forwardCredit(req, cue)
		e.DCCT = nil
		e.remember(req.ContributionID, p)
		observed := target
		if swap {
			observed = other
		}
		outcome := &k.ObservationTrace{Stimulus: [][]k.NodeID{{observed}}}
		if !e.ConfirmedConsumption(req.ContributionID, p.Output) || !e.ApplyConsequence(req.ContributionID, "feedback", outcome, req.Now.Add(time.Second), 1) {
			t.Fatal("joint-only consequence unbound")
		}
		refs := map[k.ConductanceRef]bool{}
		for _, edge := range p.Group.Edges {
			syn := e.Memory.ConductedSynapse(edge)
			if syn.Dynamic.Conductance == nil || len(syn.Dynamic.Conductance.Refs) != 1 {
				t.Fatal("missing unique group reference")
			}
			refs[syn.Dynamic.Conductance.Refs[0]] = true
		}
		if len(refs) != 1 {
			t.Fatal("joint effect duplicated as separate observations")
		}
		snapshot := e.SnapshotState()
		if len(snapshot.CreditReceipts) != 1 || snapshot.ValidateDC(map[string]uint64{"joint-only": 1, "feedback": 2}) != nil {
			t.Fatal("invalid receipt")
		}
		// A low-amplitude probe escapes saturation and reads learned conductance.
		for _, id := range cue.Stimulus[0] {
			state[id] = .1
		}
		before, _ := e.previewAdvance(state, conf, req.Now.Add(2*time.Second), 1, true, newFlow(e.Memory.Patterns, cue, false))
		for _, edge := range p.Group.Edges {
			e.Memory.ConductedSynapse(edge).Dynamic.Conductance = nil
		}
		ablated, _ := e.previewAdvance(state, conf, req.Now.Add(2*time.Second), 1, true, newFlow(e.Memory.Patterns, cue, false))
		if swap && before[target] == ablated[target] {
			t.Fatal("group binding has no operational influence")
		}
		results = append(results, map[string]any{"swapped": swap, "target": target, "state": before, "ablated": ablated, "receipt": snapshot.CreditReceipts})
	}
	out := os.Getenv("CPS_LAB_OUT")
	if out != "" {
		f, err := os.Create(filepath.Join(out, "joint-native.json"))
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if err = json.NewEncoder(f).Encode(results); err != nil {
			t.Fatal(err)
		}
	}
	t.Log("joint-only native capture, direct intervention, shared reference, consequence and ablation")
}

func BenchmarkDCCapture(b *testing.B) {
	for _, n := range []int{2, 8, 32} {
		for _, mode := range []string{"individual", "joint", "joint-json"} {
			kb := k.NewKnowledgeBase()
			mid := kb.Store("m")
			dst := kb.Store("dst")
			kb.Connect(mid, dst, .8, 1, false)
			state, conf := map[k.NodeID]float64{}, map[k.NodeID]float64{}
			var pop []k.NodeID
			for i := 0; i < n; i++ {
				u := kb.Store(fmt.Sprint(i))
				kb.Connect(u, mid, .6, 1, false)
				state[u.ID] = 1
				conf[u.ID] = .8
				pop = append(pop, u.ID)
			}
			e := NewEngine(kb)
			cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{pop}}
			req := Request{Now: time.Unix(1720000000, 0).UTC(), ContributionID: "bench"}
			b.Run(fmt.Sprint(n, "/", mode), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					d := NewDCTrace("bench", true, nil)
					if mode != "individual" {
						d = NewConvergingTrace("bench")
					}
					e.DCCT = d
					d.start()
					x, c := e.advance(state, conf, req.Now, 1)
					d.frame("activation", x, c)
					d.phase("prediction", false)
					x, c = e.advance(x, c, req.Now, 1)
					d.frame("prediction", x, c)
					p, s := d.forwardCredit(req, cue)
					if s.State != "pending" {
						b.Fatal(s)
					}
					if mode == "joint-json" {
						if _, err := json.Marshal(p); err != nil {
							b.Fatal(err)
						}
					}
				}
			})
		}
	}
}

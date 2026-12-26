package activation

import (
	"encoding/json"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"os"
	"testing"
	"time"
)

type dcCircuit struct {
	name                string
	wa, wb, start       float64
	ia, ib, apart, loop bool
}

var dcPanel = []dcCircuit{
	{name: "disconnected-branch", wa: .75, wb: .8, apart: true},
	{name: "small-pulse", wa: .001, wb: .8, start: .244},
	{name: "complement", wa: .55, wb: .6, start: .05},
	{name: "redundant-inhibition", wa: 1, wb: 1, start: .2, ia: true, ib: true},
	{name: "signed-cancellation", wa: .44, wb: .8, start: .5, ib: true},
	{name: "saturation", wa: 1, wb: 1, start: 1},
	{name: "recurrent", wa: .75, wb: .9, start: .3, loop: true},
}

func dcRunCircuit(c dcCircuit, d *DCTrace) (map[k.NodeID]float64, map[k.NodeID]float64, k.NodeID) {
	kb := k.NewKnowledgeBase()
	a := kb.Store("a")
	b := kb.Store("b")
	mid := kb.Store("mid")
	out := kb.Store("out")
	side := kb.Store("side")
	now := time.Unix(1720000000, 0).UTC()
	kb.Connect(a, mid, c.wa, 1, c.ia)
	target := mid
	if c.apart {
		target = side
	}
	kb.Connect(b, target, c.wb, 1, c.ib)
	kb.Connect(mid, out, .8, 1, false)
	if c.loop {
		kb.Connect(mid, mid, .7, 1, false)
	}
	e := NewEngine(kb)
	e.DCCT = d
	d.start()
	x := map[k.NodeID]float64{a.ID: 1, b.ID: 1, mid.ID: c.start}
	cf := map[k.NodeID]float64{a.ID: .8, b.ID: .8, mid.ID: .1}
	x, cf = e.advance(x, cf, now, 1)
	d.frame("local", x, cf)
	d.phase("next", false)
	x, cf = e.advance(x, cf, now, 1)
	d.frame("used", x, cf)
	if c.loop {
		x, cf = e.advance(x, cf, now.Add(time.Second), 1)
		d.frame("later", x, cf)
	}
	return x, cf, out.ID
}
func TestDCControlled(t *testing.T) {
	out := os.Getenv("DC_OUT")
	if out == "" {
		out = t.TempDir()
	}
	file, err := os.Create(out + "/controlled.jsonl")
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	enc := json.NewEncoder(file)
	for _, c := range dcPanel {
		groups := []DCGroup{{[]int{1, 2}, DCAmplitude}, {[]int{1, 2}, DCConfidence}, {[]int{1, 2}, DCBoth}}
		base := NewDCTrace(c.name, true, groups)
		_, _, out := dcRunCircuit(c, base)
		for key, group := range base.Groups {
			alt := NewDCTrace(c.name, false, nil)
			alt.Cuts = map[DCAddress]DCMode{}
			for _, n := range group.Members {
				alt.Cuts[base.Events[n-1].Address] = group.Mode
			}
			dcRunCircuit(c, alt)
			if len(base.Frames) != len(alt.Frames) || len(base.Events) != len(alt.Events) {
				t.Fatalf("scope diverged: %s", c.name)
			}
			if err := enc.Encode(map[string]any{"circuit": c.name, "key": key, "group": group, "out": out, "base": base.Frames, "other": alt.Frames, "events": base.Events, "other_events": alt.Events}); err != nil {
				t.Fatal(err)
			}
			for j, f := range base.Frames {
				for i, vs := range []DCVector{f.Field.A, f.Field.C} {
					other := []DCVector{alt.Frames[j].Field.A, alt.Frames[j].Field.C}[i]
					for id, v := range vs {
						if math.Abs((v.V-other[id].V)-v.D[key]) > 1e-10 {
							t.Fatalf("%s %v %s/%d/%d got %g measured %g", c.name, group, f.Name, id, i, v.D[key], v.V-other[id].V)
						}
					}
				}
			}
		}
	}
}
func BenchmarkDCNative(b *testing.B) {
	for _, mode := range []string{"off", "record", "estimate", "joint"} {
		b.Run(mode, func(b *testing.B) {
			kb := k.NewKnowledgeBase()
			x := kb.Store("x")
			y := kb.Store("y")
			kb.Connect(x, y, .7, 1, false)
			kb.Connect(y, x, .8, 1, true)
			e := NewEngine(kb)
			state := map[k.NodeID]float64{x.ID: .7, y.ID: .3}
			conf := map[k.NodeID]float64{x.ID: .4, y.ID: .6}
			now := time.Unix(1720000000, 0).UTC()
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if mode != "off" {
					e.DCCT = NewDCTrace("bench", mode == "estimate", nil)
					if mode == "joint" {
						e.DCCT = NewConvergingTrace("bench")
					}
					e.DCCT.start()
				}
				e.advance(state, conf, now, 2)
			}
		})
	}
}

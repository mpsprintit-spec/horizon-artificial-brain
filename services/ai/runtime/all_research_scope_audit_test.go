//go:build horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"sort"
	"testing"
)

type groupScopeAudit struct {
	Prototype []float64                        `json:"prototype"`
	Scope     struct{ Modality, Field string } `json:"projection_scope"`
	Units     []struct {
		ID k.NodeID `json:"node_id"`
	} `json:"units"`
}

func TestResearchSelfCoverageFrozen(t *testing.T) {
	s := longSetup(t)
	cp := reuseCheckpoint(t, s, 81951)
	r := l1Load(t, cp)
	o := l1Load(t, cp)
	if r.LastSequence() != 81951 {
		t.Fatal("wrong branch")
	}
	f := sfNativeIDs(t, r, s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1")), s)
	g := dpGraphOf(r, f)
	b := continuationBytes(t, r)
	ob := continuationBytes(t, o)
	z, e := r.brain.CanonicalJSON()
	s1Check(t, e)
	var raw struct {
		Groups []groupScopeAudit `json:"populations"`
		Units  []struct {
			ID k.NodeID `json:"id"`
		} `json:"neural_units"`
	}
	s1Check(t, json.Unmarshal(z, &raw))
	if len(raw.Groups) != 188 || len(raw.Units) != 438 {
		t.Fatal("wrong inventory", len(raw.Groups), len(raw.Units))
	}
	emit := func(m map[string]any) { z, e := json.Marshal(m); s1Check(t, e); fmt.Printf("COVERAGE %s\n", z) }
	r.brain.RLock()
	reserved := r.brain.NativeOwnershipLocked()
	r.brain.RUnlock()
	eligible := []k.NodeID{}
	for _, u := range raw.Units {
		if !reserved.Has(u.ID) {
			eligible = append(eligible, u.ID)
		}
	}
	sort.Slice(eligible, func(i, j int) bool { return eligible[i] < eligible[j] })
	emit(map[string]any{"kind": "setup", "sequence": r.LastSequence(), "eligible": eligible, "registered_groups": len(raw.Groups), "neurons": len(raw.Units)})
	ref := map[k.NodeID]float64{}
	for _, p := range f.Pop {
		for _, id := range p {
			ref[id] = .3
		}
	}
	q := r.brain.DirectHandoffQuery(dpQ)
	if len(q) != 4 {
		t.Fatal("existing local predictor is missing")
	}
	for j, p := range raw.Groups {
		ids := []k.NodeID{}
		n := 0
		for _, u := range p.Units {
			ids = append(ids, u.ID)
			if !reserved.Has(u.ID) {
				n++
			}
		}
		// Existing symbol only: resolving a head does not supply that group's state as target.
		ans := r.brain.DirectHandoffQuery(p.Prototype)
		field := p.Scope.Field
		if field == "" {
			field = "historic"
		}
		emit(map[string]any{"kind": "group", "index": j, "ids": ids, "physical_model_eligible": n, "field": field, "query_match": ans})
	}
	led, e := os.Create(filepath.Join(s.Root, "out", "research-locked.jsonl"))
	s1Check(t, e)
	defer led.Close()
	le := json.NewEncoder(led)
	local := func(st map[k.NodeID]float64, a int) map[k.NodeID]float64 {
		y := map[k.NodeID]float64{}
		for _, id := range eligible {
			in := dpInput(g, st, id, a, false)
			if in.Sequence[0][0] == 0 && in.Sequence[0][1] == 0 && in.Sequence[0][2] == 0 {
				continue
			}
			y[id] = 2 * sfRead(t, r, q, in)
		}
		return y
	}
	rr := rand.New(rand.NewSource(45120529))
	for i := 0; i < 96; i++ {
		a := i % 2
		x := sfCase{Initial: a, PreviousAction: -1, HistoryAction: -1, State: map[k.NodeID]float64{}}
		for _, p := range f.Pop {
			v := .06 + .53*rr.Float64()
			for _, id := range p {
				x.State[id] = v
			}
		}
		donor := eligible[(i/2)%len(eligible)]
		x.State[donor] = math.Min(.85, x.State[donor]+.13)
		p1 := local(x.State, a)
		p2 := local(p1, a)
		p3 := local(p2, a)
		projected := []map[k.NodeID]float64{p1, p3}
		fun := func(m map[k.NodeID]float64) []float64 {
			u := x
			u.State = m
			f1 := sfS1(t, f, r, u, a)
			return append(append([]float64(nil), f1...), sfS2(t, f, r, u, a, f1))
		}
		fp := func(history []map[k.NodeID]float64) [][]float64 {
			out := [][]float64{}
			for _, v := range history {
				out = append(out, fun(v))
			}
			return out
		}
		fv := fp(projected)
		base := fun(x.State)
		s1Check(t, le.Encode(map[string]any{"id": i, "action": a, "initial": x.State, "projected": projected, "functions_predicted": fv, "functions_persistence": base}))
		s1Check(t, led.Sync())
		y1 := sfOperate(t, o, f, x.State, a)
		y2 := sfOperate(t, o, f, y1, a)
		y3 := sfOperate(t, o, f, y2, a)
		yy := []map[k.NodeID]float64{y1, y3}
		emit(map[string]any{"kind": "case", "id": i, "actual": yy, "functions_actual": fp(yy)})
	}
	rb, oo := continuationBytes(t, r), continuationBytes(t, o)
	for _, v := range []struct {
		before, after []byte
		name          string
	}{{b, rb, "reader"}, {ob, oo, "observer"}} {
		if !bytes.Equal(v.before, v.after) {
			s1Check(t, os.WriteFile(filepath.Join(s.Root, "out", v.name+"-before.json"), v.before, 0600))
			s1Check(t, os.WriteFile(filepath.Join(s.Root, "out", v.name+"-after.json"), v.after, 0600))
		}
	}
	emit(map[string]any{"kind": "integrity", "reader_exact": bytes.Equal(b, rb), "observer_exact": bytes.Equal(ob, oo)})
}

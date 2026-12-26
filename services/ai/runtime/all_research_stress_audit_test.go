//go:build horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"

	"os"
	"path/filepath"
	"sort"
	"testing"
)

type groupScopeStressAudit struct {
	Prototype []float64                        `json:"prototype"`
	Scope     struct{ Modality, Field string } `json:"projection_scope"`
	Units     []struct {
		ID k.NodeID `json:"node_id"`
	} `json:"units"`
}

func TestResearchSelfStressFrozen(t *testing.T) {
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
		Groups []groupScopeStressAudit `json:"populations"`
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
	led, e := os.Create(filepath.Join(s.Root, "out", "stress-locked.jsonl"))
	s1Check(t, e)
	defer led.Close()
	le := json.NewEncoder(led)
	for j, p := range raw.Groups {
		for a := 0; a < 2; a++ {
			for h0 := 0; h0 < 2; h0++ {
				st := map[k.NodeID]float64{}
				for _, group := range f.Pop {
					for _, id := range group {
						st[id] = .23 + float64(h0)*.17
					}
				}
				before, pred := []float64{}, []float64{}
				for h, u := range p.Units {
					st[u.ID] = .18 + float64(h0)*.27 + float64(h%3)*.03
				}
				for _, u := range p.Units {
					before = append(before, st[u.ID])
					pred = append(pred, 2*sfRead(t, r, q, dpInput(g, st, u.ID, a, false)))
				}
				id := j*4 + a*2 + h0
				s1Check(t, le.Encode(map[string]any{"id": id, "group": j, "action": a, "before": before, "pred": pred}))
				s1Check(t, led.Sync())
				end := sfOperate(t, o, f, st, a)
				actual := []float64{}
				for _, u := range p.Units {
					actual = append(actual, end[u.ID])
				}
				emit(map[string]any{"kind": "stress", "id": id, "group": j, "actual": actual})
			}
		}
	}
	rb, oo := continuationBytes(t, r), continuationBytes(t, o)
	for _, v := range []struct {
		before, after []byte
		name          string
	}{{b, rb, "reader"}, {ob, oo, "observer"}} {
		if !bytes.Equal(v.before, v.after) {
			s1Check(t, os.WriteFile(filepath.Join(s.Root, "out", "stress-"+v.name+"-before.json"), v.before, 0600))
			s1Check(t, os.WriteFile(filepath.Join(s.Root, "out", "stress-"+v.name+"-after.json"), v.after, 0600))
		}
	}
	emit(map[string]any{"kind": "integrity", "reader_exact": bytes.Equal(b, rb), "observer_exact": bytes.Equal(ob, oo)})
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"os"
	"testing"
	"time"
)

func TestUnifiedTrace(t *testing.T) {
	d := os.Getenv("UC_DIR")
	if d == "" {
		t.Skip()
	}
	var pop map[string][]k.NodeID
	s1Read(t, d+"/pop.json", &pop)
	ids := map[k.NodeID]bool{}
	for _, group := range pop {
		for _, id := range group {
			ids[id] = true
		}
	}
	r := uncaLoad(t, os.Getenv("UC_START"))
	f, err := os.Create(d + "/transactions.jsonl")
	s1Check(t, err)
	defer f.Close()
	enc := json.NewEncoder(f)
	type vector [5]float64
	prev := map[string]vector{}
	for _, seg := range []string{"growth", "extended", "measured"} {
		events, err := readEventSegment(d+"/"+seg+".wal", r.LastSequence()+1)
		s1Check(t, err)
		for j, ev := range events {
			start := time.Now()
			steps := r.activation.Microsteps()
			s1Check(t, replayEventLogFromSequence(r, events[j:j+1], ev.Sequence))
			elapsed := time.Since(start)
			delta := map[string][2]vector{}
			save := func(key string, x vector) {
				if old, ok := prev[key]; !ok || old != x {
					delta[key] = [2]vector{old, x}
					prev[key] = x
				}
			}
			for id := range ids {
				n := r.brain.Registry.GetByID(id)
				if n == nil {
					continue
				}
				save(fmt.Sprint("node/", id), vector{n.Activation, n.Threshold, float64(n.Frequency), n.Importance, n.Plasticity})
				for _, s := range n.OutboundAll() {
					if s != nil && ids[s.TargetID] {
						save(fmt.Sprint("edge/", id, "/", s.TargetID, "/", s.Kind, "/", s.Inhibitory), vector{s.Weight, s.Confidence, s.Dynamic.Eligibility, float64(s.Frequency), s.Activation})
					}
				}
			}
			for _, p := range r.brain.Patterns.All() {
				for _, id := range p.Members {
					if ids[id] {
						save(fmt.Sprint("pattern/", p.ID), vector{p.Weight, p.Confidence, float64(p.Frequency), float64(len(p.Evidence))})
						break
					}
				}
			}
			s1Check(t, enc.Encode(map[string]any{"first": ev.Sequence, "last": r.LastSequence(), "type": ev.Type, "ns": elapsed.Nanoseconds(), "steps": r.activation.Microsteps() - steps, "activation": r.activation.SnapshotState(), "changes": delta}))
		}
	}
	if u2Snapshot(t, r) != u2Snapshot(t, uncaLoad(t, d+"/measured.json")) {
		t.Fatal("trace divergence")
	}
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

func ucBytes(t *testing.T, v any) []byte {
	t.Helper()
	b, e := json.Marshal(v)
	s1Check(t, e)
	return b
}

func TestUniversalCreditAuthentic(t *testing.T) {
	e := thoughtSetup(t)
	path := filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json")
	b, err := os.ReadFile(path)
	s1Check(t, err)
	if fmt.Sprintf("%x", sha256.Sum256(b)) != "acfdb8eaa2829a39c56a13402f1db050caa9d25b815a6f683a73f53a4d6cd08a" {
		t.Fatal("bad authentic checkpoint")
	}
	base := l1Load(t, path)
	// Grounding as ordinary experimental input, no parameter/set-weight writes.
	p := odInit(t, e, base)
	pre := filepath.Join(os.Getenv("UC_OUT"), "before.json")
	s1Check(t, base.Checkpoint(pre))
	frame := handFrame{.25, -.5, .1, .2}
	var summaries []map[string]any
	var allReceipts []ucReceipt
	var firstIDs map[int][]k.NodeID
	for armN, arm := range []string{"factual", "exchanged", "trigger-only"} {
		r := l1Load(t, pre)
		c := ucNew(r)
		before := propSize(r)
		or := map[int][]k.NodeID{}
		var accepted, rejected, opaqueOK, firstSame, effectKnown, sampledGeneralization, distinctNew int
		var updateTimes []int64
		beforeJSON, err := r.brain.CanonicalJSON()
		s1Check(t, err)
		var elapsed time.Duration
		var firstAfter []*k.PredictionAssessment
		for j, port := range []int{0, 2} {
			cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{e.s.P[port]}, Context: [][]k.NodeID{e.s.Q[0]}}
			for n := 0; n < 8; n++ {
				at := propTime(r)
				id := fmt.Sprintf("%s-%d-%d", arm, j, n)
				control := r.activation.PreviewLearnedPopulation(cue, at)
				prior, er := c.preview(id, cue, at)
				if !reflect.DeepEqual(prior, control) {
					t.Fatal("recorder changed native forecast")
				}
				s1Check(t, er)
				if n == 0 {
					or[j] = prior.NodeIDs
				}
				if !reflect.DeepEqual(or[j], prior.NodeIDs) {
					t.Fatal("unexpected changed route during education")
				}
				gr := r.brain.HandoffGroupFromForecast(prior.NodeIDs)
				if len(gr) != 1 || c.open[id] == nil {
					t.Fatalf("fixture native witness missing: %v %v", prior, gr)
				}
				result := propReader(t, e.s, r, gr[0], frame, e.z)
				// A simple experimental apparatus consumes the actual reader
				// payload. Mirroring the setup changes physical direction but
				// leaves absolute displacement (the aggregate) identical.
				value := math.Abs(result.Value)
				if value < .01 {
					t.Fatal("fixture value too small")
				}
				actual := value
				if armN == 1 {
					actual = -actual
				}
				raw := ucBytes(t, struct {
					Samples   [2]float64
					Aggregate float64
				}{[2]float64{0, actual}, value})
				out := ucOutcome{Source: "observed-virtual-meter", Raw: raw, Frames: [][]k.NodeID{p.encode(0), p.encode(actual)}, At: at.Add(2 * time.Millisecond)}
				if _, err := c.observe(id, out); err == nil {
					t.Fatal("credited before consumption")
				}
				if armN == 2 {
					rejected++
					c.discard(id)
					continue
				}
				s1Check(t, c.consumed(id, prior.NodeIDs, ucBytes(t, result.Value), [][]k.NodeID{p.encode(result.Value)}, at.Add(time.Millisecond)))
				started := time.Now()
				receipt, err := c.observe(id, out)
				s1Check(t, err)
				dur := time.Since(started)
				elapsed += dur
				updateTimes = append(updateTimes, dur.Nanoseconds())
				if _, err := c.observe(id, out); err == nil {
					t.Fatal("credited twice")
				}
				if len(receipt.Relations) == 0 {
					t.Fatal("unattributed")
				}
				if bytes.Equal(receipt.Raw, raw) {
					opaqueOK++
				}
				if armN == 0 {
					allReceipts = append(allReceipts, receipt)
				}
				accepted++
			}
			probe := r.activation.PreviewLearnedPopulation(cue, propTime(r))
			firstAfter = append(firstAfter, probe)
			if reflect.DeepEqual(probe.NodeIDs, or[j]) {
				firstSame++
			}
			if armN != 2 {
				gr := r.brain.HandoffGroupFromForecast(or[j])
				x := propReader(t, e.s, r, gr[0], frame, e.z).Value
				q := cue.Clone()
				q.Context = append(q.Context, q.Stimulus...)
				q.Stimulus = [][]k.NodeID{or[j], p.encode(0)}
				q.Data = append(q.Data, p.encode(x))
				z := r.activation.PreviewLearnedPopulation(q, propTime(r))
				want := math.Abs(x)
				if armN == 1 {
					want = -want
				}
				if reflect.DeepEqual(z.NodeIDs, p.encode(want)) {
					effectKnown++
				}
				t.Logf("arm %s input %d conditional terminal frame %v wanted %v", arm, j, z.NodeIDs, p.encode(want))
				for delta := 1; delta <= 8; delta++ {
					xf := frame
					xf[delta%4] += .08 * float64(delta)
					xx := propReader(t, e.s, r, gr[0], xf, e.z).Value
					if reflect.DeepEqual(p.encode(x), p.encode(xx)) {
						continue
					}
					distinctNew++
					fresh := q.Clone()
					fresh.Data[len(fresh.Data)-1] = p.encode(xx)
					wantNew := math.Abs(xx)
					if armN == 1 {
						wantNew = -wantNew
					}
					zz := r.activation.PreviewLearnedPopulation(fresh, propTime(r))
					if reflect.DeepEqual(zz.NodeIDs, p.encode(wantNew)) {
						sampledGeneralization++
					}
				}
			}
		}
		if firstIDs == nil {
			firstIDs = or
		} else if !reflect.DeepEqual(firstIDs, or) {
			t.Fatal("non-matched trigger")
		}
		afterJSON, err := r.brain.CanonicalJSON()
		s1Check(t, err)
		if armN == 2 && !bytes.Equal(beforeJSON, afterJSON) {
			t.Fatal("trigger-only arm changed Brain")
		}
		s1Check(t, r.Checkpoint(filepath.Join(os.Getenv("UC_OUT"), arm+".json")))
		summary := map[string]any{"arm": arm, "accepted": accepted, "rejected_without_consumed": rejected, "byte_exact": opaqueOK, "first_route_preserved": firstSame, "conditional_effect_correct": effectKnown, "first_after": firstAfter, "before": before, "after": propSize(r), "learning_elapsed_ns": elapsed.Nanoseconds(), "update_times_ns": updateTimes, "fresh_distinct_encoded": distinctNew, "fresh_exact": sampledGeneralization}
		summaries = append(summaries, summary)
		t.Logf("%s", ucBytes(t, summary))
	}
	s1Write(t, filepath.Join(os.Getenv("UC_OUT"), "summary.json"), summaries)
	s1Write(t, filepath.Join(os.Getenv("UC_OUT"), "receipts.json"), allReceipts)
	if cb, err := os.ReadFile(path); err != nil || !bytes.Equal(cb, b) {
		t.Fatal("fixture changed")
	}
}

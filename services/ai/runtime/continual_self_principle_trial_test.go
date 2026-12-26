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
	"reflect"
	"slices"
	"testing"
	"time"
)

type csLesson struct {
	Rows     []dpRow
	Contrast []map[string]any
}

func csClone(m map[k.NodeID]float64) map[k.NodeID]float64 {
	a := map[k.NodeID]float64{}
	for i, v := range m {
		a[i] = v
	}
	return a
}
func csImpulse(state map[k.NodeID]float64, a, b k.NodeID, delta float64) map[k.NodeID]float64 {
	z := csClone(state)
	z[a] += delta
	z[b] -= delta
	return z
}
func csPath(g dpGraph, source, target k.NodeID, h int) bool {
	if h == 0 {
		return source == target
	}
	if csPath(g, source, target, h-1) {
		return true
	}
	for _, e := range g.In[target] {
		if e.w != 0 && csPath(g, source, e.s, h-1) {
			return true
		}
	}
	return false
}
func csCases(t *testing.T, f sfSpec, g dpGraph, r, o *BrainRuntime, seed int64, n int) csLesson {
	rng := rand.New(rand.NewSource(seed))
	teach := csLesson{}
	seen := map[string]bool{}
	// Experience objects are old population windows, not fresh readers. Two
	// parents of a link and the target can change in actual time; a pair is
	// never constructed by adding a predicted result to the input.
	sources := []k.NodeID{1, 5, 9, 13, 17}
	train := []k.NodeID{1, 5, 9, 13, 14, 17, 18}
	for i := 0; len(teach.Rows) < n && i < 4096; i++ {
		x := sfDraw(t, f, r, o, 2*i, i%3, rng)
		st := x.State
		src := sources[i%len(sources)]
		target := train[(i/5)%len(train)]
		a := 0
		if i%7 == 0 {
			a = 1
		}
		b := src + 1
		d := (.35 + .55*rng.Float64()) * math.Min(st[src], st[b])
		if i%2 == 1 {
			d = -d
		}
		changed := csImpulse(st, src, b, d)
		for step := 0; step < 3 && len(teach.Rows) < n; step++ {
			z1, z2 := dpInput(g, st, target, a, false), dpInput(g, changed, target, a, false)
			k1, k2 := fmt.Sprint(z1.Sequence), fmt.Sprint(z2.Sequence)
			// Final states are observer outputs, never a field of z1/z2.
			y1, y2 := sfOperate(t, o, f, st, a), sfOperate(t, o, f, changed, a)
			if k1 != k2 && !seen[k1] && !seen[k2] {
				seen[k1], seen[k2] = true, true
				id := fmt.Sprintf("causal-lessons/%d/%d/%d", seed, i, step)
				teach.Rows = append(teach.Rows, dpRow{z1, y1[target] / 2, id + "/control"}, dpRow{z2, y2[target] / 2, id + "/intervention"})
				teach.Contrast = append(teach.Contrast, map[string]any{"id": id, "target": target, "source": src, "control_compensator": b, "shift": d, "step": step, "operation": a, "change": y2[target] - y1[target], "control_before": st[target], "intervened_before": changed[target], "path_at_initial_step": csPath(g, src, target, step+1)})
			}
			st, changed = y1, y2
		}
	}
	if len(teach.Rows) != n {
		t.Fatal("incomplete paired lesson", len(teach.Rows), n)
	}
	return teach
}

type csFrame struct {
	PN, S1 []float64
	S2     float64
}
type csRoll struct {
	Frames     []csFrame
	Queries    int
	MicroReads int
}

func csMeasure(t *testing.T, r *BrainRuntime, f sfSpec, x sfCase, st map[k.NodeID]float64, ids []k.NodeID) csFrame {
	x.State = st
	q := csFrame{}
	for _, id := range ids {
		q.PN = append(q.PN, st[id])
	}
	// These are the authentic neural reads, not new S1 or S2 predictors.
	q.S1 = sfS1(t, f, r, x, x.Initial)
	q.S2 = sfS2(t, f, r, x, x.Initial, q.S1)
	return q
}
func csRollout(t *testing.T, r, read *BrainRuntime, f sfSpec, g dpGraph, p dpRoute, x sfCase, ids []k.NodeID, mode string) csRoll {
	st := x.State
	out := csRoll{}
	current := f.S1Group
	for j := 0; j < 4; j++ {
		scope := p.Continue
		if j == 0 {
			scope = p.Start
		}
		if j == 3 {
			scope = p.Done
		}
		z := r.activation.PreviewLearnedPopulation(&k.ObservationTrace{Stimulus: [][]k.NodeID{scope}, Context: [][]k.NodeID{current}}, s1Base)
		if z.Confidence <= ContinuationConfidenceGate {
			return out
		}
		out.Queries++
		if j == 3 {
			if !handIDS(z.NodeIDs, f.Ordering) {
				t.Fatal("wrong reused end")
			}
			return out
		}
		if !handIDS(z.NodeIDs, p.Query) {
			return out
		}
		current = z.NodeIDs
		if mode != "hold" || j == 0 {
			from := st
			if mode == "reset" {
				from = x.State
			}
			for _, id := range g.Layers[0] {
				v := dpTerms(g, from, id, x.Initial, mode == "blind")
				if v[0] != 0 || v[1] != 0 || v[2] != 0 {
					out.MicroReads++
				}
			}
			st = dpStep(t, r, g, p, from, x.Initial, 0, mode == "blind")
		}
		// Request attaches this numeric observation only for scoring. The external
		// audit does not claim to have taught automatic choice of S1/S2 as evaluator.
		out.Frames = append(out.Frames, csMeasure(t, read, f, x, st, ids))
	}
	return out
}
func csFact(t *testing.T, r, o *BrainRuntime, f sfSpec, x sfCase, ids []k.NodeID) csRoll {
	out := csRoll{}
	st := x.State
	for j := 0; j < 3; j++ {
		st = sfOperate(t, o, f, st, x.Initial)
		out.Frames = append(out.Frames, csMeasure(t, r, f, x, st, ids))
	}
	return out
}

// A structural check on actual exported graph inventory (not a planner).
func csInventory(t *testing.T, r *BrainRuntime) map[string]int {
	raw, e := r.brain.CanonicalJSON()
	s1Check(t, e)
	var z map[string]json.RawMessage
	s1Check(t, json.Unmarshal(raw, &z))
	out := map[string]int{}
	for _, k := range []string{"neural_units", "synapses", "temporal_patterns"} {
		var arr []json.RawMessage
		s1Check(t, json.Unmarshal(z[k], &arr))
		out[k] = len(arr)
	}
	out["features"] = len(r.brain.BrainState.NResolution.Features)
	return out
}
func TestContinualSelfPrinciple(t *testing.T) {
	total := time.Now()
	s, f, pc, _ := reuseSetup(t)
	cp := reuseCheckpoint(t, s, 81947)
	root := filepath.Join(s.Root, "out")
	path := func(n string) string { return filepath.Join(root, n) }
	w := path("principle.wal")
	l1CurrCopy(t, filepath.Join(s.Root, "source-81947.wal"), w)
	r, h := s1Open(t, cp, w)
	b, obs := l1Load(t, cp), l1Load(t, pc)
	g := dpGraphOf(obs, f)
	var z struct {
		Scope dpRoute `json:"scope"`
	}
	s1Read(t, filepath.Join(s.Root, "src", "Horizon-Pendidikan-Imajinasi-Bertahap-S2-Bukti", "evidence", "trials.json"), &z)
	p := z.Scope
	if !handIDS(b.brain.DirectHandoffQuery(dpQ), p.Query) {
		t.Fatal("old learned transition missing")
	}
	before := csInventory(t, b)
	seed := int64(99118171)
	records := []map[string]any{}
	for n := 0; n < 4; n++ {
		fit := csCases(t, f, g, b, obs, seed+int64(n*10), 64)
		chk := csCases(t, f, g, b, obs, seed+int64(n*10+1), 32)
		v := dpTeach(t, r, fit.Rows, chk.Rows, fmt.Sprintf("continual-self-model/matched-causality/%d", n))
		records = append(records, map[string]any{"fit": fit, "check": chk, "receipt": v})
		t.Log("lesson", n, v.Diagnosis.Committed, v.Diagnosis.Cause, v.Diagnosis.BeforeError, v.Diagnosis.AfterError)
		if !reflect.DeepEqual(before, csInventory(t, r)) {
			t.Fatal("unexpected growth", before, csInventory(t, r))
		}
	}
	candidate := path("educated.json")
	s1Check(t, r.Checkpoint(candidate))
	s1Check(t, h.Close())
	s1Write(t, path("principle-lessons.json"), records)
	mat, l := l1Load(t, candidate), l1Load(t, candidate)
	stamp := continuationBytes(t, mat)
	wi, e := os.Stat(w)
	s1Check(t, e)
	if !bytes.Equal(stamp, continuationBytes(t, executionRecoveryReplay(t, cp, w, wi.Size()))) {
		t.Fatal("replay failure")
	}
	muted := 0
	for _, x := range l.brain.Patterns.All() {
		a := x.Observation
		if a != nil && len(a.Context) == 1 && len(a.Stimulus) == 2 && handIDS(a.Context[0], p.Query) && handIDS(a.Stimulus[0], p.Continue) {
			x.Weight, x.Confidence, x.Frequency, x.Evidence = 0, 0, 0, nil
			muted++
		}
	}
	if muted == 0 {
		t.Fatal("missing learned continuation ablation")
	}
	gg := g
	// Read all existing monitored physical units, no new model is created for
	// unseen destinations or for S1/S2. Only the audit destination changes.
	gg.Layers[0] = longUnion(f.Pop...)
	testids := []k.NodeID{21, 25, 29, 33}
	rows := []map[string]any{}
	maxS1, maxS2 := 0., 0.
	rr := rand.New(rand.NewSource(971151424))
	costs := map[string]int64{}
	count := map[string]int{}
	heldoutSources := []k.NodeID{9, 13, 17, 21}
	for i := 0; i < 96; i++ {
		x := sfDraw(t, f, b, obs, 2*i+i%2, i%3, rr)
		x.Initial = 0
		x.Tolerance = []float64{.025, .045, .075, .11}[i%4]
		src := heldoutSources[i%4]
		other := src + 1
		if i/4%3 == 1 {
			other = src + 2
		}
		d := math.Min(x.State[src], x.State[other]) * (.50 + .34*rr.Float64())
		if i/4%2 == 1 {
			d = -d
		}
		y := x
		y.State = csImpulse(x.State, src, other, d)
		sample := map[string][2]csRoll{}
		for _, mode := range []string{"before", "trained", "blind", "hold", "reset", "cut"} {
			rr := mat
			mm := mode
			if mode == "before" {
				rr = b
				mm = ""
			}
			if mode == "trained" {
				mm = ""
			}
			if mode == "cut" {
				rr = l
				mm = ""
			}
			start := time.Now()
			sample[mode] = [2]csRoll{csRollout(t, rr, b, f, gg, p, x, testids, mm), csRollout(t, rr, b, f, gg, p, y, testids, mm)}
			costs[mode] += time.Since(start).Nanoseconds()
			count[mode] += 2
		}
		// Same actual before/after observations for every arm.
		sample["truth"] = [2]csRoll{csFact(t, b, obs, f, x, testids), csFact(t, b, obs, f, y, testids)}
		r1, r2 := sfS1(t, f, b, x, 0), sfS1(t, f, mat, x, 0)
		maxS1 = math.Max(maxS1, sfAbsolute(r1, r2))
		maxS2 = math.Max(maxS2, math.Abs(sfS2(t, f, b, x, 0, r1)-sfS2(t, f, mat, x, 0, r2)))
		d0, d1 := dpRun(t, f, g, p, b, x, 3, ""), dpRun(t, f, g, p, mat, x, 3, "")
		q0, _ := dpTruth(t, f, b, obs, x, 3, 0)
		q1, _ := dpTruth(t, f, b, obs, x, 3, 1)
		rows = append(rows, map[string]any{"id": i, "source": src, "compensating": other, "pulse": d, "pairs": sample, "decision_before": d0, "decision_trained": d1, "risks": []float64{q0, q1}, "tolerance": x.Tolerance})
	}
	s1Write(t, path("principle-trials.json"), rows)
	if !bytes.Equal(stamp, continuationBytes(t, mat)) {
		t.Fatal("post-assessment mutation")
	}
	if !slices.Equal(b.brain.DirectHandoffQuery(dpQ), mat.brain.DirectHandoffQuery(dpQ)) {
		t.Fatal("scope changed")
	}
	s1Write(t, path("principle-structure.json"), map[string]any{"before": before, "after": csInventory(t, mat), "source": b.LastSequence(), "sequence": mat.LastSequence(), "replay_exact": true, "related_cut_patterns": muted, "S1_prediction_max_drift": maxS1, "S2_prediction_max_drift": maxS2, "runtime_ns": costs, "count": count, "wall_ns": time.Since(total).Nanoseconds()})
	s1Write(t, path("principle-retention.json"), longRetention(t, s, mat, "principle-retention"))
}

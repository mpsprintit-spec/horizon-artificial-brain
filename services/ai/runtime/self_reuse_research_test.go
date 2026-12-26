//go:build horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

func reuseCheckpoint(t *testing.T, s longSpec, seq int) string {
	cp := filepath.Join(s.Root, "out", fmt.Sprintf("reuse-%d.json", seq))
	if _, e := os.Stat(cp); e == nil {
		return cp
	}
	wal := filepath.Join(s.Root, "out", fmt.Sprintf("restore-%d.wal", seq))
	l1CurrCopy(t, filepath.Join(s.Root, fmt.Sprintf("source-%d.wal", seq)), wal)
	r, h := s1Open(t, s.CP, wal)
	if r.LastSequence() != uint64(seq) {
		t.Fatal("wrong replay", r.LastSequence())
	}
	s1Check(t, r.Checkpoint(cp))
	s1Check(t, h.Close())
	return cp
}

func reuseSetup(t *testing.T) (longSpec, sfSpec, string, string) {
	s := longSetup(t)
	parent, cp := reuseCheckpoint(t, s, 81643), reuseCheckpoint(t, s, 81915)
	a := l1Load(t, cp)
	f := sfNativeIDs(t, a, s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1")), s)
	ports := map[int][]k.NodeID{}
	for _, p := range a.brain.ProjectionPopulations {
		if len(p.Prototype) != 67 {
			continue
		}
		for i := 59; i <= 66; i++ {
			if p.Prototype[i] == 1 {
				for _, u := range p.Units {
					ports[i] = append(ports[i], u.NodeID)
				}
			}
		}
	}
	for i := 59; i <= 66; i++ {
		if len(ports[i]) != 4 {
			t.Fatal("missing frozen port", i, ports[i])
		}
	}
	for i := 0; i < 3; i++ {
		f.Signs[i] = ports[59+i]
	}
	for i := 0; i < 2; i++ {
		f.Phase[i] = ports[62+i]
		f.Actions[i] = ports[65+i]
	}
	f.Defer = ports[64]
	return s, f, parent, cp
}

// New scalar goals, nonuniform activity within previous uniform populations,
// and genuinely different previous operations. No task ID enters the brain.
func reuseCase(t *testing.T, f sfSpec, read, obs *BrainRuntime, i, ctx, alt int, rr *rand.Rand) sfCase {
	x := sfDraw(t, f, read, obs, 2*i, i%3, rr)
	x.Initial = i % 2
	x.Tolerance = []float64{.008, .014, .022, .031}[alt]
	x.Regime = ctx
	if ctx == 1 || ctx == 3 {
		for _, p := range f.Pop {
			for _, id := range p {
				x.State[id] = math.Max(.015, math.Min(.90, x.State[id]+.24*(rr.Float64()-.5)))
			}
		}
	}
	if ctx == 2 || ctx == 3 {
		past := 1
		if i%4 == 0 {
			past = 0
		}
		pre := x.State
		y := sfS1(t, f, read, x, past)
		x.Previous = s1Previous(pre, f.Pop)
		x.PreviousAction = past
		x.State = sfOperate(t, obs, f, pre, past)
		x.HistoryAction = past
		x.History = s1Target(x.State, f.Pop)
		for j := range x.History {
			x.History[j] = math.Abs(x.History[j] - y[j])
		}
	}
	return x
}

func TestS2ReuseFrozenTransfer(t *testing.T) {
	s, f, pc, cp := reuseSetup(t)
	parent, obs, r, cut := l1Load(t, pc), l1Load(t, pc), l1Load(t, cp), l1Load(t, cp)
	if sfRemove(cut, f, sfError) == 0 {
		t.Fatal("no controls")
	}
	before := continuationBytes(t, r)
	rr := rand.New(rand.NewSource(3249912))
	cases := []map[string]any{}
	for i := 0; i < 96; i++ {
		for ctx := 0; ctx < 4; ctx++ {
			x := reuseCase(t, f, parent, obs, i, ctx, 0, rr)
			for goal := 0; goal < 4; goal++ {
				x.Tolerance = []float64{.008, .014, .022, .031}[goal]
				y := sfRun(t, f, r, x, "", 0)
				row := map[string]any{"i": i, "context": ctx, "goal": goal, "tolerance": x.Tolerance, "initial": x.Initial, "trace": y}
				if goal == 1 {
					row["cut"] = sfRun(t, f, cut, x, "", 0)
					row["uneducated"] = sfRun(t, f, parent, x, "", 0)
				}
				var facts [2]sfMath
				for a := 0; a < 2; a++ {
					facts[a] = sfFactual(t, f, parent, obs, x, a)
				}
				row["outcome"] = facts
				cases = append(cases, row)
			}
		}
	}
	if !bytes.Equal(before, continuationBytes(t, r)) {
		t.Fatal("frozen trial modified brain")
	}
	s1Write(t, filepath.Join(s.Root, "out", "frozen-transfer.json"), cases)
	t.Log("zero structural and weight changes; trials", len(cases))
}

func reuseFitRows(t *testing.T, f sfSpec, r, obs *BrainRuntime, n int, seed int64) []s2Trial {
	rr := rand.New(rand.NewSource(seed))
	out := make([]s2Trial, 0, 2*n)
	for i := 0; i < n; i++ {
		// Keep the unseen mixed/jittered histories out of Fit and Check.
		x := sfDraw(t, f, r, obs, i, i%2, rr)
		for a := 0; a < 2; a++ {
			y := sfFactual(t, f, r, obs, x, a)
			p := s2Pre{Before: x.State, Previous: x.Previous, Action: a, PreviousAction: x.PreviousAction, At: s1Base.Add(-time.Second), Forecast: y.Forecast, History: x.History, HistoryAction: x.HistoryAction}
			out = append(out, s2Trial{ID: fmt.Sprintf("reuse-fit-%d-%d-%d", seed, i, a), Pre: p, Error: y.Error, AfterAt: s1Base, Actual: y.Actual})
		}
	}
	return out
}
func TestS2ReuseCalibration(t *testing.T) {
	s, f, pc, cp := reuseSetup(t)
	parent, obs, old := l1Load(t, pc), l1Load(t, pc), l1Load(t, cp)
	fit := reuseFitRows(t, f, old, obs, 256, 12945071)
	check := reuseFitRows(t, f, old, obs, 96, 60518027)
	means := [2]float64{}
	for _, z := range fit {
		means[z.Pre.Action] += z.Error / 256
	}
	wal := filepath.Join(s.Root, "out", "calibration.wal")
	l1CurrCopy(t, filepath.Join(s.Root, "source-81915.wal"), wal)
	r, h := s1Open(t, cp, wal)
	receipts := []*CompositionLearningReceipt{}
	for i := 0; i < 8; i++ {
		receipts = append(receipts, s2r2Lesson(t, r, fmt.Sprintf("s2-native-calibration-reused-head-%02d", i), "combined", fit[64*i:64*(i+1)], check[24*i:24*(i+1)], f.Pop))
	}
	nc := filepath.Join(s.Root, "out", "calibration.json")
	s1Check(t, r.Checkpoint(nc))
	s1Check(t, h.Close())
	rr := rand.New(rand.NewSource(32648391))
	cases := []map[string]any{}
	for i := 0; i < 96; i++ {
		for ctx := 0; ctx < 4; ctx++ {
			x := reuseCase(t, f, parent, obs, i, ctx, i/2%4, rr)
			a, b := sfRun(t, f, old, x, "", 0), sfRun(t, f, r, x, "", 0)
			var y [2]sfMath
			var est [2]float64
			for op := 0; op < 2; op++ {
				y[op] = sfFactual(t, f, old, obs, x, op)
				est[op] = sfS2(t, f, r, x, op, y[op].Forecast)
			}
			cases = append(cases, map[string]any{"i": i, "context": ctx, "initial": x.Initial, "tolerance": x.Tolerance, "old_trace": a, "candidate_trace": b, "outcome": y, "estimated": est})
		}
	}
	s1Write(t, filepath.Join(s.Root, "out", "calibration-trials.json"), map[string]any{"means": means, "cases": cases, "receipts": receipts, "start": old.LastSequence(), "end": r.LastSequence()})
	t.Log("fit/check", len(fit), len(check), "mean", means, "sequence", r.LastSequence())
}

func TestS2ReuseSearchAudit(t *testing.T) {
	s, f, _, cp := reuseSetup(t)
	r := l1Load(t, cp)
	original := r.brain.Patterns.All()
	traces := []*k.ObservationTrace{}
	for a := 0; a < 2; a++ {
		for phase := 0; phase < 2; phase++ {
			for sign := 0; sign < 3; sign++ {
				for from := 0; from <= 4; from++ {
					traces = append(traces, (&k.ObservationTrace{Stimulus: [][]k.NodeID{f.Signs[sign]}, Context: [][]k.NodeID{f.population(from)}, Data: sfPhaseData(f, a, phase)}).Canonical())
				}
			}
		}
	}
	real := len(traces)
	for _, p := range original {
		if q := p.Observation; q != nil && len(q.Stimulus) >= 2 {
			q = q.Canonical()
			q.Stimulus = q.Stimulus[:len(q.Stimulus)-1]
			traces = append(traces, q)
			q2 := q.Canonical()
			q2.Stimulus[0] = append(q2.Stimulus[0], k.NodeID(1000000))
			traces = append(traces, q2)
			if len(q.Stimulus) > 1 {
				q3 := q.Canonical()
				q3.Stimulus[0], q3.Stimulus[len(q3.Stimulus)-1] = q3.Stimulus[len(q3.Stimulus)-1], q3.Stimulus[0]
				traces = append(traces, q3)
			}
		}
	}
	results := []map[string]any{}
	// Append unrelated local association records to a disposable PatternIndex,
	// never to the Brain and never to the node/synapse store.
	for _, extra := range []int{0, 1000, 10000, 50000} {

		all := append([]*k.PatternSynapse{}, original...)
		for i := 0; i < extra; i++ {
			id := k.NodeID(10000000 + i)
			all = append(all, &k.PatternSynapse{ID: k.PatternID(200000 + i), Dynamics: k.OrderedDynamics, Observation: &k.ObservationTrace{Stimulus: [][]k.NodeID{{id}, {id + 100000}}}, Result: id + 100000, Frequency: 1, Weight: .5, Confidence: 1})
		}
		p := k.NewFrozenPatternScanResearch(all)
		start := time.Now()
		idx := k.NewRecurrentAnchorResearch(p.All())
		prep := time.Since(start)
		total, buckets, entries, wildcard := idx.Inventory()
		sum, maxn := 0, 0
		for j, tr := range traces {
			a := p.PredictRecurrent(tr, nil, s1Base)
			b, n := idx.Predict(tr, nil, s1Base)
			if !reflect.DeepEqual(a, b) {
				t.Fatalf("different forecast extra=%d trace=%d", extra, j)
			}
			if j < real {
				sum += n
				maxn = max(maxn, n)
			}
		}
		ns := [2]int64{}
		const repeats = 12
		for round := 0; round < repeats; round++ {
			for lane := 0; lane < 2; lane++ {
				arm := (round + lane) % 2
				tm := time.Now()
				for _, tr := range traces[:real] {
					if arm == 0 {
						_ = p.PredictRecurrent(tr, nil, s1Base)
					} else {
						_, _ = idx.Predict(tr, nil, s1Base)
					}
				}
				ns[arm] += time.Since(tm).Nanoseconds()
			}
		}
		results = append(results, map[string]any{"extra": extra, "total": total, "buckets": buckets, "entries": entries, "wildcard": wildcard, "exact_queries": len(traces), "s2_queries": real, "indexed_mean_candidates": float64(sum) / float64(real), "indexed_max_candidates": maxn, "prep_ns": prep.Nanoseconds(), "scan_ns_per_query": ns[0] / int64(repeats*real), "indexed_ns_per_query": ns[1] / int64(repeats*real)})
	}
	s1Write(t, filepath.Join(s.Root, "out", "search-audit.json"), results)
}

func TestS2ReuseSingleRelation(t *testing.T) {
	s, f, pc, cp := reuseSetup(t)
	r, cut, old, obs := l1Load(t, cp), l1Load(t, cp), l1Load(t, pc), l1Load(t, pc)
	removed := 0
	for _, p := range cut.brain.Patterns.All() {
		a := p.Observation
		if a == nil || len(a.Stimulus) != 2 || len(a.Context) != 1 || len(a.Data) != 2 {
			continue
		}
		if !handIDS(a.Context[0], f.S1Group) || !handIDS(a.Stimulus[0], f.Signs[2]) || !handIDS(a.Stimulus[1], f.S2) || !handIDS(a.Data[0], f.Phase[0]) || !handIDS(a.Data[1], f.Actions[0]) {
			continue
		}
		p.Weight, p.Confidence, p.Frequency, p.Evidence = 0, 0, 0, nil
		removed++
	}
	if removed == 0 {
		t.Fatal("missing selected native association")
	}
	rr := rand.New(rand.NewSource(3249912))
	affected, blocked, others, othersExact := 0, 0, 0, 0
	by := map[int][2]int{}
	var row [][2]sfTrace
	for i := 0; i < 96; i++ {
		for ctx := 0; ctx < 4; ctx++ {
			x := reuseCase(t, f, old, obs, i, ctx, i/2%4, rr)
			a, b := sfRun(t, f, r, x, "", 0), sfRun(t, f, cut, x, "", 0)
			if len(a.Stages) == 0 {
				t.Fatal("no S1")
			}
			v := a.Stages[0].Values
			want := x.Initial == 0 && sfBin((v[0]+v[1]+v[2])/3) == 2 && handIDS(a.Stages[0].To, f.S2)
			if want {
				affected++
				ok := len(b.Stages) == 1 && b.Why == "no-supported-continuation"
				z := by[ctx]
				z[0]++
				if ok {
					blocked++
					z[1]++
				}
				by[ctx] = z
				row = append(row, [2]sfTrace{a, b})
			} else {
				others++
				if reflect.DeepEqual(a, b) {
					othersExact++
				}
			}
		}
	}
	if affected != blocked || others != othersExact {
		t.Fatal("causal or noninterference mismatch", affected, blocked, others, othersExact)
	}
	s1Write(t, filepath.Join(s.Root, "out", "single-relation.json"), map[string]any{"removed_pattern_records": removed, "cases_using_relation": affected, "lost_relation_on_ablation": blocked, "unrelated_cases": others, "unrelated_exact": othersExact, "by_context": by, "paired_traces": row})
}

func TestS2ReuseVerifyCandidate(t *testing.T) {
	s, f, pc, cp := reuseSetup(t)
	path := filepath.Join(s.Root, "out", "calibration.json")
	original, candidate, read, obs := l1Load(t, cp), l1Load(t, path), l1Load(t, pc), l1Load(t, pc)
	wal := filepath.Join(s.Root, "out", "calibration.wal")
	ending, e := os.Stat(wal)
	s1Check(t, e)
	replay := executionRecoveryReplay(t, cp, wal, ending.Size())
	if !bytes.Equal(continuationBytes(t, candidate), continuationBytes(t, replay)) {
		t.Fatal("candidate replay differs")
	}
	retained := longRetention(t, s, candidate, "candidate-only")
	rr := rand.New(rand.NewSource(24158763))
	maxS1 := 0.
	for i := 0; i < 96; i++ {
		x := reuseCase(t, f, read, obs, i, i%4, i/4%4, rr)
		for a := 0; a <= 1; a++ {
			p, q := sfS1(t, f, original, x, a), sfS1(t, f, candidate, x, a)
			for j := range p {
				maxS1 = max(maxS1, math.Abs(p[j]-q[j]))
			}
		}
	}
	retained["s1_fresh_readouts"] = 576
	retained["s1_max_drift"] = maxS1
	n := 120
	ns := int64(0)
	for i := 0; i < n; i++ {
		x := reuseCase(t, f, read, obs, i, i%4, i/4%4, rr)
		start := time.Now()
		_ = sfRun(t, f, original, x, "", 0)
		ns += time.Since(start).Nanoseconds()
	}
	retained["old_complete_case_mean_ns"] = ns / int64(n)
	retained["timed_cases"] = n
	s1Write(t, filepath.Join(s.Root, "out", "retention.json"), retained)
}

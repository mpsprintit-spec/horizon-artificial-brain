//go:build horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

type longSpec struct {
	Root, CP, WAL, Fixture, FixtureWal string
	Corpus                             htsResumeRequest
	Q                                  [][]k.NodeID
	P                                  [3][]k.NodeID
	Stop                               []k.NodeID
	Shapes                             map[string]int
}
type longStage struct {
	Readers        [][]k.NodeID
	Actual         [][]k.NodeID
	Values         []float64
	Payload        float64
	Forecast       []k.NodeID
	Confidence     float64
	ContextSupport float64
}
type longResult struct {
	Steps       []longStage
	Why         string
	Last        float64
	Invocations int
}
type longAssoc struct {
	From []k.NodeID
	Sign int
	To   []k.NodeID
	Key  string
}
type longOpts struct {
	Drop        int
	DisableMask bool
	Limit       int
	Zeros       map[string][][]bool
}

func longRoot(t *testing.T) string {
	p := os.Getenv("HORIZON_LONG_ROOT")
	if p == "" {
		t.Skip("explicit source required")
	}
	return p
}
func longGroundLookup(t *testing.T, r *BrainRuntime, coordinate int) []k.NodeID {
	t.Helper()
	for _, g := range r.brain.ProjectionPopulations {
		if len(g.Prototype) != 53 || g.Prototype[coordinate] != 1 {
			continue
		}
		unique := 0
		for _, v := range g.Prototype {
			if v != 0 {
				unique++
			}
		}
		if unique != 1 {
			continue
		}
		out := []k.NodeID{}
		for _, u := range g.Units {
			out = append(out, u.NodeID)
		}
		if len(out) > 0 {
			return out
		}
	}
	t.Fatal("protected port not present", coordinate)
	return nil
}
func longSetup(t *testing.T) longSpec {
	root := longRoot(t)
	out := filepath.Join(root, "out")
	c := htsResumeRequest{Corpus: os.Getenv("HORIZON_HANDOFF_CORPUS")}
	origCP, origW := filepath.Join(root, "wide/candidate-mixed-strategy.json"), filepath.Join(root, "source-81138.wal")
	sourceW := filepath.Join(root, "source-81213.wal")
	cp := filepath.Join(out, "verified-81213.json")
	fixture := filepath.Join(out, "fixture-stop.json")
	fixtureW := filepath.Join(out, "fixture-stop.wal")
	r := l1Load(t, cp)
	if r.LastSequence() != 81213 {
		t.Fatal("wrong protected handoff sequence")
	}
	q := handIDs(t, r, c)
	order := htsResumeLoad(t, c, "ordering", "dev0-normal", 0, 1)[0].Encoded.Words[0]
	q = append(q, r.brain.DirectHandoffQuery(order), r.brain.DirectHandoffQuery(routeAltWords[0]))
	for i, x := range q {
		if len(x) != 4 {
			t.Fatal("missing exact active query", i, x)
		}
	}
	ports := [3][]k.NodeID{}
	for i := range ports {
		ports[i] = longGroundLookup(t, r, 47+i)
	}
	if _, e := os.Stat(fixture); os.IsNotExist(e) {
		l1CurrCopy(t, sourceW, fixtureW)
		rw, h := s1Open(t, cp, fixtureW)
		x := make([]float64, 53)
		x[50] = 1
		_, e = rw.GroundVectorAt(k.NewNeuralVector(x), s1Base)
		s1Check(t, e)
		s1Check(t, rw.Checkpoint(fixture))
		s1Check(t, h.Close())
	}
	stop := longGroundLookup(t, l1Load(t, fixture), 50)
	shapes := handShapes(t, l1Load(t, origCP), origW)
	for j, x := range q {
		if shapes[handKey(x)] < 1 || shapes[handKey(x)] > 3 {
			t.Fatal("missing learned sensor layout", j)
		}
	}
	return longSpec{root, cp, sourceW, fixture, fixtureW, c, q, ports, stop, shapes}
}
func TestLongHorizonRestoreBaseline(t *testing.T) {
	root := longRoot(t)
	cp := filepath.Join(root, "wide/candidate-mixed-strategy.json")
	wal := filepath.Join(root, "source-81213.wal")
	clone := filepath.Join(root, "out", "baseline.wal")
	l1CurrCopy(t, wal, clone)
	r, h := s1Open(t, cp, clone)
	if r.LastSequence() != 81213 {
		t.Fatal("prior chain did not replay to 81213")
	}
	s1Check(t, r.Checkpoint(filepath.Join(root, "out", "verified-81213.json")))
	s1Check(t, h.Close())
	spec := longSetup(t)
	s1Write(t, filepath.Join(root, "out", "metadata.json"), map[string]any{"numbers": spec.Q, "sign_ports": spec.P, "stop": spec.Stop, "source": 81213, "stop_fixture": 81214, "unchanged_source_wal": true})
}
func longUnion(groups ...[]k.NodeID) []k.NodeID {
	out := []k.NodeID{}
	for _, x := range groups {
		out = append(out, x...)
	}
	slices.Sort(out)
	return slices.Compact(out)
}
func longPreview(r *BrainRuntime, portal, longContext []k.NodeID) *k.PredictionAssessment {
	return r.activation.PreviewLearnedPopulation(&k.ObservationTrace{Stimulus: [][]k.NodeID{portal}, Context: [][]k.NodeID{longContext}}, s1Base)
}
func longRun(t *testing.T, s longSpec, r *BrainRuntime, seed []k.NodeID, x handFrame, o longOpts) longResult {
	t.Helper()
	active := slices.Clone(seed)
	out := longResult{Why: "budget"}
	for i := 0; i < o.Limit; i++ {
		if handIDS(active, s.Stop) {
			out.Why = "learned-stop"
			return out
		}
		readers := r.brain.HandoffGroupFromForecast(active)
		if len(readers) == 0 {
			out.Why = "inactive-numeric-population"
			return out
		}
		stage := longStage{Readers: readers, Actual: readers}
		if o.Drop >= 0 && len(readers) > 1 {
			stage.Actual = [][]k.NodeID{}
			for j, g := range readers {
				if j != o.Drop {
					stage.Actual = append(stage.Actual, g)
				}
			}
		}
		for _, q := range stage.Actual {
			v, ok := longMeasured(t, s, r, q, x, o.Zeros)
			if !ok {
				out.Why = "no-numeric-readout"
				return out
			}
			out.Invocations++
			stage.Values = append(stage.Values, v.NResolution.Value)
			stage.Payload += v.NResolution.Value / float64(len(stage.Actual))
		}
		b := handBin(stage.Payload)
		if o.DisableMask {
			b = 1
		}
		after := longPreview(r, s.P[b], longUnion(stage.Actual...))
		stage.Forecast = after.NodeIDs
		stage.Confidence = after.Confidence
		stage.ContextSupport = after.ContextSupport
		out.Steps = append(out.Steps, stage)
		out.Last = stage.Payload
		if len(after.NodeIDs) == 0 || after.Confidence <= ContinuationConfidenceGate {
			out.Why = "no-supported-continuation"
			return out
		}
		// A framing rule, not a semantic route. The actual output is the next
		// register value, and the actual learned population is the next invocation.
		x[0] = stage.Payload
		active = after.NodeIDs
		if handIDS(active, s.Stop) {
			out.Why = "learned-stop"
			return out
		}
	}
	return out
}
func longExperienced(t *testing.T, s longSpec, r *BrainRuntime, rule longAssoc, weight float64, id string) {
	t.Helper()
	_, e := r.LearnExperience(learning.Experience{NeuralSequence: [][]k.NodeID{s.P[rule.Sign], rule.To}, NeuralContext: [][]k.NodeID{rule.From}, Weight: weight, Confidence: .94, Source: "local-experience-numerical-handoff", Modality: "numerical", ExperienceID: id, IndependenceGroup: id, EpisodeID: id, CausalGroup: rule.Key, Reliability: .97}, s1Base)
	s1Check(t, e)
}
func longLabels(t *testing.T, s longSpec, r *BrainRuntime, from []k.NodeID, seed int64, rounds int, to func(int) []k.NodeID, key string) []int {
	t.Helper()
	rr := rand.New(rand.NewSource(seed))
	seen := []int{}
	for i := 0; i < 1400; i++ {
		x := handDraw(rr, i%2 == 0)
		z, ok := handValue(t, r, from, x, s.Shapes)
		if !ok {
			t.Fatal("old reader missing")
		}
		sign := handBin(z.NResolution.Value)
		if !slices.Contains(seen, sign) {
			seen = append(seen, sign)
		}
		if len(seen) == 3 {
			break
		}
	}
	// No lesson for an unattained output class. Factual classes above, not
	// an arbitrary destination mapping in inference, scope this education.
	for j := 0; j < rounds; j++ {
		for _, sign := range seen {
			dst := to(sign)
			if len(dst) == 0 {
				continue
			}
			longExperienced(t, s, r, longAssoc{from, sign, dst, key}, .93, fmt.Sprintf("%s/%d/%d", key, j, sign))
		}
	}
	return seen
}
func longLearned(t *testing.T, s longSpec, name string, teach func(*BrainRuntime)) (*BrainRuntime, string, string) {
	t.Helper()
	dir := filepath.Join(s.Root, "out", name)
	s1Check(t, os.Mkdir(dir, 0700))
	cp, wal := filepath.Join(dir, "candidate.json"), filepath.Join(dir, "working.wal")
	l1CurrCopy(t, s.FixtureWal, wal)
	r, h := s1Open(t, s.Fixture, wal)
	teach(r)
	s1Check(t, r.Checkpoint(cp))
	s1Check(t, h.Close())
	final := l1Load(t, cp)
	size, e := os.Stat(wal)
	s1Check(t, e)
	replay := executionRecoveryReplay(t, s.Fixture, wal, size.Size())
	if !bytes.Equal(continuationBytes(t, final), continuationBytes(t, replay)) {
		t.Fatal("durable replay differed", name)
	}
	t.Log(name, "trained through sequence", final.LastSequence())
	return final, dir, cp
}
func longTruth(head int, x handFrame) float64 {
	if head < 6 {
		return handTruth(head, x)
	}
	if head == 7 {
		return .62*x[0] + .14
	}
	if x[0] > x[1] {
		return .5
	}
	if x[0] < x[1] {
		return -.5
	}
	return 0
}
func longNext(head, bin int, kind string) int {
	if head == 0 || head == 1 || head == 2 {
		return handNext(head, bin, false)
	}
	if kind == "repeat" && head == 3 {
		if bin == 1 {
			return 8
		}
		return 3
	}
	if kind == "distinct" {
		switch head {
		case 4:
			return 5
		case 5:
			return 6
		case 3:
			return 7
		case 6:
			return 2
		case 7:
			return 8
		}
	}
	return -1
}
func longOracle(start int, x handFrame, kind string) ([]int, float64, string) {
	path := []int{}
	value := 0.
	for len(path) < 14 {
		path = append(path, start)
		value = longTruth(start, x)
		x[0] = value
		next := longNext(start, handBin(value), kind)
		switch next {
		case -1:
			return path, value, "unknown"
		case 8:
			return path, value, "learned-stop"
		}
		start = next
	}
	return path, value, "budget"
}
func longDistinctCount(x []int) int {
	m := map[int]bool{}
	for _, i := range x {
		m[i] = true
	}
	return len(m)
}
func longSnap(t *testing.T, r *BrainRuntime) []byte { t.Helper(); return continuationBytes(t, r) }
func longStopMask(t *testing.T, s longSpec, r *BrainRuntime) int {
	count := 0
	for _, p := range r.brain.Patterns.All() {
		if p.Observation == nil || len(p.Observation.Stimulus) < 2 {
			continue
		}
		if handIDS(p.Observation.Stimulus[len(p.Observation.Stimulus)-1], s.Stop) {
			p.Weight = 0
			p.Confidence = 0
			p.Frequency = 0
			p.Evidence = nil
			count++
		}
	}
	if count == 0 {
		t.Fatal("no learned stop evidence")
	}
	return count
}
func longRetention(t *testing.T, s longSpec, r *BrainRuntime, name string) map[string]any {
	base := l1Load(t, s.CP)
	o := handProbe{base, s.P, 2, s.Shapes}
	n := handProbe{r, s.P, 2, s.Shapes}
	all, not := 0, 0
	drift := 0.
	rr := rand.New(rand.NewSource(5181267))
	for i := 0; i < 48; i++ {
		x := handDraw(rr, i%2 == 0)
		p := o.run(t, s.Q[0], x, "")
		q := n.run(t, s.Q[0], x, "")
		all++
		if len(p.Steps) != len(q.Steps) {
			not++
			continue
		}
		original := true
		for j, a := range p.Steps {
			b := q.Steps[j]
			if !handIDS(a.Query, b.Query) || !handIDS(a.Returned, b.Returned) {
				original = false
			}
			drift = math.Max(drift, math.Abs(a.Value-b.Value))
		}
		if !original {
			not++
		}
	}
	return map[string]any{"branch": name, "previous_chain_cases": all, "previous_chain_changes": not, "previous_chain_max_numeric_drift": drift, "old_numeric_panel": handCompare(t, base, r, s.Q[:6], s.Corpus, s.Shapes), "replay_exact": true}
}
func TestLongHorizonDistinctReaders(t *testing.T) {
	s := longSetup(t)
	z, dir, cp := longLearned(t, s, "distinct", func(r *BrainRuntime) {
		for _, x := range [][2]int{{4, 5}, {5, 6}, {6, 2}, {3, 7}, {7, 8}} {
			to := s.Stop
			if x[1] < 8 {
				to = s.Q[x[1]]
			}
			seen := longLabels(t, s, r, s.Q[x[0]], int64(311081+x[0]), 10, func(int) []k.NodeID { return to }, fmt.Sprintf("distinct-%d-%d", x[0], x[1]))
			t.Log(x, seen)
		}
	})
	base, ablated := l1Load(t, s.CP), l1Load(t, cp)
	knocked := longStopMask(t, s, ablated)
	start := longSnap(t, z)
	rr := rand.New(rand.NewSource(64822519))
	results := []map[string]any{}
	chain := []int{0, 1, 4, 5, 6, 2, 3, 7}
	for wanted := 4; wanted <= 8; wanted++ {
		initial := chain[8-wanted]
		success := 0
		for j := 0; j < 60000 && success < 32; j++ {
			shift := success%2 == 1
			x := handDraw(rr, shift)
			p, v, why := longOracle(initial, x, "distinct")
			if len(p) != wanted || longDistinctCount(p) != wanted || why != "learned-stop" {
				continue
			}
			ok := longRun(t, s, z, s.Q[initial], x, longOpts{Drop: -1, Limit: 12})
			result := map[string]any{"size": wanted, "shift": shift, "seed": initial, "input": x, "oracle": p, "oracle_value": v, "trained": ok,
				"original":     longRun(t, s, base, s.Q[initial], x, longOpts{Drop: -1, Limit: 12}),
				"stop-ablated": longRun(t, s, ablated, s.Q[initial], x, longOpts{Drop: -1, Limit: 12})}
			results = append(results, result)
			success++
		}
		if success != 32 {
			t.Fatal("insufficient independently generated chain cases", wanted, success)
		}
	}
	if !bytes.Equal(start, longSnap(t, z)) {
		t.Fatal("exam wrote checkpoint")
	}
	s1Write(t, filepath.Join(dir, "cases.json"), results)
	report := longRetention(t, s, z, "distinct")
	report["stop_patterns_ablated"] = knocked
	report["sequence"] = z.LastSequence()
	s1Write(t, filepath.Join(dir, "verified.json"), report)
}
func TestLongHorizonReuseAndStop(t *testing.T) {
	s := longSetup(t)
	z, dir, cp := longLearned(t, s, "repeat", func(r *BrainRuntime) {
		longLabels(t, s, r, s.Q[3], 1388911, 12, func(sign int) []k.NodeID {
			if sign == 1 {
				return s.Stop
			}
			return s.Q[3]
		}, "repeat-and-stop-by-observed-output")
	})
	base, ablated := l1Load(t, s.CP), l1Load(t, cp)
	knocked := longStopMask(t, s, ablated)
	start := longSnap(t, z)
	rr := rand.New(rand.NewSource(71215657))
	results := []map[string]any{}
	for wanted := 4; wanted <= 8; wanted++ {
		fills := 0
		for j := 0; j < 90000 && fills < 28; j++ {
			x := handDraw(rr, j%2 == 0)
			path, value, why := longOracle(0, x, "repeat")
			if len(path) != wanted || why != "learned-stop" {
				continue
			}
			results = append(results, map[string]any{"size": wanted, "input": x, "oracle": path, "oracle_value": value, "trained": longRun(t, s, z, s.Q[0], x, longOpts{Drop: -1, Limit: 12}),
				"original": longRun(t, s, base, s.Q[0], x, longOpts{Drop: -1, Limit: 12}), "stop-ablated": longRun(t, s, ablated, s.Q[0], x, longOpts{Drop: -1, Limit: 12})})
			fills++
		}
		if fills != 28 {
			t.Fatal("insufficient stochastic repetition cases", wanted, fills)
		}
	}
	if !bytes.Equal(start, longSnap(t, z)) {
		t.Fatal("exam wrote trained Brain")
	}
	s1Write(t, filepath.Join(dir, "cases.json"), results)
	report := longRetention(t, s, z, "repeat")
	report["stop_patterns_ablated"] = knocked
	report["sequence"] = z.LastSequence()
	s1Write(t, filepath.Join(dir, "verified.json"), report)
}
func TestLongHorizonForkAndJoin(t *testing.T) {
	s := longSetup(t)
	pair := longUnion(s.Q[3], s.Q[5])
	z, dir, cp := longLearned(t, s, "fork", func(r *BrainRuntime) {
		longLabels(t, s, r, s.Q[4], 23771331, 12, func(sign int) []k.NodeID { return pair }, "observed-fork")
		for j := 0; j < 12; j++ {
			for _, sign := range []int{0, 1, 2} {
				longExperienced(t, s, r, longAssoc{pair, sign, s.Q[6], "observed-join"}, .94, fmt.Sprintf("observed-join/%d/%d", j, sign))
			}
		}
		longLabels(t, s, r, s.Q[6], 809711, 10, func(sign int) []k.NodeID { return s.Stop }, "join-terminal")
	})
	// Remove only the learned join patterns; fork and old channels stay intact.
	broken := l1Load(t, cp)
	muted := 0
	for _, p := range broken.brain.Patterns.All() {
		if p.Observation != nil && len(p.Observation.Context) == 1 && handIDS(p.Observation.Context[0], pair) {
			p.Weight = 0
			p.Confidence = 0
			p.Frequency = 0
			p.Evidence = nil
			muted++
		}
	}
	if muted == 0 {
		t.Fatal("join ablation missed targets")
	}
	original := l1Load(t, s.CP)
	start := longSnap(t, z)
	rr := rand.New(rand.NewSource(91771079))
	results := []map[string]any{}
	for j := 0; j < 128; j++ {
		x := handDraw(rr, j%2 == 1)
		y := x
		y[0] = longTruth(4, x)
		level, transfer := longTruth(3, y), longTruth(5, y)
		y[0] = (level + transfer) / 2
		cases := map[string]any{"input": x, "shift": j%2 == 1, "oracle_final": longTruth(6, y), "oracle_branches": []float64{level, transfer}}
		for _, o := range []struct {
			name string
			r    *BrainRuntime
			drop int
		}{
			{"trained", z, -1}, {"original", original, -1}, {"without-left", z, 0}, {"without-right", z, 1}, {"join-ablated", broken, -1},
		} {
			cases[o.name] = longRun(t, s, o.r, s.Q[4], x, longOpts{Drop: o.drop, Limit: 8})
		}
		results = append(results, cases)
	}
	if !bytes.Equal(start, longSnap(t, z)) {
		t.Fatal("test changed fork Brain")
	}
	s1Write(t, filepath.Join(dir, "cases.json"), results)
	report := longRetention(t, s, z, "fork")
	report["join_patterns_ablated"] = muted
	report["sequence"] = z.LastSequence()
	s1Write(t, filepath.Join(dir, "verified.json"), report)
}
func TestLongHorizonObservedValue(t *testing.T) {
	s := longSetup(t)
	modes := []string{"useful-level", "useful-alt", "equal-feedback"}
	built := map[string]*BrainRuntime{}
	facts := map[string][]map[string]any{}
	for _, m := range modes {
		var observed []map[string]any
		final, dir, _ := longLearned(t, s, m, func(r *BrainRuntime) {
			rr := rand.New(rand.NewSource(34837299))
			for i := 0; i < 22; i++ {
				for _, sign := range []int{0, 2} {
					x := handFrame{}
					a := k.CompositionReadout{}
					ok := false
					for attempts := 0; attempts < 256; attempts++ {
						x = handDraw(rr, i%2 == 0)
						o, found := handValue(t, r, s.Q[4], x, s.Shapes)
						if found && handBin(o.NResolution.Value) == sign {
							a = o
							ok = true
							break
						}
					}
					if !ok {
						t.Fatal("no observed cue for usefulness", sign)
					}
					y := x
					y[0] = a.NResolution.Value
					target := longTruth(3, y)
					if m == "useful-alt" {
						target = longTruth(7, y)
					}
					for _, choice := range []int{3, 7} {
						v, known := handValue(t, r, s.Q[choice], y, s.Shapes)
						if !known {
							t.Fatal("missing alternative exposure")
						}
						loss := math.Abs(v.NResolution.Value - target)
						weight := .05 + .90*math.Max(0., 1.-loss/.14)
						if m == "equal-feedback" {
							weight = .50
						}
						longExperienced(t, s, r, longAssoc{s.Q[4], sign, s.Q[choice], "observed-benefit"}, weight, fmt.Sprintf("%s/%d/%d/%d", m, i, sign, choice))
						observed = append(observed, map[string]any{"case": i, "sign": sign, "experienced_after": choice, "measured_outcome": target, "actual_numeric_error": loss, "learning_weight": weight})
					}
				}
			}
		})
		built[m] = final
		facts[m] = observed
		s1Write(t, filepath.Join(dir, "observed-lessons.json"), observed)
		report := longRetention(t, s, final, m)
		report["sequence"] = final.LastSequence()
		s1Write(t, filepath.Join(dir, "verified.json"), report)
	}
	dirs := filepath.Join(s.Root, "out", "value-eval")
	s1Check(t, os.Mkdir(dirs, 0700))
	rr := rand.New(rand.NewSource(275736901))
	results := []map[string]any{}
	for j := 0; j < 144; j++ {
		x := handDraw(rr, j%2 == 1)
		y := x
		y[0] = longTruth(4, x)
		r := map[string]any{"input": x, "oracle_level": longTruth(3, y), "oracle_alt": longTruth(7, y), "shift": j%2 == 1, "theory_sign": handBin(y[0])}
		for _, m := range modes {
			r[m] = longRun(t, s, built[m], s.Q[4], x, longOpts{Drop: -1, Limit: 2})
		}
		results = append(results, r)
	}
	s1Write(t, filepath.Join(dirs, "cases.json"), results)
}

func TestLongHorizonArchivedBaselineBehavior(t *testing.T) {
	s := longSetup(t)
	file := filepath.Join(s.Root, "direct", "evidence", "trials.json")
	raw, e := os.ReadFile(file)
	s1Check(t, e)
	var saved []struct {
		Values  handFrame
		Trained handRun
	}
	s1Check(t, json.Unmarshal(raw, &saved))
	if len(saved) != 288 {
		t.Fatal("unexpected archived test panel")
	}
	r := l1Load(t, s.CP)
	p := handProbe{r, s.P, 2, s.Shapes}
	before := longSnap(t, r)
	for i, row := range saved {
		v := p.run(t, s.Q[0], row.Values, "")
		a, err := json.Marshal(v)
		s1Check(t, err)
		b, err := json.Marshal(row.Trained)
		s1Check(t, err)
		if !bytes.Equal(a, b) {
			t.Fatalf("previous behavior changed in fixture %d", i)
		}
	}
	if !bytes.Equal(before, longSnap(t, r)) {
		t.Fatal("baseline comparison wrote canonical state")
	}
	s1Write(t, filepath.Join(s.Root, "out", "baseline-comparison.json"), map[string]any{"source": 81213, "same_paths_values_confidence": len(saved), "equal": true})
}

// Read the frozen-zero channels from observed historical exposures. This
// adapts the payload only *after* the native forecast has supplied the target.
// It never decides which reader to invoke or modifies that reader.
func longZeroMask(t *testing.T, s longSpec, r *BrainRuntime) map[string][][]bool {
	file, e := os.Open(filepath.Join(s.Root, "source-81138.wal"))
	s1Check(t, e)
	defer file.Close()
	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 65536), 32<<20)
	out := map[string][][]bool{}
	counts := map[string]int{}
	for scanner.Scan() {
		if !bytes.Contains(scanner.Bytes(), []byte(`"type":"composition_exposure"`)) {
			continue
		}
		var item struct {
			E *struct {
				Resolution *struct {
					Fit, Check []struct {
						Input struct{ Words, Sequence [][]float64 }
					}
				}
			} `json:"composition_exposure"`
		}
		s1Check(t, json.Unmarshal(scanner.Bytes(), &item))
		if item.E == nil || item.E.Resolution == nil {
			continue
		}
		for _, z := range append(item.E.Resolution.Fit, item.E.Resolution.Check...) {
			if len(z.Input.Words) != 1 {
				continue
			}
			q := r.brain.DirectHandoffQuery(z.Input.Words[0])
			if len(q) == 0 {
				continue
			}
			key := handKey(q)
			if len(z.Input.Sequence) != s.Shapes[key] {
				continue
			}
			if counts[key] == 0 {
				out[key] = make([][]bool, len(z.Input.Sequence))
				for i := range out[key] {
					out[key][i] = []bool{true, true, true, true, true, true}
				}
			}
			counts[key]++
			for i, x := range z.Input.Sequence {
				for j := 0; j < len(x)-1 && j < 6; j++ {
					if x[j] != 0 {
						out[key][i][j] = false
					}
				}
			}
		}
	}
	s1Check(t, scanner.Err())
	for id, n := range counts {
		if n < 12 {
			delete(out, id)
		}
	}
	return out
}
func longMeasured(t *testing.T, s longSpec, r *BrainRuntime, q []k.NodeID, x handFrame, z map[string][][]bool) (k.CompositionReadout, bool) {
	if z == nil {
		return handValue(t, r, q, x, s.Shapes)
	}
	in := handInput(x)
	key := handKey(q)
	n := s.Shapes[key]
	if n < 1 || n > len(in.Sequence) {
		return k.CompositionReadout{Status: "unknown-frame-contract"}, false
	}
	in.Sequence = in.Sequence[len(in.Sequence)-n:]
	for i, row := range z[key] {
		for j, zero := range row {
			if zero {
				in.Sequence[i][j] = 0
			}
		}
	}
	v, e := r.brain.DirectHandoffRead(r.composition.Config, q, in, s1Base)
	s1Check(t, e)
	return v, v.NResolution != nil && len(v.NResolution.Units) > 0
}
func TestLongHorizonRecheckSensorContracts(t *testing.T) {
	s := longSetup(t)
	dir := filepath.Join(s.Root, "out")
	r := l1Load(t, filepath.Join(dir, "distinct", "candidate.json"))
	zeros := longZeroMask(t, s, r)
	if !zeros[handKey(s.Q[7])][0][1] {
		t.Fatal("calibrated Level reader expected zero in channel 2")
	}
	var input []struct {
		Size, Seed  int
		Input       handFrame
		Oracle      []int
		OracleValue float64 `json:"oracle_value"`
	}
	b, e := os.ReadFile(filepath.Join(dir, "distinct", "cases.json"))
	s1Check(t, e)
	s1Check(t, json.Unmarshal(b, &input))
	result := []map[string]any{}
	for _, x := range input {
		y := longRun(t, s, r, s.Q[x.Seed], x.Input, longOpts{Drop: -1, Limit: 12, Zeros: zeros})
		result = append(result, map[string]any{"size": x.Size, "oracle": x.Oracle, "oracle_value": x.OracleValue, "corrected-io": y})
	}
	s1Write(t, filepath.Join(dir, "distinct", "io-recheck.json"), result)
}
func TestLongHorizonObservedValueWithContract(t *testing.T) {
	s := longSetup(t)
	root := filepath.Join(s.Root, "out")
	zeros := longZeroMask(t, s, l1Load(t, s.CP))
	modes := []string{"value-contract-level", "value-contract-alt", "value-contract-equal"}
	fitted := map[string]*BrainRuntime{}
	for _, m := range modes {
		evidence := []map[string]any{}
		r0, dir, _ := longLearned(t, s, m, func(r *BrainRuntime) {
			rr := rand.New(rand.NewSource(71281341))
			for k0 := 0; k0 < 16; k0++ {
				for _, b := range []int{0, 2} {
					x := handFrame{}
					read := k.CompositionReadout{}
					ok := false
					for j := 0; j < 256; j++ {
						x = handDraw(rr, k0%2 == 1)
						a, known := longMeasured(t, s, r, s.Q[4], x, zeros)
						if known && handBin(a.NResolution.Value) == b {
							read = a
							ok = true
							break
						}
					}
					if !ok {
						t.Fatal("no factual cue for weight", b)
					}
					x[0] = read.NResolution.Value
					target := longTruth(3, x)
					if m == "value-contract-alt" {
						target = longTruth(7, x)
					}
					for _, q := range []int{3, 7} {
						y, present := longMeasured(t, s, r, s.Q[q], x, zeros)
						if !present {
							t.Fatal("old reader not present")
						}
						loss := math.Abs(y.NResolution.Value - target)
						weight := .05 + .90*math.Max(0, 1-loss/.14)
						if m == "value-contract-equal" {
							weight = .50
						}
						ref := fmt.Sprintf("%s/%d/%d/%d", m, k0, b, q)
						longExperienced(t, s, r, longAssoc{s.Q[4], b, s.Q[q], "numeric-outcome-benefit-with-layout"}, weight, ref)
						evidence = append(evidence, map[string]any{"sample": k0, "sign": b, "experienced_after": q, "target": target, "used": y.NResolution.Value, "loss": loss, "learner_weight": weight})
					}
				}
			}
		})
		s1Write(t, filepath.Join(dir, "observed-lessons.json"), evidence)
		report := longRetention(t, s, r0, m)
		report["sequence"] = r0.LastSequence()
		s1Write(t, filepath.Join(dir, "verified.json"), report)
		fitted[m] = r0
	}
	exam := filepath.Join(root, "value-contract-eval")
	s1Check(t, os.Mkdir(exam, 0700))
	base := l1Load(t, s.CP)
	rr := rand.New(rand.NewSource(173566987))
	cases := []map[string]any{}
	for i := 0; i < 144; i++ {
		x := handDraw(rr, i%2 == 0)
		a, ok := longMeasured(t, s, base, s.Q[4], x, zeros)
		if !ok {
			t.Fatal("initial old reader unavailable")
		}
		y := x
		y[0] = a.NResolution.Value
		al, alok := longMeasured(t, s, base, s.Q[7], y, zeros)
		lv, lvok := longMeasured(t, s, base, s.Q[3], y, zeros)
		if !alok || !lvok {
			t.Fatal("forced comparator missing")
		}
		v := map[string]any{"input": x, "shift": i%2 == 0, "oracle_level": longTruth(3, y), "oracle_alt": longTruth(7, y), "forced_level": lv.NResolution.Value, "forced_alt": al.NResolution.Value}
		for _, m := range modes {
			v[m] = longRun(t, s, fitted[m], s.Q[4], x, longOpts{Drop: -1, Limit: 2, Zeros: zeros})
		}
		cases = append(cases, v)
	}
	s1Write(t, filepath.Join(exam, "cases.json"), cases)
}

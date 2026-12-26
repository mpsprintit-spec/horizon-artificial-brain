//go:build horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	gort "runtime"
	"sort"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

func propTime(r *BrainRuntime) time.Time {
	return s1Base.Add(40 * time.Second).Add(time.Duration(r.LastSequence()-82300) * time.Millisecond)
}
func propWorld(pop [][]k.NodeID, x, c float64, side int, nuisance bool) map[k.NodeID]float64 {
	m := map[k.NodeID]float64{}
	for _, id := range pop[5] {
		m[id] = x
	}
	// Actual observed context gives no effector labels. Same control policy.
	for _, id := range pop[3+side] {
		m[id] = c
	}
	if nuisance {
		for _, id := range pop[8] {
			m[id] = .2
		}
	}
	return m
}

type propTrialOut struct {
	Reward, Net                                 float64
	First                                       int
	Decisions, Ops, Reads, PolicyReads, Updated int
}

func propTrial(t *testing.T, r *BrainRuntime, pop [][]k.NodeID, x map[k.NodeID]float64, side, forced int, name, pair string) propTrialOut {
	t.Helper()
	call := func(c NativeControlCommand) NativeControlResult {
		v, e := r.ApplyNativeControl(c, propTime(r))
		s1Check(t, e)
		return v
	}
	s := r.brain.NativeControlSnapshot()
	if len(s.Config.Operations) != 2 || s.Config.Operations[0].Kind != "propagate" || s.Config.Operations[1].Kind != "stop" {
		t.Fatal("non historical operation set", s.Config)
	}
	tr := pair != ""
	call(NativeControlCommand{ID: name, Begin: &NativeBegin{EpisodeID: name, Training: tr, Intervention: tr, MatchKey: pair, Observation: &NativeObservation{Source: "physical-aperture-virtual", SampleID: name, State: x}}})
	step := NativeStep{EpisodeID: name}
	if forced >= 0 {
		if tr {
			step.ExperimentAction = &forced
		} else {
			step.ActionOverride = &forced
		}
	}
	first := call(NativeControlCommand{ID: name + "-first", Step: &step})
	ans := propTrialOut{First: first.Readout.Action, Decisions: 1, Reads: first.Work.ReadSynapses, PolicyReads: first.Readout.StructuralReads + first.Readout.ParameterReads}
	last := first
	if !first.Stopped {
		ans.Ops++
		// One physical propagation tick per experimental aperture; STOP closes
		// the measurement. Only first action is chosen/tested by this assay.
		one := 1
		halt := NativeStep{EpisodeID: name}
		if tr {
			halt.ExperimentAction = &one
		} else {
			halt.ActionOverride = &one
		}
		last = call(NativeControlCommand{ID: name + "-meter-close", Step: &halt})
		ans.Decisions++
		ans.PolicyReads += last.Readout.StructuralReads + last.Readout.ParameterReads
	}
	// The same propagation can be useful or harmful: virtual physical aperture
	// must either pass into downstream mass or isolate it. Observation precedes
	// operator decision; its success meter is returned only after actual tick.
	measured := math.Min(1, flexMean(last.State, pop[6])+flexMean(last.State, pop[7]))
	ans.Reward = measured
	if side == 1 {
		ans.Reward = 1 - measured
	}
	out := NativeOutcome{EpisodeID: name, TraceDigest: last.TraceDigest, Source: "physical-aperture-virtual", OutcomeID: name, Provenance: "observed-environment", Reward: ans.Reward, Learn: tr, ContrastID: pair}
	if tr {
		out.ContrastMode = "action"
	}
	o := call(NativeControlCommand{ID: name + "-reward", Outcome: &out})
	ans.Net = o.Learning.Return
	ans.Updated = o.Learning.UpdatedSynapses
	return ans
}

func propSize(r *BrainRuntime) [3]int {
	n := r.brain.Registry.Nodes()
	s := 0
	for _, a := range n {
		for _, b := range a.Synapses {
			s += len(b)
		}
	}
	return [3]int{len(n), s, len(r.brain.Patterns.All())}
}

type propMetric struct {
	Cases, Correct, Abstain, Alternate, Reads, Op, Policy int
	Utility, Regret, AllocMB, MedianMS, P95MS             float64
}

func propTimers(m *propMetric, times []float64) {
	sort.Float64s(times)
	n := len(times)
	if n == 0 {
		return
	}
	m.MedianMS = times[n/2]
	m.P95MS = times[max(0, int(math.Ceil(.95*float64(n)))-1)]
}

func TestPropConsequences(t *testing.T) {
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	base, _ := prepRetina(t, 1, 128)
	fit, _ := prepRetina(t, 1, 128)
	cold, _ := prepRetina(t, 1, 128)
	first := fit.brain.NativeControlSnapshot()
	for _, from := range first.ParameterSources() {
		for _, g := range first.Outputs {
			for _, to := range g {
				e := cold.brain.Registry.GetByID(from).Synapses[to][0]
				e.Weight = 0
				e.Dynamic.Weight = 0
			}
		}
	}
	randomized := rand.New(rand.NewSource(8195519))
	for j := 0; j < 20; j++ {
		x := .38 + randomized.Float64()*.30
		c := .24 + randomized.Float64()*.26
		side := (j / 2) % 2
		obs := propWorld(pop, x, c, side, j%2 == 0)
		for z, r := range []*BrainRuntime{fit, cold} {
			pair := fmt.Sprintf("aperture-%d-%d", z, j)
			for a := 0; a < 2; a++ {
				propTrial(t, r, pop, obs, side, (a+j)%2, fmt.Sprintf("%s-%d", pair, a), pair)
			}
		}
	}
	s1Check(t, fit.Checkpoint(filepath.Join(os.Getenv("PROP_OUT"), "c-candidate.json")))
	t.Logf("C train 20 factual pairs: old starts %d policy updates, fit %d, no-prior matched comparison %d; size %v -> %v", first.Updates, fit.brain.NativeControlSnapshot().Updates, cold.brain.NativeControlSnapshot().Updates, propSize(base), propSize(fit))
	for split := 0; split < 3; split++ {
		metrics := []propMetric{{}, {}, {}}
		tm := make([][]float64, 3)
		for j := 0; j < 20; j++ {
			c := .28 + .019*float64(j%10)
			x := .41 + .022*float64(j%7)
			nuisance := j%2 == 0
			if split == 1 {
				c = .14 + .037*float64(j%10)
				x = .23 + .07*float64(j%8)
				nuisance = true
			}
			side := j % 2
			visible := side
			if split == 2 {
				visible = 0
			} // Same visible state, opposite actual outcomes: context ablation.
			obs := propWorld(pop, x, c, visible, nuisance)
			a := propTrial(t, base, pop, obs, side, 0, fmt.Sprintf("factual%d-%d-prop", split, j), "")
			b := propTrial(t, base, pop, obs, side, 1, fmt.Sprintf("factual%d-%d-stop", split, j), "")
			oracle := a
			if b.Net > a.Net {
				oracle = b
			}
			for p, r := range []*BrainRuntime{base, fit, cold} {
				start := time.Now()
				v := propTrial(t, r, pop, obs, side, -1, fmt.Sprintf("acted%d-%d-%d", split, j, p), "")
				tm[p] = append(tm[p], float64(time.Since(start))/1e6)
				m := &metrics[p]
				m.Cases++
				m.Utility += v.Net
				m.Regret += oracle.Net - v.Net
				m.Op += v.Ops
				m.Reads += v.Reads
				m.Policy += v.PolicyReads
				if v.First == oracle.First {
					m.Correct++
				}
			}
		}
		for p := range metrics {
			m := &metrics[p]
			m.Utility /= float64(m.Cases)
			m.Regret /= float64(m.Cases)
			propTimers(m, tm[p])
			t.Logf("C split=%d model=%d %+v", split, p, *m)
		}
	}
}

type propCase struct {
	X              handFrame
	Signal, Target float64
	Env, Bin       int
	Split          string
}
type propRead struct {
	Value   float64
	Reads   int
	Quality float64
	Nodes   []k.NodeID
}
type propRow struct {
	Case                     propCase
	Model                    string
	Selected, Best           []k.NodeID
	Confidence, Net, BestNet float64
	Alternatives             []k.PopulationAlternative
	Known, Correct           bool
	CandidateReads           int
}

func propReader(t *testing.T, s longSpec, r *BrainRuntime, ids []k.NodeID, x handFrame, z map[string][][]bool) propRead {
	t.Helper()
	v, ok := longMeasured(t, s, r, ids, x, z)
	if !ok {
		t.Fatal("missing prior numeric capability", ids, v.Status)
	}
	return propRead{Value: v.NResolution.Value, Nodes: ids}
}
func propNet(measure, actual float64) float64 {
	return 1 - math.Min(1, math.Abs(measure-actual)/.60) - .04
}
func propRouteSample(t *testing.T, s longSpec, r *BrainRuntime, z map[string][][]bool, rr *rand.Rand, mode, bin int, split string) propCase {
	for i := 0; i < 180; i++ {
		x := handDraw(rr, split != "normal")
		if split == "novel-regime" {
			x[2] = .64*x[0] + .24*x[2]
			x[3] = .57*x[2] + .2*x[3]
		}
		in := propReader(t, s, r, s.Q[6], x, z)
		if handBin(in.Value) != bin {
			continue
		}
		x[0] = in.Value
		var actual float64
		// Only the virtual meter law. It is never encoded as an answer, ID,
		// routing command or score used by held-out selection.
		if (mode == 0) == (bin == 0) {
			actual = .66*x[0]*x[0] - .22
		} else {
			actual = .44*x[2] + .23*x[0] - .18*x[3]
		}
		if mode == 2 {
			actual = .55*math.Abs(x[0]-x[1]) - .20
		}
		return propCase{X: x, Signal: in.Value, Target: actual, Env: mode, Bin: bin, Split: split}
	}
	t.Fatal("no measurable source value under sampling cap", mode, bin, split)
	return propCase{}
}
func propRouteTrace(s longSpec, pop [][]k.NodeID, c propCase, removeContext bool, actual []k.NodeID) *k.ObservationTrace {
	// The pre-existing L1 sign carriers transmit the value bin; the exact
	// value remains in the register for numeric consumption. IDs in Context
	// are observed modes (not destinations). Both routes are attempted in training.
	a := &k.ObservationTrace{Stimulus: [][]k.NodeID{s.P[c.Bin]}, Context: [][]k.NodeID{s.Q[6]}}
	if !removeContext {
		a.Data = [][]k.NodeID{pop[[]int{3, 4, 8}[c.Env]]}
	}
	if len(actual) != 0 {
		a.Stimulus = append(a.Stimulus, actual)
	}
	return a
}

// Relayout only the existing observed modes and numeric sign, never an
// action ID. This tests whether preserving context in the recurrent sequence
// rather than a side channel is sufficient to overcome native competition.
func propRelayout(a *k.ObservationTrace, model string) {
	if model != "ordered" || len(a.Data) != 1 {
		return
	}
	a.Stimulus = append(k.ClonePopulationFrames(a.Data), a.Stimulus...)
	a.Data = nil
}

func propRouteTrain(t *testing.T, s longSpec, r, measure *BrainRuntime, pop [][]k.NodeID, z map[string][][]bool, cases []propCase, model string, heads []int) {
	t.Helper()
	for i, c := range cases {
		saved := make([]float64, len(heads))
		for j, h := range heads {
			saved[j] = propNet(propReader(t, s, measure, s.Q[h], c.X, z).Value, c.Target)
		}
		for q := range heads {
			// Balance exposure order, never submit a 'correct' choice. Every trial
			// measures the consequences from executing its own pre-existing reader.
			j := (q + i) % len(heads)
			h := heads[j]
			u := saved[j]
			if model == "equal" {
				u = .48
			}
			if model == "wrong-credit" {
				u = saved[len(heads)-1-j]
			}
			amount := .10 + .82*math.Max(0, math.Min(1, u))
			if model == "sensitive" || model == "sensitive-plus-local" || model == "sensitive-wrong-credit" || model == "ordered" {
				if model == "sensitive-wrong-credit" {
					u = saved[len(heads)-1-j]
				}
				// Score the same meter in a narrower range; the threshold is a
				// world error tolerance, not route label or strongest activation.
				// Failed observations still enter with nonzero weight.
				loss := .96 - u
				amount = .025 + .93*math.Exp(-math.Pow(loss/(.09/.60), 2))
			}
			// Fit effect with native recurrent pattern, not a simulated classifier.
			observed := propRouteTrace(s, pop, c, false, s.Q[h])
			propRelayout(observed, model)
			id := fmt.Sprintf("%s-route-%d-%d", model, i, q)
			_, err := r.LearnExperience(learning.Experience{NeuralSequence: observed.Stimulus, NeuralContext: observed.Context, NeuralData: observed.Data,
				Weight: amount, Confidence: .93, Reliability: .98, Source: "virtual-numerical-aperture", Modality: "physical", ExperienceID: id, EpisodeID: id, IndependenceGroup: id, CausalGroup: "pair-measured-local-route"}, propTime(r))
			s1Check(t, err)
		}
	}
}
func propEval(t *testing.T, s longSpec, r, measure *BrainRuntime, pop [][]k.NodeID, z map[string][][]bool, cases []propCase, model string, heads []int, removeContext, DropPayload bool) (propMetric, []propRow) {
	t.Helper()
	var m propMetric
	var rows []propRow
	var times []float64
	var allocations uint64
	for _, c := range cases {
		best := 0.0
		var bestIds []k.NodeID
		for _, h := range heads {
			u := propNet(propReader(t, s, measure, s.Q[h], c.X, z).Value, c.Target)
			if bestIds == nil || u > best {
				best, bestIds = u, s.Q[h]
			}
		}
		at := propTime(r)
		allocBefore := propAlloc()
		start := time.Now()
		trace := propRouteTrace(s, pop, c, removeContext, nil)
		if len(model) > 8 && model[:8] == "ordered-" {
			propRelayout(trace, "ordered")
		}
		a := r.activation.PreviewLearnedPopulation(trace, at)
		v := propRow{Case: c, Model: model, Best: bestIds, BestNet: best, Confidence: a.Confidence, Alternatives: a.Alternatives}
		if a != nil && a.Confidence > ContinuationConfidenceGate {
			groups := r.brain.HandoffGroupFromForecast(a.NodeIDs)
			if len(groups) == 1 {
				var x = c.X
				if DropPayload {
					x[0] = 0
				}
				read := propReader(t, s, r, groups[0], x, z)
				v.Net = propNet(read.Value, c.Target)
				v.Known = true
				v.Selected = groups[0]
				v.Correct = v.Net >= best-1e-9
				m.Op++
			}
		}
		times = append(times, float64(time.Since(start))/1e6)
		allocations += propAlloc() - allocBefore
		m.Cases++
		if !v.Known {
			m.Abstain++
		} else if v.Correct {
			m.Correct++
		}
		m.Utility += v.Net
		m.Regret += best - v.Net
		rows = append(rows, v)
	}
	m.AllocMB = float64(allocations) / 1e6
	m.Utility /= float64(m.Cases)
	m.Regret /= float64(m.Cases)
	propTimers(&m, times)
	return m, rows
}

func TestPropRouteUtility(t *testing.T) {
	s := longSetup(t)
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	baseline, _ := prepRetina(t, 1, 128)
	z := longZeroMask(t, s, l1Load(t, s.CP))
	rr := rand.New(rand.NewSource(66478002))
	var training, next, held, shift, unseen []propCase
	for _, bin := range []int{0, 2} {
		for _, mode := range []int{0, 1, 2} {
			for j := 0; j < 18; j++ {
				w := propRouteSample(t, s, baseline, z, rr, mode, bin, "normal")
				if mode == 2 {
					next = append(next, w)
				} else {
					training = append(training, w)
				}
			}
			for j := 0; j < 12; j++ {
				w := propRouteSample(t, s, baseline, z, rr, mode, bin, "normal")
				if mode == 2 {
					unseen = append(unseen, w)
				} else {
					held = append(held, w)
					shift = append(shift, propRouteSample(t, s, baseline, z, rr, mode, bin, "novel-regime"))
				}
			}
		}
	}
	oracleHeads := []int{1, 2}
	var traces []propRow
	for m, model := range []string{"baseline", "equal", "wrong-credit", "benefit", "benefit-plus-local", "sensitive", "sensitive-plus-local", "sensitive-wrong-credit"} {
		r := baseline
		if m > 0 {
			r, _ = prepRetina(t, 1, 128)
			kind := model
			if m == 4 {
				kind = "benefit"
			}
			if m == 6 {
				kind = "sensitive"
			}
			propRouteTrain(t, s, r, baseline, pop, z, training, kind, oracleHeads)
			if m == 4 || m == 6 {
				propRouteTrain(t, s, r, baseline, pop, z, next, model, []int{1, 2, 4})
			}
		}
		for _, f := range []struct {
			title        string
			panel        []propCase
			h            []int
			noCtx, noVal bool
		}{
			{"held", held, oracleHeads, false, false}, {"shift", shift, oracleHeads, false, false}, {"unseen-context", unseen, []int{1, 2, 4}, false, false}, {"context-off", held, oracleHeads, true, false}, {"value-off", held, oracleHeads, false, true},
		} {
			stats, log := propEval(t, s, r, baseline, pop, z, f.panel, model+"-"+f.title, f.h, f.noCtx, f.noVal)
			t.Logf("route %s/%s %+v", model, f.title, stats)
			traces = append(traces, log...)
		}
		t.Logf("route %s size=%v", model, propSize(r))
		if m >= 3 {
			s1Check(t, r.Checkpoint(filepath.Join(os.Getenv("PROP_OUT"), model+"-candidate.json")))
		}
		if model == "sensitive" || model == "benefit" {
			off := integratedMask(r, func(p *k.PatternSynapse) bool {
				return p.ID > 377 && handIDS(p.Observation.Stimulus[len(p.Observation.Stimulus)-1], s.Q[1])
			})
			stats, log := propEval(t, s, r, baseline, pop, z, held, model+"-learned-path-off", []int{2}, false, false)
			before, after := 0, 0
			for _, v := range log {
				if (v.Case.Env == 0) == (v.Case.Bin == 0) {
					before++
					if v.Known && handIDS(v.Selected, s.Q[2]) {
						after++
					}
				}
			}
			t.Logf("route %s learned-path-off: disabled %d, supported other reader for originally Square law %d/%d; stats=%+v", model, off, after, before, stats)
			traces = append(traces, log...)
		}
	}
	s1Write(t, filepath.Join(os.Getenv("PROP_OUT"), "route-cases.json"), traces)
}
func propAlloc() uint64 { var m gort.MemStats; gort.ReadMemStats(&m); return m.TotalAlloc }

func TestPropCAlias(t *testing.T) {
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	for _, arm := range []string{"parent", "c"} {
		r, _ := prepRetina(t, 1, 128)
		if arm == "c" {
			r = l1Load(t, filepath.Join(os.Getenv("PROP_OUT"), "c-candidate.json"))
		}
		var maxGap float64
		same, flips, rewardReverse := 0, 0, 0
		for j := 0; j < 16; j++ {
			a, b := propWorld(pop, .41+.021*float64(j%7), .23+.027*float64(j%8), 0, j%2 == 0), propWorld(pop, .41+.021*float64(j%7), .23+.027*float64(j%8), 1, j%2 == 0)
			pa, e := r.brain.NativePolicy(a, true, 0)
			s1Check(t, e)
			pb, e := r.brain.NativePolicy(b, true, 0)
			s1Check(t, e)
			gap := math.Abs((pa.Values[0] - pa.Values[1]) - (pb.Values[0] - pb.Values[1]))
			same += boolIntProp(gap < 1e-12)
			flips += boolIntProp(pa.Action != pb.Action)
			maxGap = math.Max(maxGap, gap)
			qr := propTrial(t, r, pop, a, 0, 0, fmt.Sprintf("alias-%d-a", j), "")
			qs := propTrial(t, r, pop, a, 0, 1, fmt.Sprintf("alias-%d-b", j), "")
			tr := propTrial(t, r, pop, b, 1, 0, fmt.Sprintf("alias-%d-c", j), "")
			ts := propTrial(t, r, pop, b, 1, 1, fmt.Sprintf("alias-%d-d", j), "")
			rewardReverse += boolIntProp((qr.Net-qs.Net)*(tr.Net-ts.Net) < 0)
		}
		t.Logf("C alias %s pairs identical advantage=%d/16 changed action=%d/16 max advantage gap=%.12g actual optimal reversed=%d/16 encoder=%s", arm, same, flips, maxGap, rewardReverse, r.brain.NativeControlSnapshot().Config.Encoder)
	}
}
func boolIntProp(x bool) int {
	if x {
		return 1
	}
	return 0
}

func TestPropSourceChange(t *testing.T) {
	s := longSetup(t)
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	r, _ := prepRetina(t, 1, 128)
	z := longZeroMask(t, s, l1Load(t, s.CP))
	for _, arm := range []string{"baseline", "benefit", "sensitive"} {
		rr := rand.New(rand.NewSource(713275))
		fit := r
		if arm != "baseline" {
			fit = l1Load(t, filepath.Join(os.Getenv("PROP_OUT"), arm+"-candidate.json"))
		}
		n, correct, covered := 0, 0, 0
		for j := 0; j < 48; j++ {
			x := handDraw(rr, j%2 == 0)
			actual := propReader(t, s, r, s.Q[0], x, z)
			bin := handBin(actual.Value)
			if bin == 1 {
				continue
			}
			x[0] = actual.Value
			mode := j % 2
			c := propCase{X: x, Signal: actual.Value, Env: mode, Bin: bin, Split: "other-reader"}
			if (mode == 0) == (bin == 0) {
				c.Target = .66*x[0]*x[0] - .22
			} else {
				c.Target = .44*x[2] + .23*x[0] - .18*x[3]
			}
			tr := propRouteTrace(s, pop, c, false, nil)
			tr.Context[0] = actual.Nodes // replace with the upstream node that really executed
			p := fit.activation.PreviewLearnedPopulation(tr, propTime(fit))
			n++
			if p.Confidence <= ContinuationConfidenceGate {
				continue
			}
			gs := fit.brain.HandoffGroupFromForecast(p.NodeIDs)
			if len(gs) != 1 {
				continue
			}
			covered++
			v := propNet(propReader(t, s, fit, gs[0], x, z).Value, c.Target)
			oa := propNet(propReader(t, s, r, s.Q[1], x, z).Value, c.Target)
			ob := propNet(propReader(t, s, r, s.Q[2], x, z).Value, c.Target)
			if v >= math.Max(oa, ob)-1e-9 {
				correct++
			}
		}
		t.Logf("actual source changed Ordering→Trend model=%s eligible=%d acted=%d best=%d", arm, n, covered, correct)
	}
}

func TestPropOrdered(t *testing.T) {
	s := longSetup(t)
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	r, _ := prepRetina(t, 1, 128)
	base, _ := prepRetina(t, 1, 128)
	z := longZeroMask(t, s, l1Load(t, s.CP))
	rr := rand.New(rand.NewSource(66478002))
	var teach, held, shift []propCase
	for _, b := range []int{0, 2} {
		for f := 0; f <= 2; f++ {
			for j := 0; j < 18; j++ {
				c := propRouteSample(t, s, base, z, rr, f, b, "normal")
				if f < 2 {
					teach = append(teach, c)
				}
			}
			for j := 0; j < 12; j++ {
				c := propRouteSample(t, s, base, z, rr, f, b, "normal")
				if f < 2 {
					held = append(held, c)
					shift = append(shift, propRouteSample(t, s, base, z, rr, f, b, "novel-regime"))
				}
			}
		}
	}
	propRouteTrain(t, s, r, base, pop, z, teach, "ordered", []int{1, 2})
	for i, panel := range [][]propCase{held, shift} {
		name := fmt.Sprintf("ordered-%d", i)
		o, trace := propEval(t, s, r, base, pop, z, panel, name, []int{1, 2}, false, false)
		t.Logf("%s %+v shape=%v", name, o, propSize(r))
		s1Write(t, filepath.Join(os.Getenv("PROP_OUT"), name+".json"), trace)
	}
	s1Check(t, r.Checkpoint(filepath.Join(os.Getenv("PROP_OUT"), "ordered-candidate.json")))
}

func TestPropPolicyInterference(t *testing.T) {
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	base, _ := prepRetina(t, 1, 128)
	fit := l1Load(t, filepath.Join(os.Getenv("PROP_OUT"), "c-candidate.json"))
	var labels struct {
		OldAD struct{ C flexPolicyMetrics } `json:"old_ad"`
		OldE1 e1Metrics                     `json:"old_e1"`
	}
	s1Read(t, filepath.Join(os.Getenv("PROP_OUT"), "retention-c", "retention.json"), &labels)
	for _, arm := range []string{"unchanged candidate", "rewind only policy on disposable copy"} {
		if arm != "unchanged candidate" {
			x := fit.brain.NativeControlSnapshot()
			for _, i := range x.ParameterSources() {
				for _, o := range x.Outputs {
					for _, j := range o {
						p := base.brain.Registry.GetByID(i).Synapses[j][0]
						q := fit.brain.Registry.GetByID(i).Synapses[j][0]
						q.Weight = p.Weight
						q.Dynamic.Weight = p.Dynamic.Weight
						q.Inhibitory = p.Inhibitory
					}
				}
			}
		}
		c, e1 := 0, 0
		for _, v := range labels.OldAD.C.Probes {
			p, e := fit.brain.NativePolicy(flexCState(pop, v.Condition, v.Amplitude), true, 0)
			s1Check(t, e)
			c += boolIntProp(p.Action == v.Optimal)
		}
		for _, v := range labels.OldE1.Probes {
			p, e := fit.brain.NativePolicy(e1State(pop, v.Condition, v.Nuisance, v.Signal, v.Noise), true, 0)
			s1Check(t, e)
			e1 += boolIntProp(p.Action == v.Optimal)
		}
		t.Logf("interference fixed factual historic labels; %s C=%d/6 E1=%d/36", arm, c, e1)
	}
}

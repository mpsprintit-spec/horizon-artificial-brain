//go:build horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"testing"
	"time"
)

type dpEdge struct {
	s, t k.NodeID
	w    float64
}
type dpGraph struct {
	In      map[k.NodeID][]dpEdge
	Layers  [3][]k.NodeID
	Outside []k.NodeID
	Targets []k.NodeID
}

func dpGraphOf(r *BrainRuntime, f sfSpec) dpGraph {
	g := dpGraph{In: map[k.NodeID][]dpEdge{}}
	r.brain.RLock()
	defer r.brain.RUnlock()
	reserved := r.brain.NativeOwnershipLocked()
	for _, n := range r.brain.Registry.Nodes() {
		if reserved.Has(n.ID) {
			continue
		}
		for tar, l := range n.Synapses {
			if !reserved.Has(tar) {
				for _, z := range l {
					if z != nil {
						w := z.Weight * z.Confidence
						if z.Inhibitory {
							w = -w
						}
						g.In[tar] = append(g.In[tar], dpEdge{n.ID, tar, w})
					}
				}
			}
		}
	}
	for id := range g.In {
		sort.Slice(g.In[id], func(i, j int) bool {
			a, b := g.In[id][i], g.In[id][j]
			if a.s == b.s {
				return a.w < b.w
			}
			return a.s < b.s
		})
	}
	g.Targets = longUnion(f.Pop[5], f.Pop[6], f.Pop[7])
	g.Layers[0] = g.Targets
	for h := 1; h < 3; h++ {
		set := map[k.NodeID]bool{}
		for _, id := range g.Layers[h-1] {
			set[id] = true
			for _, z := range g.In[id] {
				if z.w != 0 {
					set[z.s] = true
				}
			}
		}
		for id := range set {
			g.Layers[h] = append(g.Layers[h], id)
		}
		slices.Sort(g.Layers[h])
	}
	known := longUnion(f.Pop...)
	for _, id := range g.Layers[1] {
		if !slices.Contains(known, id) {
			g.Outside = append(g.Outside, id)
		}
	}
	return g
}

var dpQ = []float64{-.85, .73, -.61, .55, -.42, .31, -.19, .18, .42, -.56, .64, -.76, .8, -.87, .42, -.37}

func dpTerms(g dpGraph, state map[k.NodeID]float64, id k.NodeID, a int, mask bool) []float64 {
	p, n := 0., 0.
	if !mask {
		for _, e := range g.In[id] {
			z := e.w * state[e.s]
			if z >= 0 {
				p += z
			} else {
				n -= z
			}
		}
	}
	// Existing neural relationships become two measured drives. No propagation
	// gain, age formula, clipping law or future state is inserted into the row.
	flag := -1.
	if a == 1 {
		flag = 1
	}
	return []float64{state[id] / 2, p / (1 + p), n / (1 + n), flag, 0, 0, 1}
}
func dpInput(g dpGraph, state map[k.NodeID]float64, id k.NodeID, a int, mask bool) k.CompositionInput {
	tol := .025
	return k.CompositionInput{Words: [][]float64{dpQ}, Scene: s1Scene(s1Base.Add(-time.Millisecond)), Sequence: [][]float64{dpTerms(g, state, id, a, mask)}, RequiredPrecision: &tol}
}
func dpAddHidden(g dpGraph, x sfCase, rr *rand.Rand) sfCase {
	p := map[k.NodeID]float64{}
	for id, v := range x.State {
		p[id] = v
	}
	for _, id := range g.Outside {
		if rr.Intn(5) == 0 {
			p[id] = .08 + .38*rr.Float64()
		}
	}
	x.State = p
	return x
}
func dpIntervene(g dpGraph, x sfCase, rr *rand.Rand) sfCase {
	x = dpAddHidden(g, x, rr)
	// Future observation differs because we changed currently measured
	// activity on a real upstream source, not the weights or engine.
	for j, id := range g.Layers[1] {
		if j%3 == 0 {
			if rr.Intn(2) == 0 {
				x.State[id] = .91
			} else {
				x.State[id] = .012
			}
		}
	}
	return x
}

func dpAudit(t *testing.T, f sfSpec, g dpGraph, old, obs *BrainRuntime, root string) {
	rng := rand.New(rand.NewSource(447179))
	n, changed, same, opp := 0, 0, 0, 0
	pairMean, pairDiverge, pairOldSame := 0, 0, 0
	largest := 0.
	for j := 0; j < 48; j++ {
		x := sfDraw(t, f, old, obs, 2*j, j%3, rng)
		xx := dpAddHidden(g, x, rng)
		p, q := sfS1(t, f, old, x, 0), sfS1(t, f, old, xx, 0)
		ya, yb := s1Target(sfOperate(t, obs, f, x.State, 0), f.Pop), s1Target(sfOperate(t, obs, f, xx.State, 0), f.Pop)
		d := sfAbsolute(ya, yb)
		a, b := sfS2(t, f, old, x, 0, p), sfS2(t, f, old, xx, 0, q)
		n++
		if slices.Equal(p, q) && a == b {
			same++
		}
		if d > 1e-9 {
			changed++
		}
		if (sfAbsolute(p, ya) <= .018) != (sfAbsolute(q, yb) <= .018) {
			opp++
		}
		largest = math.Max(largest, d)
		zz := dpAddHidden(g, x, rng)
		for _, pop := range f.Pop {
			for j, id := range pop {
				if id == g.Layers[1][0] && len(pop) >= 2 {
					other := pop[(j+1)%len(pop)]
					zz.State[id] += .04
					zz.State[other] -= .04
				}
			}
		}
		zp := sfS1(t, f, old, zz, 0)
		za := s1Target(sfOperate(t, obs, f, zz.State, 0), f.Pop)
		deg := sfAbsolute(ya, za)
		if slices.EqualFunc(s1Previous(x.State, f.Pop), s1Previous(zz.State, f.Pop), func(a, b float64) bool { return math.Abs(a-b) < 1e-12 }) {
			pairMean++
		}
		if deg > 1e-9 {
			pairDiverge++
		}
		if slices.Equal(p, zp) {
			pairOldSame++
		}
	}
	s1Write(t, filepath.Join(root, "audit-before-education.json"), map[string]any{"matched_input": same, "changed_observed_consequence": changed, "changed_truth_at_tolerance_018": opp, "pairs": n, "max_observed_shift": largest, "same_mean_pairs": pairMean, "mean_alias_changed_truth": pairDiverge, "mean_alias_same_native_S1_output": pairOldSame, "incoming_outside_previous_36": len(g.Outside), "causal_layers": []int{len(g.Layers[0]), len(g.Layers[1]), len(g.Layers[2])}})
}

type dpRow struct {
	X  k.CompositionInput
	Y  float64
	ID string
}

func dpRows(t *testing.T, f sfSpec, g dpGraph, baseline, obs *BrainRuntime, n int, seed int64, correction bool) []dpRow {
	rr := rand.New(rand.NewSource(seed))
	rows := []dpRow{}
	seen := map[string]bool{}
	for j := 0; len(rows) < n; j++ {
		x := sfDraw(t, f, baseline, obs, 2*j, j%3, rr)
		if correction {
			x = dpIntervene(g, x, rr)
		}
		a := j / 2 % 2
		now := x.State
		// The data stream alternates actual one- and two-step transition windows;
		// the second window is historical input to the lesson, never a test input.
		if j%2 == 1 {
			now = sfOperate(t, obs, f, now, 0)
		}
		next := sfOperate(t, obs, f, now, a)
		i := g.Layers[1][rr.Intn(len(g.Layers[1]))]
		if j%3 == 0 {
			i = g.Targets[rr.Intn(len(g.Targets))]
		}
		// Skip trivial inactive nodes in the educational stream. The closed
		// inactive case is handled as an exact structural precondition.
		if correction && j%2 == 0 {
			for _, i2 := range g.Targets {
				if now[i2] != 0 {
					i = i2
					break
				}
			}
		}
		in := dpInput(g, now, i, a, false)
		v := in.Sequence[0]
		if v[0] == 0 && v[1] == 0 && v[2] == 0 {
			continue
		}
		key := fmt.Sprint(v)
		if seen[key] {
			continue
		}
		seen[key] = true
		rows = append(rows, dpRow{in, next[i] / 2, fmt.Sprintf("dp/%d/%d", seed, j)})
	}
	return rows
}
func dpTeach(t *testing.T, r *BrainRuntime, fit, check []dpRow, id string) *CompositionLearningReceipt {
	conv := func(src []dpRow) []k.NObservation {
		out := []k.NObservation{}
		for _, a := range src {
			out = append(out, k.NObservation{Input: a.X, Outcome: a.Y, ObservedAt: s1Base, EpisodeID: a.ID})
		}
		return out
	}
	a, b := conv(fit), conv(check)
	_, q, e := r.LearnCompositionWithDiagnosis(k.CompositionExposure{ID: id, EpisodeID: id, IndependenceGroup: id, CausalGroup: "s2-shared-local-transition", Source: "actual-native-local-state-after", Reliability: 1, Input: a[0].Input, After: s1Scene(s1Base), Motor: []float64{0, 0, 0, 0}, Resolution: &k.NResolutionLesson{Fit: a, Check: b, Proposal: &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: "combined", Fractions: []float64{.015625, .0625, .25, .5}, PreserveShared: true}}}, s1Base)
	s1Check(t, e)
	if q == nil {
		t.Fatal("missing receipt")
	}
	return q
}

type dpRoute struct{ Query, Start, Continue, Done []k.NodeID }

func dpTeachRoutes(t *testing.T, f sfSpec, r *BrainRuntime) dpRoute {
	route := dpRoute{Query: r.brain.DirectHandoffQuery(dpQ)}
	if len(route.Query) == 0 {
		t.Fatal("no learned shared transition")
	}
	ps := []*[]k.NodeID{&route.Start, &route.Continue, &route.Done}
	for i, p := range ps {
		x := make([]float64, 73)
		x[70+i] = 1
		code, e := r.GroundVectorAt(k.NewNeuralVector(x), s1Base)
		s1Check(t, e)
		*p = code.Population
	}
	for i := 0; i < 8; i++ {
		for j, v := range [][3][]k.NodeID{{f.S1Group, route.Start, route.Query}, {route.Query, route.Continue, route.Query}, {route.Query, route.Done, f.Ordering}} {
			id := fmt.Sprintf("shared-local-consequence/%d/%d", i, j)
			_, e := r.LearnExperience(learning.Experience{NeuralSequence: [][]k.NodeID{v[1], v[2]}, NeuralContext: [][]k.NodeID{v[0]}, Source: "observed-local-continuation-role", Modality: "numeric", ExperienceID: id, EpisodeID: id, IndependenceGroup: id, CausalGroup: "s2-shared-local-consequence", Reliability: .97, Confidence: .94, Weight: .94}, s1Base)
			s1Check(t, e)
		}
	}
	return route
}
func dpStep(t *testing.T, r *BrainRuntime, g dpGraph, p dpRoute, state map[k.NodeID]float64, a, level int, mask bool) map[k.NodeID]float64 {
	out := map[k.NodeID]float64{}
	for _, id := range g.Layers[level] {
		in := dpInput(g, state, id, a, mask)
		if in.Sequence[0][0] == 0 && in.Sequence[0][1] == 0 && in.Sequence[0][2] == 0 {
			continue
		}
		out[id] = 2 * sfRead(t, r, p.Query, in)
	}
	return out
}

type dpTrace struct {
	Why                  string
	FinalAction, Reviews int
	Risks                [2]float64
	Steps                [2][][]float64
	Routes               [][]k.NodeID
}

func dpRun(t *testing.T, f sfSpec, g dpGraph, p dpRoute, r *BrainRuntime, x sfCase, H int, mode string) dpTrace {
	active := f.S1Group
	a, phase, step := x.Initial, 0, 0
	state := x.State
	var anchor []float64
	risk := 0.
	tr := dpTrace{Why: "budget", FinalAction: -1}
	for iter := 0; iter < 20; iter++ {
		stage := f.identify(active)
		if handIDS(active, p.Query) {
			stage = 7
		}
		if stage == sfStop {
			tr.Why = "accepted"
			tr.FinalAction = a
			return tr
		}
		if stage == sfDefer {
			tr.Why = "abstain"
			return tr
		}
		var scope []k.NodeID
		signal := 0.
		switch stage {
		case sfForecast:
			anchor = sfS1(t, f, r, x, a)
			tr.Reviews++
			scope = p.Start
		case 7:
			if len(anchor) != 3 || step >= H {
				tr.Why = "bad-state"
				return tr
			}
			next := dpStep(t, r, g, p, state, a, H-step-1, mode == "mask-drive")
			if mode == "hold-first" && step > 0 {
				next = state
			}
			if mode == "reset" && step > 0 {
				next = dpStep(t, r, g, p, x.State, a, H-step-1, false)
			}
			state = next
			v := s1Target(next, f.Pop)
			tr.Steps[a] = append(tr.Steps[a], v)
			risk = math.Max(risk, sfAbsolute(anchor, v))
			tr.Risks[a] = risk
			step++
			scope = p.Continue
			if step == H {
				scope = p.Done
			}
		case sfCompare:
			if step != H {
				tr.Why = "incomplete"
				return tr
			}
			signal = sfCompareRead(t, f, r, risk, x.Tolerance)
		case sfPropagate, sfStay:
			a, phase, step = stage-sfPropagate, 1, 0
			anchor = nil
			state = x.State
			risk = 0
		default:
			tr.Why = "unsupported-stage"
			return tr
		}
		cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{f.Signs[sfBin(signal)]}, Context: [][]k.NodeID{active}, Data: sfPhaseData(f, a, phase)}
		if len(scope) > 0 {
			cue.Stimulus = [][]k.NodeID{scope}
			cue.Data = nil
		}
		o := r.activation.PreviewLearnedPopulation(cue, s1Base)
		tr.Routes = append(tr.Routes, o.NodeIDs)
		if len(o.NodeIDs) == 0 || o.Confidence <= ContinuationConfidenceGate {
			tr.Why = "unknown"
			return tr
		}
		active = o.NodeIDs
	}
	return tr
}

func dpTruth(t *testing.T, f sfSpec, old, obs *BrainRuntime, x sfCase, H, a int) (float64, [][]float64) {
	anchor := sfS1(t, f, old, x, a)
	m, st := 0., x.State
	v := [][]float64{}
	for i := 0; i < H; i++ {
		st = sfOperate(t, obs, f, st, a)
		v = append(v, s1Target(st, f.Pop))
		m = math.Max(m, sfAbsolute(anchor, v[len(v)-1]))
	}
	return m, v
}
func TestS2RecursiveDirectBenchmark(t *testing.T) {
	_, f, pc, cp := reuseSetup(t)
	root := os.Getenv("HORIZON_S2_DEEP_ROOT")
	if root == "" {
		t.Fatal("output required")
	}
	old, obs := l1Load(t, cp), l1Load(t, pc)
	g := dpGraphOf(obs, f)
	features := func(x sfCase, op int) []float64 {
		v := append([]float64{1}, s1Previous(x.State, f.Pop)...)
		v = append(v, sfS1(t, f, old, x, op)...)
		for q := 5; q < 8; q++ {
			p, n := 0., 0.
			for _, id := range f.Pop[q] {
				s := dpTerms(g, x.State, id, op, false)
				p += s[1] / 4
				n += s[2] / 4
			}
			v = append(v, p, n)
		}
		return v
	}
	models := map[[2]int][]float64{}
	mean := map[[2]int]float64{}
	for _, H := range []int{1, 3} {
		for op := 0; op < 2; op++ {
			rng := rand.New(rand.NewSource(920019 + 73*int64(H) + int64(op)))
			X, Y := [][]float64{}, []float64{}
			for i := 0; i < 112; i++ {
				ctx := i / 2 % 2
				x := reuseCase(t, f, old, obs, i, 2*ctx+(i/4%2), i/2%4, rng)
				if ctx == 1 {
					x = dpIntervene(g, x, rng)
				}
				y, _ := dpTruth(t, f, old, obs, x, H, op)
				X = append(X, features(x, op))
				Y = append(Y, y)
				mean[[2]int{H, op}] += y / 112
			}
			models[[2]int{H, op}] = broadFit(X, Y, .003)
		}
	}
	rng := rand.New(rand.NewSource(45019857))
	rows := []map[string]any{}
	for i := 0; i < 48; i++ {
		for ctx := 0; ctx < 2; ctx++ {
			for _, H := range []int{1, 3} {
				x := reuseCase(t, f, old, obs, i, 2*ctx+(i/4%2), i/2%4, rng)
				if ctx == 1 {
					x = dpIntervene(g, x, rng)
				}
				if H == 3 {
					x.Tolerance = []float64{.025, .045, .075, .11}[i/2%4]
				}
				a, b := [2]float64{}, [2]float64{}
				for op := 0; op < 2; op++ {
					a[op] = math.Max(0, broadDot(features(x, op), models[[2]int{H, op}]))
					b[op] = mean[[2]int{H, op}]
				}
				rows = append(rows, map[string]any{"i": i, "h": H, "ctx": ctx, "initial": x.Initial, "tol": x.Tolerance, "direct": a, "fit_mean": b})
			}
		}
	}
	s1Write(t, filepath.Join(root, "benchmark.json"), map[string]any{"rows": rows, "fit_per_operation_horizon": 112, "not_a_native_brain": true})
}

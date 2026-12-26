//go:build horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"testing"

	act "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

type sfSpec struct {
	Pop                                    [][]k.NodeID
	S1                                     [3][]k.NodeID
	S1Group, S2, Ordering, Terminal, Defer []k.NodeID
	Actions                                [2][]k.NodeID
	Phase                                  [2][]k.NodeID
	Signs                                  [3][]k.NodeID
	Native                                 [2]k.NativeOperation
}
type sfCase struct {
	ID                            int
	Regime, Initial               int
	Tolerance                     float64
	State                         map[k.NodeID]float64
	Previous, History             []float64
	PreviousAction, HistoryAction int
}
type sfMath struct {
	Forecast, Actual            []float64
	Estimate, Error, Comparison float64
}
type sfStep struct {
	Name             string
	From, To         []k.NodeID
	Values           []float64
	Confidence, Mass float64
	Proposal, Phase  int
}
type sfTrace struct {
	Stages                     []sfStep
	Why                        string
	FinalAction, Consultations int
	Prediction                 []float64
	PredictedError, Comparison float64
}
type sfLocal struct {
	Stage, Next, Proposal, Phase, Sign int
	Weight                             float64
}

const sfForecast = 0
const sfError = 1
const sfCompare = 2
const sfPropagate = 3
const sfStay = 4
const sfStop = 5
const sfDefer = 6

func sfNativeIDs(t *testing.T, r *BrainRuntime, pop [][]k.NodeID, s longSpec) sfSpec {
	t.Helper()
	f := sfSpec{Pop: pop, Ordering: s.Q[6], Terminal: s.Stop}
	sample := s1Sample{BeforeAt: s1Base}
	for q := 0; q < 3; q++ {
		word := s1Input(q, sample, pop).Words[0]
		f.S1[q] = r.brain.DirectHandoffQuery(word)
		if len(f.S1[q]) == 0 {
			t.Fatal("authentic S1 head missing", q)
		}
	}
	f.S1Group = longUnion(f.S1[0], f.S1[1], f.S1[2])
	f.S2 = r.brain.DirectHandoffQuery(s2Input(s2Pre{At: s1Base, Forecast: make([]float64, 3)}, pop).Words[0])
	if len(f.S2) == 0 {
		t.Fatal("authentic S2 head missing")
	}
	native := r.brain.NativeControlSnapshot()
	for i, n := range []string{"propagate", "stop"} {
		if native.Config.Operations[i].Kind != n {
			t.Fatal("unexpected authentic operation", i)
		}
		f.Actions[i] = slices.Clone(native.Outputs[i])
		f.Native[i] = native.Config.Operations[i]
	}
	return f
}
func (f sfSpec) population(q int) []k.NodeID {
	switch q {
	case sfForecast:
		return f.S1Group
	case sfError:
		return f.S2
	case sfCompare:
		return f.Ordering
	case sfPropagate:
		return f.Actions[0]
	case sfStay:
		return f.Actions[1]
	case sfStop:
		return f.Terminal
	case sfDefer:
		return f.Defer
	}
	return nil
}
func (f sfSpec) identify(q []k.NodeID) int {
	for i := 0; i <= sfDefer; i++ {
		if handIDS(q, f.population(i)) {
			return i
		}
	}
	return -1
}
func sfName(i int) string {
	if i < 0 || i > 6 {
		return "unknown"
	}
	return []string{"S1", "S2", "Ordering", "propose-propagate", "propose-stop-operation", "STOP-thought", "ABSTAIN"}[i]
}
func sfSample(x sfCase, a int) s1Sample {
	return s1Sample{Before: x.State, Previous: x.Previous, Action: a, PreviousAction: x.PreviousAction, BeforeAt: s1Base}
}
func sfRead(t *testing.T, r *BrainRuntime, pop []k.NodeID, in k.CompositionInput) float64 {
	t.Helper()
	in.Words = nil
	o, e := r.brain.DirectHandoffRead(r.composition.Config, pop, in, s1Base)
	s1Check(t, e)
	if o.NResolution == nil || len(o.NResolution.Units) == 0 {
		t.Fatal("authentic numeric network could not read", pop, o.Status)
	}
	return o.NResolution.Value
}
func sfS1(t *testing.T, f sfSpec, r *BrainRuntime, x sfCase, a int) []float64 {
	p := sfSample(x, a)
	y := []float64{}
	for i := 0; i < 3; i++ {
		y = append(y, sfRead(t, r, f.S1[i], s1Input(i, p, f.Pop)))
	}
	return y
}
func sfS2(t *testing.T, f sfSpec, r *BrainRuntime, x sfCase, a int, forecast []float64) float64 {
	return sfRead(t, r, f.S2, s2Input(s2Pre{Before: x.State, Previous: x.Previous, Action: a, PreviousAction: x.PreviousAction, At: s1Base,
		Forecast: forecast, History: x.History, HistoryAction: x.HistoryAction}, f.Pop))
}
func sfCompareRead(t *testing.T, f sfSpec, r *BrainRuntime, error, tolerance float64) float64 {
	// Two observations in the historical Ordering input format. The factor is
	// a shared unit conversion, not a test of which number is larger.
	in := k.CompositionInput{Scene: s1Scene(s1Base), Sequence: [][]float64{{broadBound(8 * error), broadBound(8 * tolerance), 0, 0, 0, 0, 1}}}
	precision := .09
	in.RequiredPrecision = &precision
	return sfRead(t, r, f.Ordering, in)
}
func sfOperate(t *testing.T, obs *BrainRuntime, f sfSpec, before map[k.NodeID]float64, a int) map[k.NodeID]float64 {
	// This engine and its Brain are entirely separate from learning/decision
	// state. It produces post-operation observations, not data input to inference.
	e := act.NewEngine(obs.brain)
	c := map[k.NodeID]float64{}
	for id := range before {
		c[id] = .5
	}
	e.RestoreState(act.StateSnapshot{InternalState: before, InternalConfidence: c})
	_, err := e.ExecuteNativeOperation(f.Native[a], s1Base)
	s1Check(t, err)
	return e.CurrentState()
}
func sfAbsolute(a, b []float64) float64 {
	out := 0.
	for i, x := range a {
		out += math.Abs(x-b[i]) / 3
	}
	return out
}
func sfFactual(t *testing.T, f sfSpec, r, obs *BrainRuntime, x sfCase, a int) sfMath {
	forecast := sfS1(t, f, r, x, a)
	estimate := sfS2(t, f, r, x, a, forecast)
	evaluation := sfCompareRead(t, f, r, estimate, x.Tolerance)
	after := s1Target(sfOperate(t, obs, f, x.State, a), f.Pop)
	return sfMath{Forecast: forecast, Estimate: estimate, Comparison: evaluation, Actual: after, Error: sfAbsolute(forecast, after)}
}
func sfDraw(t *testing.T, f sfSpec, r, obs *BrainRuntime, i, regime int, rr *rand.Rand) sfCase {
	state := map[k.NodeID]float64{}
	m := .08 + .59*rr.Float64()
	for _, p := range f.Pop {
		v := .05 + .60*rr.Float64()
		if regime == 1 {
			v = .07 + .66*rr.Float64()
		}
		if regime == 2 {
			v = .7*m + .3*v
		}
		for _, id := range p {
			state[id] = v
		}
	}
	x := sfCase{ID: i, Regime: regime, Initial: i / 3 % 2, Tolerance: []float64{.011, .018, .025}[i/6%3], State: state, PreviousAction: -1, HistoryAction: -1}
	if i%2 == 1 {
		before := state
		x.Previous = s1Previous(before, f.Pop)
		x.PreviousAction = 0
		prev := sfCase{State: before, PreviousAction: -1}
		initialForecast := sfS1(t, f, r, prev, 0)
		x.State = sfOperate(t, obs, f, before, 0)
		historical := s1Target(x.State, f.Pop)
		for j, a := range historical {
			x.History = append(x.History, math.Abs(a-initialForecast[j]))
		}
		x.HistoryAction = 0
	}
	return x
}
func sfBin(x float64) int {
	if x < -.015 {
		return 0
	}
	if x > .015 {
		return 2
	}
	return 1
}
func sfPhaseData(f sfSpec, proposal, phase int) [][]k.NodeID {
	return [][]k.NodeID{f.Phase[phase], f.Actions[proposal]}
}
func sfNativeLesson(t *testing.T, f sfSpec, r *BrainRuntime, edge sfLocal, i, j int) {
	id := fmt.Sprintf("self-chain/local/%d/%d/%d/%d/%d/%d/%d", edge.Stage, edge.Next, edge.Proposal, edge.Phase, edge.Sign, i, j)
	_, e := r.LearnExperience(learning.Experience{
		NeuralSequence: [][]k.NodeID{f.Signs[edge.Sign], f.population(edge.Next)},
		NeuralContext:  [][]k.NodeID{f.population(edge.Stage)}, NeuralData: sfPhaseData(f, edge.Proposal, edge.Phase),
		Source: "S1-S2-improvement-local-observation", Modality: "numeric", ExperienceID: id, EpisodeID: id, IndependenceGroup: id,
		CausalGroup: "self-model-education", Reliability: .97, Confidence: .94, Weight: edge.Weight,
	}, s1Base)
	s1Check(t, e)
}
func sfFitLessons(t *testing.T, f sfSpec, r, obs *BrainRuntime, inspect bool) ([]sfLocal, map[string]int, float64, [2]float64) {
	rr := rand.New(rand.NewSource(91210821))
	counters := map[sfLocal]int{}
	global := 0.
	per := [2]float64{}
	for i := 0; i < 240; i++ {
		x := sfDraw(t, f, r, obs, i, i%2, rr)
		factual := [2]sfMath{sfFactual(t, f, r, obs, x, 0), sfFactual(t, f, r, obs, x, 1)}
		for a, z := range factual {
			global += z.Error / 480
			per[a] += z.Error / 240
			for p := 0; p < 2; p++ {
				avg := (z.Forecast[0] + z.Forecast[1] + z.Forecast[2]) / 3
				counters[sfLocal{sfForecast, sfError, a, p, sfBin(avg), .94}]++
				counters[sfLocal{sfError, sfCompare, a, p, sfBin(z.Estimate), .94}]++
				code := sfBin(z.Comparison)
				// Semantic ordering readout: the lower measured estimated risk can end
				// the current thought. A high-risk branch gets actual utility feedback
				// on the possible revision; unresolved cases defer rather than act.
				if code == 0 {
					counters[sfLocal{sfCompare, sfStop, a, p, code, .94}]++
				}
				if code == 1 || code == 2 && p == 1 {
					counters[sfLocal{sfCompare, sfDefer, a, p, code, .94}]++
				}
				if code == 2 && p == 0 {
					next := sfDefer
					if inspect || factual[1-a].Error < z.Error && factual[1-a].Error <= x.Tolerance {
						next = sfPropagate + (1 - a)
					}
					counters[sfLocal{sfCompare, next, a, p, code, .94}]++
				}
			}
			counters[sfLocal{sfPropagate + a, sfForecast, a, 1, 1, .94}]++
		}
	}
	edges := []sfLocal{}
	counts := map[string]int{}
	for edge, c := range counters {
		edges = append(edges, edge)
		counts[fmt.Sprintf("%s>%s/action=%d/phase=%d/bin=%d", sfName(edge.Stage), sfName(edge.Next), edge.Proposal, edge.Phase, edge.Sign)] = c
	}
	sort.Slice(edges, func(i, j int) bool {
		a, b := edges[i], edges[j]
		v := [5]int{a.Stage, a.Proposal, a.Phase, a.Sign, a.Next}
		w := [5]int{b.Stage, b.Proposal, b.Phase, b.Sign, b.Next}
		for k := range v {
			if v[k] != w[k] {
				return v[k] < w[k]
			}
		}
		return false
	})
	// Use repeated observed examples, capped per local outcome/context. No
	// finished chain, held-out episode, or future answer is taught.
	exp := []sfLocal{}
	for pass := 0; pass < 12; pass++ {
		for _, edge := range edges {
			if pass < counters[edge] {
				exp = append(exp, edge)
			}
		}
	}
	return exp, counts, global, per
}
func sfRun(t *testing.T, f sfSpec, r *BrainRuntime, x sfCase, mode string, constant float64) sfTrace {
	t.Helper()
	active := f.S1Group
	action, phase := x.Initial, 0
	state := sfTrace{Why: "safety-bound", FinalAction: -1}
	forecast := []float64{}
	hasRisk := false
	risk := 0.
	for j := 0; j < 13; j++ {
		now := f.identify(active)
		if now == sfStop {
			state.Why = "learned-STOP"
			state.FinalAction = action
			state.Prediction = forecast
			state.PredictedError = risk
			return state
		}
		if now == sfDefer {
			state.Why = "learned-ABSTAIN"
			return state
		}
		var v []float64
		signal := 0.
		switch now {
		case sfForecast:
			forecast = sfS1(t, f, r, x, action)
			v = forecast
			signal = (v[0] + v[1] + v[2]) / 3
			hasRisk = false
			state.Consultations++
		case sfError:
			if len(forecast) != 3 {
				state.Why = "missing-S1-output"
				return state
			}
			risk = sfS2(t, f, r, x, action, forecast)
			if mode == "mask-error" {
				risk = constant
			}
			if mode == "no-S1-payload" {
				risk = sfS2(t, f, r, x, action, []float64{0, 0, 0})
			}
			v = []float64{risk}
			signal = risk
			hasRisk = true
		case sfCompare:
			if !hasRisk {
				state.Why = "missing-S2-output"
				return state
			}
			score := sfCompareRead(t, f, r, risk, x.Tolerance)
			if mode == "mask-ordering" {
				score = 0
			}
			state.Comparison = score
			v = []float64{score}
			signal = score
		case sfPropagate, sfStay:
			action = now - sfPropagate
			phase = 1
			forecast = nil
			hasRisk = false
		default:
			state.Why = "unknown-activation"
			return state
		}
		cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{f.Signs[sfBin(signal)]}, Context: [][]k.NodeID{active}, Data: sfPhaseData(f, action, phase)}
		p := r.activation.PreviewLearnedPopulation(cue, s1Base)
		state.Stages = append(state.Stages, sfStep{sfName(now), active, p.NodeIDs, v, p.Confidence, p.EvidenceMass, action, phase})
		if p.Confidence <= ContinuationConfidenceGate || len(p.NodeIDs) == 0 {
			state.Why = "no-supported-continuation"
			return state
		}
		active = p.NodeIDs
	}
	return state
}
func sfRemove(r *BrainRuntime, f sfSpec, from int) int {
	n := 0
	for _, p := range r.brain.Patterns.All() {
		a := p.Observation
		if a == nil || len(a.Data) != 2 || len(a.Context) != 1 || !handIDS(a.Context[0], f.population(from)) {
			continue
		}
		if len(a.Stimulus) < 2 {
			continue
		}
		code := false
		for _, x := range f.Signs {
			code = code || handIDS(a.Stimulus[0], x)
		}
		if !code {
			continue
		}
		p.Weight = 0
		p.Confidence = 0
		p.Frequency = 0
		p.Evidence = nil
		n++
	}
	return n
}

func TestHorizonNativeSelfModelChain(t *testing.T) {
	s := longSetup(t)
	root := os.Getenv("HORIZON_SELF_ROOT")
	if root == "" {
		t.Skip("explicit output required")
	}
	src := os.Getenv("HORIZON_SELF_PARENT")
	wal := os.Getenv("HORIZON_SELF_WAL")
	pth := func(x string) string { return filepath.Join(root, "out", x) }
	old, observer := l1Load(t, src), l1Load(t, src)
	if old.LastSequence() != 81643 {
		t.Fatal("unexpected integrated research parent", old.LastSequence())
	}
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	f := sfNativeIDs(t, old, pop, s)
	before := continuationBytes(t, old)
	l1CurrCopy(t, wal, pth("fixture.wal"))
	writable, fh := s1Open(t, src, pth("fixture.wal"))
	ports := [][]k.NodeID{}
	for i := 0; i < 8; i++ {
		x := make([]float64, 67)
		x[59+i] = 1
		q, e := writable.GroundVectorAt(k.NewNeuralVector(x), s1Base)
		s1Check(t, e)
		ports = append(ports, q.Population)
	}
	copy(f.Signs[:], ports[:3])
	copy(f.Phase[:], ports[3:5])
	f.Defer = ports[5]
	originalActionPorts := f.Actions
	// Physical action outputs are owned by the pre-existing control policy.
	// Proposal address codes are separate; neither supervision nor inference
	// writes or queries the policy neurons through this teaching interface.
	copy(f.Actions[:], ports[6:8])
	fixtureCP := pth("fixture.json")
	s1Check(t, writable.Checkpoint(fixtureCP))
	s1Check(t, fh.Close())
	inspect := os.Getenv("HORIZON_SELF_INSPECT") == "1"
	fit, local, mean, per := sfFitLessons(t, f, old, observer, inspect)
	s1Write(t, pth("training-receipts.json"), map[string]any{"training_episodes": 240, "inspection_only_before_acceptance": inspect, "local_examples": local, "committed_relations": len(fit), "constant": mean, "per_operation_constant": per, "historical_S1_ports": f.S1, "historical_S2_port": f.S2, "original_operation_ports": originalActionPorts, "proposal_port_bindings": f.Actions})
	t.Log("local lessons", len(fit), "comparison means", mean, per)
	ww := pth("educated.wal")
	l1CurrCopy(t, pth("fixture.wal"), ww)
	learner, lh := s1Open(t, fixtureCP, ww)
	for i, z := range fit {
		sfNativeLesson(t, f, learner, z, i, 0)
	}
	finalCP := pth("educated.json")
	s1Check(t, learner.Checkpoint(finalCP))
	s1Check(t, lh.Close())
	r := l1Load(t, finalCP)
	snap := continuationBytes(t, r)
	ssize, e := os.Stat(ww)
	s1Check(t, e)
	if !bytes.Equal(snap, continuationBytes(t, executionRecoveryReplay(t, fixtureCP, ww, ssize.Size()))) {
		t.Fatal("educated chain replay mismatch")
	}
	ablated := l1Load(t, finalCP)
	s2N := sfRemove(ablated, f, sfError)
	if s2N == 0 {
		t.Fatal("missing causal S2 controls")
	}
	others := l1Load(t, finalCP)
	considerN := sfRemove(others, f, sfCompare)
	t.Log("protected model after lessons", r.LastSequence(), "cut S2", s2N, "cut compare", considerN)
	rr := rand.New(rand.NewSource(1207733859))
	held := []map[string]any{}
	// Truth is calculated into a different observer after all decisions are
	// saved for the episode. No current true error enters an inference request.
	for i := 0; i < 384; i++ {
		x := sfDraw(t, f, old, observer, i, i%3, rr)
		result := map[string]sfTrace{}
		for _, arm := range []struct {
			Name string
			R    *BrainRuntime
			Mode string
		}{{"trained", r, ""}, {"no-routes", old, ""}, {"mask-S2-to-ordering", ablated, ""}, {"mask-alternative-relation", others, ""}, {"fixed-error", r, "mask-error"}, {"no-S1-payload", r, "no-S1-payload"}, {"mask-ordering", r, "mask-ordering"}} {
			result[arm.Name] = sfRun(t, f, arm.R, x, arm.Mode, mean)
		}
		factual := [2]sfMath{sfFactual(t, f, old, observer, x, 0), sfFactual(t, f, old, observer, x, 1)}
		held = append(held, map[string]any{"case": i, "regime": x.Regime, "initial": x.Initial, "tolerance": x.Tolerance, "previous-action": x.PreviousAction, "pre": x, "outcome": factual, "arms": result})
	}
	s1Write(t, pth("heldout.json"), held)
	if !bytes.Equal(before, continuationBytes(t, old)) || !bytes.Equal(snap, continuationBytes(t, r)) {
		t.Fatal("exam modified canonical source/candidate")
	}
	legacy := longRetention(t, s, r, "S1-S2-self-chain")
	legacy["source"] = old.LastSequence()
	legacy["education_candidate"] = r.LastSequence()
	legacy["cut_S2"] = s2N
	legacy["cut_compare"] = considerN
	legacy["per-operation-mean"] = per
	legacy["fit-mean"] = mean
	s1Write(t, pth("verified.json"), legacy)
}

// Smoke audit of the historical networks before modifying any education.
func TestHorizonNativeSelfModelSmoke(t *testing.T) {
	s := longSetup(t)
	src := os.Getenv("HORIZON_SELF_PARENT")
	r, o := l1Load(t, src), l1Load(t, src)
	pop := s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1"))
	f := sfNativeIDs(t, r, pop, s)
	rr := rand.New(rand.NewSource(773893))
	for i := 0; i < 9; i++ {
		x := sfDraw(t, f, r, o, i, i%3, rr)
		a, b := sfFactual(t, f, r, o, x, 0), sfFactual(t, f, r, o, x, 1)
		e, _ := json.Marshal(map[string]any{"t": x.Tolerance, "P": a, "S": b})
		t.Log(string(e))
	}
	t.Log("authentic S1/S2/operation coordinates", f.S1, f.S2, f.Actions)
}

func TestHorizonSelfModelPreservesIntegratedParent(t *testing.T) {
	s := longSetup(t)
	src := os.Getenv("HORIZON_SELF_PARENT")
	root := os.Getenv("HORIZON_SELF_ROOT")
	if root == "" || src == "" {
		t.Skip("explicit sources required")
	}
	peer := l1Load(t, filepath.Join(root, "out", "educated.json"))
	before := l1Load(t, src)
	verifyFile := filepath.Join(filepath.Dir(src), "integrated-verified.json")
	var config struct {
		Goals [2][]k.NodeID `json:"goal_ports"`
		Ports [3][]k.NodeID `json:"private_sign_ports"`
	}
	b, e := os.ReadFile(verifyFile)
	s1Check(t, e)
	s1Check(t, json.Unmarshal(b, &config))
	var rows []struct {
		Input handFrame
		Goal  int
		Arms  map[string]integratedResult
	}
	b, e = os.ReadFile(filepath.Join(filepath.Dir(src), "integrated-trials.json"))
	s1Check(t, e)
	s1Check(t, json.Unmarshal(b, &rows))
	if len(rows) != 432 {
		t.Fatal("missing original integrated archive")
	}
	zeros := longZeroMask(t, s, before)
	exactSource, exactCandidate, sourceCandidate := 0, 0, 0
	for _, row := range rows {
		opts := integratedOptions{Goal: config.Goals[row.Goal], Drop: -1, Cap: 14, Zeros: zeros, PrivateSigns: config.Ports}
		original := integratedRun(t, s, before, s.Q[4], row.Input, opts)
		result := integratedRun(t, s, peer, s.Q[4], row.Input, opts)
		a, e := json.Marshal(original)
		s1Check(t, e)
		v, e := json.Marshal(result)
		s1Check(t, e)
		archive, e := json.Marshal(row.Arms["trained"])
		s1Check(t, e)
		if bytes.Equal(a, archive) {
			exactSource++
		}
		if bytes.Equal(v, archive) {
			exactCandidate++
		}
		if bytes.Equal(a, v) {
			sourceCandidate++
		}
	}
	value := map[string]any{"n": len(rows), "parent_vs_archive": exactSource, "candidate_vs_archive": exactCandidate, "identify_candidate_with_parent": sourceCandidate}
	s1Write(t, filepath.Join(root, "out", "integrated-parent-retention.json"), value)
	t.Log(value)
}

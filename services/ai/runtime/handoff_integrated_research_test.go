//go:build horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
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

type integratedStage struct {
	longStage
	Predecessor  []k.NodeID
	EvidenceMass float64
	CueScope     string
}
type integratedResult struct {
	Stages []integratedStage
	Why    string
	Last   float64
	Reads  int
}
type integratedOptions struct {
	Goal  []k.NodeID
	Drop  int
	Cap   int
	Zeros map[string][][]bool

	PrivateSigns [3][]k.NodeID
}

// The runner only executes populations that the current forecast emitted.
// It contains no references to an expected reader, route, branch or goal value.
func integratedRun(t *testing.T, s longSpec, r *BrainRuntime, seed []k.NodeID, x handFrame, o integratedOptions) integratedResult {
	out := integratedResult{Why: "safety-cap"}
	current := slices.Clone(seed)
	prior := []k.NodeID{}
	for i := 0; i < o.Cap; i++ {
		if handIDS(current, s.Stop) {
			out.Why = "learned-stop"
			return out
		}
		groups := r.brain.HandoffGroupFromForecast(current)
		if len(groups) == 0 {
			out.Why = "non-numeric-forecast"
			return out
		}
		actual := groups
		if o.Drop >= 0 && len(groups) > 1 {
			actual = [][]k.NodeID{}
			for j, g := range groups {
				if j != o.Drop {
					actual = append(actual, g)
				}
			}
		}
		stage := integratedStage{longStage: longStage{Readers: groups, Actual: actual}, Predecessor: slices.Clone(prior)}
		for _, q := range actual {
			outv, known := longMeasured(t, s, r, q, x, o.Zeros)
			if !known {
				out.Why = "missing-numeric-readout"
				return out
			}
			stage.Values = append(stage.Values, outv.NResolution.Value)
			stage.Payload += outv.NResolution.Value / float64(len(actual))
			out.Reads++
		}
		cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{s.P[handBin(stage.Payload)]}}
		active := longUnion(actual...)
		if len(prior) > 0 {
			cue.Context = append(cue.Context, prior)
		}
		cue.Context = append(cue.Context, active)
		if len(o.Goal) > 0 {
			cue.Data = [][]k.NodeID{o.Goal}
		}
		bin := handBin(stage.Payload)
		var a *k.PredictionAssessment
		stage.CueScope = "prior"
		if len(o.Goal) > 0 && len(o.PrivateSigns[bin]) > 0 {
			private := cue.Clone()
			private.Stimulus = [][]k.NodeID{o.PrivateSigns[bin]}
			projected := r.activation.PreviewLearnedPopulation(private, s1Base)
			// An ambiguous educated continuation is not permission to fall back.
			// Use the proven cue only when this contextual namespace has no support.
			if projected.EvidenceMass > 0 {
				a = projected
				stage.CueScope = "goal-scope"
			}
		}
		if a == nil {
			a = r.activation.PreviewLearnedPopulation(cue, s1Base)
		}
		stage.Forecast = a.NodeIDs
		stage.Confidence = a.Confidence
		stage.ContextSupport = a.ContextSupport
		stage.EvidenceMass = a.EvidenceMass
		out.Stages = append(out.Stages, stage)
		out.Last = stage.Payload
		if len(a.NodeIDs) == 0 || a.Confidence <= ContinuationConfidenceGate {
			out.Why = "no-supported-continuation"
			return out
		}
		prior = active
		current = a.NodeIDs
		x[0] = stage.Payload
		if handIDS(current, s.Stop) {
			out.Why = "learned-stop"
			return out
		}
	}
	return out
}

func integratedObserve(t *testing.T, s longSpec, r *BrainRuntime, prev, now, next, goal []k.NodeID, sign int, weight float64, id, group string) {
	t.Helper()
	contexts := [][]k.NodeID{prev, now}
	_, e := r.LearnExperience(learning.Experience{
		NeuralSequence: [][]k.NodeID{s.P[sign], next}, NeuralContext: contexts, NeuralData: [][]k.NodeID{goal},
		Weight: weight, Confidence: .94, Source: "integrated-local-observed-numeric-experience", Modality: "numerical",
		ExperienceID: id, EpisodeID: id, IndependenceGroup: id, CausalGroup: group, Reliability: .97,
	}, s1Base)
	s1Check(t, e)
}

func integratedTrain(t *testing.T, s longSpec, r *BrainRuntime, goals [2][]k.NodeID, zeros map[string][][]bool, equal bool) map[string]any {
	t.Helper()
	predecessor := longUnion(s.Q[3], s.Q[5])
	rr := rand.New(rand.NewSource(276790233))
	log := []map[string]any{}
	for g, goal := range goals {
		for i := 0; i < 14; i++ {
			for _, sign := range []int{0, 2} {
				var x handFrame
				source := 0.
				found := false
				for attempt := 0; attempt < 256; attempt++ {
					x = handDraw(rr, i%2 == 1)
					a, ok := longMeasured(t, s, r, s.Q[6], x, zeros)
					if ok && handBin(a.NResolution.Value) == sign {
						source = a.NResolution.Value
						found = true
						break
					}
				}
				if !found {
					t.Fatal("failed to obtain observed ordering sample")
				}
				x[0] = source
				measuredGoal := longTruth(3, x)
				if g == 1 {
					measuredGoal = longTruth(7, x)
				}
				for _, j := range []int{3, 7} {
					dst, ok := longMeasured(t, s, r, s.Q[j], x, zeros)
					if !ok {
						t.Fatal("old action calibration unavailable", j)
					}
					loss := math.Abs(dst.NResolution.Value - measuredGoal)
					weight := .05 + .90*math.Max(0, 1-loss/.14)
					if equal {
						weight = .50
					}
					id := fmt.Sprintf("integrated-benefit/%d/%d/%d/%d", g, i, sign, j)
					integratedObserve(t, s, r, predecessor, s.Q[6], s.Q[j], goal, sign, weight, id, "measured-benefit")
					log = append(log, map[string]any{"goal": g, "observed_sign": sign, "experienced_after": j, "measured_error": loss, "weight": weight})
				}
			}
		}
	}
	// Isolated local continuations; no complete program, fork or multistep
	// outcome is supplied as an experience.
	type link struct{ prev, now, next, sign int }
	sub := []link{}
	for _, sign := range []int{0, 2} {
		sub = append(sub, link{6, 7, 3, sign})
		sub = append(sub, link{6, 3, 3, sign}, link{7, 3, 3, sign}, link{3, 3, 3, sign})
	}
	sub = append(sub, link{3, 3, 8, 1}, link{7, 3, 8, 1}, link{6, 3, 8, 1})
	count := 0
	for g, goal := range goals {
		for j, link := range sub {
			// Ground the observed sign in the same old numeric reader on
			// independent local samples, not in an invented activation vector.
			for i := 0; i < 10; i++ {
				x := handDraw(rr, i%2 == 0 && link.sign != 1)
				seen := false
				for a := 0; a < 192; a++ {
					p, ok := longMeasured(t, s, r, s.Q[link.now], x, zeros)
					if ok && handBin(p.NResolution.Value) == link.sign {
						seen = true
						break
					}
					x = handDraw(rr, i%2 == 0 && link.sign != 1)
				}
				if !seen {
					t.Fatal("local continuation state not observed", g, j, link)
				}
				dest := s.Stop
				if link.next != 8 {
					dest = s.Q[link.next]
				}
				id := fmt.Sprintf("integrated-local/%d/%d/%d", g, j, i)
				integratedObserve(t, s, r, s.Q[link.prev], s.Q[link.now], dest, goal, link.sign, .94, id, "local-after-benefit")
				count++
			}
		}
	}
	return map[string]any{"observed-benefits": log, "benefit-events": len(log), "continuation-events": count}
}

func integratedOracle(x handFrame, goal int) ([][]int, float64, float64) {
	path := [][]int{{4}, {3, 5}, {6}}
	x[0] = longTruth(4, x)
	x[0] = (longTruth(3, x) + longTruth(5, x)) / 2
	x[0] = longTruth(6, x)
	chosen := 3
	if goal == 1 {
		chosen = 7
	}
	path = append(path, []int{chosen})
	x[0] = longTruth(chosen, x)
	utility := x[0]
	for handBin(x[0]) != 1 && len(path) < 16 {
		path = append(path, []int{3})
		x[0] = longTruth(3, x)
	}
	return path, utility, x[0]
}
func integratedMask(r *BrainRuntime, remove func(*k.PatternSynapse) bool) int {
	n := 0
	for _, p := range r.brain.Patterns.All() {
		if p.Observation == nil || len(p.Observation.Stimulus) < 2 || !remove(p) {
			continue
		}
		p.Confidence = 0
		p.Weight = 0
		p.Frequency = 0
		p.Evidence = nil
		n++
	}
	return n
}
func TestHorizonIntegratedWithoutMenu(t *testing.T) {
	s := longSetup(t)
	root := os.Getenv("HORIZON_COMBO_ROOT")
	if root == "" {
		t.Skip("explicit output required")
	}
	out := func(x string) string { return filepath.Join(root, "out", x) }
	parentCP, parentW := filepath.Join(s.Root, "out", "fork", "candidate.json"), filepath.Join(s.Root, "out", "fork", "working.wal")
	src := l1Load(t, parentCP)
	if src.LastSequence() != 81306 {
		t.Fatal("protected fork parent unavailable or wrong", src.LastSequence())
	}
	srcSnap := continuationBytes(t, src)
	// Verify then preserve the old fork. This does not combine journals from
	// competing branches; the new receipts are on this one parent only.
	st, e := os.Stat(parentW)
	s1Check(t, e)
	if !bytes.Equal(srcSnap, continuationBytes(t, executionRecoveryReplay(t, s.Fixture, parentW, st.Size()))) {
		t.Fatal("source fork replay mismatch")
	}
	l1CurrCopy(t, parentW, out("fixture.wal"))
	w, h := s1Open(t, parentCP, out("fixture.wal"))
	goals := [2][]k.NodeID{}
	for i := range goals {
		x := make([]float64, 53)
		x[51+i] = 1
		p, e := w.GroundVectorAt(k.NewNeuralVector(x), s1Base)
		s1Check(t, e)
		goals[i] = p.Population
	}
	var privateSigns [3][]k.NodeID
	if os.Getenv("HORIZON_COMBO_ISOLATED") == "1" {
		legacy := longUnion(s.P[0], s.P[1], s.P[2])
		for j := range privateSigns {
			x := make([]float64, 57)
			x[54+j] = 1
			p, e := w.GroundVectorAt(k.NewNeuralVector(x), s1Base)
			s1Check(t, e)
			for _, id := range p.Population {
				if slices.Contains(legacy, id) {
					t.Fatal("scope collided with protected output code")
				}
			}
			privateSigns[j] = p.Population
		}
	}
	if handIDS(goals[0], goals[1]) {
		t.Fatal("distinct physical context code collapsed")
	}
	s1Check(t, w.Checkpoint(out("fixture.json")))
	s1Check(t, h.Close())
	zeros := longZeroMask(t, s, src)
	if !zeros[handKey(s.Q[7])][0][1] {
		t.Fatal("known calibrated sensor contract changed")
	}
	byName := map[string]*BrainRuntime{}
	for _, branch := range []string{"benefit", "equal"} {
		wal := out(branch + ".wal")
		l1CurrCopy(t, out("fixture.wal"), wal)
		wr, h := s1Open(t, out("fixture.json"), wal)
		school := s
		if len(privateSigns[0]) > 0 {
			school.P = privateSigns
		}
		receipt := integratedTrain(t, school, wr, goals, zeros, branch == "equal")
		dest := out(branch + ".json")
		s1Check(t, wr.Checkpoint(dest))
		s1Check(t, h.Close())
		trained := l1Load(t, dest)
		m, e := os.Stat(wal)
		s1Check(t, e)
		if !bytes.Equal(continuationBytes(t, trained), continuationBytes(t, executionRecoveryReplay(t, out("fixture.json"), wal, m.Size()))) {
			t.Fatal("learned integrated replay mismatch", branch)
		}
		byName[branch] = trained
		s1Write(t, out(branch+"-receipts.json"), receipt)
		t.Log("learned integrated context", branch, trained.LastSequence())
	}
	trained := byName["benefit"]
	trainedSnap := continuationBytes(t, trained)
	joinOff := l1Load(t, out("benefit.json"))
	stopOff := l1Load(t, out("benefit.json"))
	loopOff := l1Load(t, out("benefit.json"))
	jN := integratedMask(joinOff, func(p *k.PatternSynapse) bool {
		a := p.Observation
		return len(a.Context) == 1 && handIDS(a.Context[0], longUnion(s.Q[3], s.Q[5])) && handIDS(a.Stimulus[len(a.Stimulus)-1], s.Q[6])
	})
	sN := integratedMask(stopOff, func(p *k.PatternSynapse) bool {
		a := p.Observation
		return len(a.Data) > 0 && handIDS(a.Stimulus[len(a.Stimulus)-1], s.Stop)
	})
	lN := integratedMask(loopOff, func(p *k.PatternSynapse) bool {
		a := p.Observation
		return len(a.Data) > 0 && len(a.Context) == 2 && handIDS(a.Context[1], s.Q[3]) && handIDS(a.Stimulus[len(a.Stimulus)-1], s.Q[3])
	})
	if jN*sN*lN == 0 {
		t.Fatal("targeted ablation did not address its intended links")
	}
	held := []map[string]any{}
	rr := rand.New(rand.NewSource(823909853))
	for i := 0; i < 216; i++ {
		regime := i % 3
		x := handDraw(rr, regime == 1)
		if regime == 2 {
			x[2] = .63*x[0] + .2*x[2]
			x[3] = .51*x[2] + .22*x[3]
		}
		for g, goal := range goals {
			expected, statedVal, endVal := integratedOracle(x, g)
			exams := map[string]integratedResult{}
			for _, v := range []struct {
				tag  string
				r    *BrainRuntime
				goal []k.NodeID
				drop int
			}{
				{"trained", trained, goal, -1}, {"source-fork", src, goal, -1}, {"equal", byName["equal"], goal, -1},
				{"drop-left", trained, goal, 0}, {"drop-right", trained, goal, 1},
				{"join-ablated", joinOff, goal, -1}, {"stop-ablated", stopOff, goal, -1}, {"loop-ablated", loopOff, goal, -1},
				{"goal-masked", trained, nil, -1},
			} {
				mask := zeros
				if len(v.goal) == 0 {
					mask = nil
				}
				exams[v.tag] = integratedRun(t, s, v.r, s.Q[4], x, integratedOptions{Goal: v.goal, Drop: v.drop, Cap: 14, Zeros: mask, PrivateSigns: privateSigns})
			}
			held = append(held, map[string]any{"case": i, "goal": g, "regime": regime, "input": x, "oracle_path": expected, "oracle_benefit_output": statedVal, "oracle_last": endVal, "arms": exams})
		}
	}
	s1Write(t, out("integrated-trials.json"), held)
	// Long-run retention is performed by the unchanged previous entry point.
	var old []struct {
		Input   handFrame
		Trained longResult
	}
	f, e := os.ReadFile(filepath.Join(s.Root, "out", "fork", "cases.json"))
	s1Check(t, e)
	s1Check(t, json.Unmarshal(f, &old))
	pass := 0
	for _, v := range old {
		a := longRun(t, s, trained, s.Q[4], v.Input, longOpts{Drop: -1, Limit: 8})
		y, e := json.Marshal(a)
		s1Check(t, e)
		z, e := json.Marshal(v.Trained)
		s1Check(t, e)
		if bytes.Equal(y, z) {
			pass++
		}
	}
	if !bytes.Equal(srcSnap, continuationBytes(t, src)) || !bytes.Equal(trainedSnap, continuationBytes(t, trained)) {
		t.Fatal("audit changed source or integrated model")
	}
	verify := longRetention(t, s, trained, "integrated")
	verify["protected_fork_source"] = src.LastSequence()
	verify["protected_fork_cases"] = len(old)
	verify["protected_fork_cases_identical"] = pass
	verify["goal_ports"] = goals
	verify["private_sign_ports"] = privateSigns
	verify["ablation_counts"] = map[string]int{"join": jN, "loop": lN, "stop": sN}
	verify["candidate"] = trained.LastSequence()
	verify["equal_feedback_candidate"] = byName["equal"].LastSequence()
	s1Write(t, out("integrated-verified.json"), verify)
}

// Local smoke samples deliberately different from the reserved held-out generator.
func TestHorizonIntegratedSmoke(t *testing.T) {
	s := longSetup(t)
	root := os.Getenv("HORIZON_COMBO_ROOT")
	if root == "" {
		t.Skip("explicit local output required")
	}
	r := l1Load(t, filepath.Join(root, "out", "benefit.json"))
	zeros := longZeroMask(t, s, r)
	goals := [2][]k.NodeID{longGroundLookup(t, r, 51), longGroundLookup(t, r, 52)}
	for i, x := range []handFrame{{.22, -.45, .18, -.31}, {-.69, .21, .53, -.2}, {-.40, -.51, -.20, .82}} {
		for g, q := range goals {
			case1 := integratedRun(t, s, r, s.Q[4], x, integratedOptions{Goal: q, Drop: -1, Cap: 14, Zeros: zeros})
			expect, v, _ := integratedOracle(x, g)
			elements := []string{}
			for _, stage := range case1.Stages {
				elements = append(elements, fmt.Sprintf("%v:%.4f[%.3f]", stage.Actual, stage.Payload, stage.Confidence))
			}
			t.Log(i, g, case1.Why, fmt.Sprint(expect), v, elements)
		}
	}
}

func TestHorizonIntegratedBackwardDetail(t *testing.T) {
	s := longSetup(t)
	root := os.Getenv("HORIZON_COMBO_ROOT")
	if root == "" {
		t.Skip("explicit output required")
	}
	old := l1Load(t, filepath.Join(s.Root, "out", "fork", "candidate.json"))
	r := l1Load(t, filepath.Join(root, "out", "benefit.json"))
	var rows []struct {
		Input   handFrame
		Trained longResult
	}
	b, e := os.ReadFile(filepath.Join(s.Root, "out", "fork", "cases.json"))
	s1Check(t, e)
	s1Check(t, json.Unmarshal(b, &rows))
	sourceExact, trainedExact, behavior, scores := 0, 0, 0, 0
	maxDelta := 0.
	for _, row := range rows {
		a := longRun(t, s, old, s.Q[4], row.Input, longOpts{Drop: -1, Limit: 8})
		z := longRun(t, s, r, s.Q[4], row.Input, longOpts{Drop: -1, Limit: 8})
		same := func(x, y longResult) bool {
			j, e := json.Marshal(x)
			s1Check(t, e)
			k, e := json.Marshal(y)
			s1Check(t, e)
			return bytes.Equal(j, k)
		}
		if same(a, row.Trained) {
			sourceExact++
		}
		if same(z, row.Trained) {
			trainedExact++
		}
		core := func(x longResult) longResult {
			for j := range x.Steps {
				x.Steps[j].Confidence = 0
				x.Steps[j].ContextSupport = 0
			}
			return x
		}
		if len(a.Steps) == len(z.Steps) {
			changed := false
			for n, p := range a.Steps {
				delta := math.Abs(p.Confidence - z.Steps[n].Confidence)
				if delta > 0 {
					changed = true
				}
				maxDelta = math.Max(maxDelta, delta)
			}
			if changed {
				scores++
			}
		}
		if same(core(a), core(z)) {
			behavior++
		}
	}
	report := map[string]any{"source_archived_exact": sourceExact, "trained_archived_exact": trainedExact, "behavior_identical_ignoring_confidence": behavior, "confidence_changed_cases": scores, "max_confidence_drift": maxDelta, "n": len(rows)}
	s1Write(t, filepath.Join(root, "out", "backward-detail.json"), report)
	t.Log(report)
}

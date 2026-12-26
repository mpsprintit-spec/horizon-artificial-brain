//go:build horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

const thoughtCost = .045

type thoughtCase struct {
	Initial                   propCase
	Condition                 int
	ObservedFirst, MeterTruth float64
	World                     string
}
type thoughtEpisode struct {
	Fixture                                   thoughtCase
	Arm, End                                  string
	History                                   [][]k.NodeID
	Values, Confidences                       []float64
	FirstUtility, FinalUtility, OracleUtility float64
	AdditionalReads, Previews                 int
	Trace                                     []any
}
type thoughtEnv struct {
	base *BrainRuntime
	s    longSpec
	pop  [][]k.NodeID
	z    map[string][][]bool
}

func thoughtSetup(t *testing.T) thoughtEnv {
	s := longSetup(t)
	_, _ = prepRetina(t, 1, 128)
	r := l1Load(t, filepath.Join(os.Getenv("PROP_OUT"), "benefit-candidate.json"))
	return thoughtEnv{r, s, s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1")), longZeroMask(t, s, l1Load(t, s.CP))}
}
func thoughtReader(t *testing.T, e thoughtEnv, r *BrainRuntime, q []k.NodeID, x handFrame) float64 {
	return propReader(t, e.s, r, q, x, e.z).Value
}
func thoughtU(x, target float64, extras int) float64 {
	return 1 - math.Min(1, math.Abs(x-target)/.75) - float64(extras)*thoughtCost
}
func thoughtID(condition int) int { return []int{0, 1, 2, 6, 7, 8}[condition] }

func thoughtSample(t *testing.T, e thoughtEnv, rng *rand.Rand, i, bin, env int, world string) thoughtCase {
	for attempt := 0; attempt < 120; attempt++ {
		c := propRouteSample(t, e.s, e.base, e.z, rng, env, bin, world)
		first := c.Signal
		// Independent virtual meter laws; actual readout is never given before
		// operations. The case sensor identifies observed apparatus state, not
		// the answer, the reader name or a correct action.
		var target float64
		switch i {
		case 0:
			target = c.Target + .022*c.X[1] // extra measured quantity
		case 1:
			target = c.Target - .025*c.X[2] // causes correction of biased first estimate
		case 2:
			target = c.Target + .016*(c.X[1]-c.X[3]) // needs an old reader on prior numeric register
		case 3:
			target = .5*(first+c.Target) + math.Copysign(.5*thoughtCost*.75, c.Target-first) // equal short/long utility
		case 4:
			target = first + .025*c.X[2] // misleading extension; unneeded changes
		case 5:
			target = first + .084*math.Copysign(1, c.Target-first) // first value sufficiently informative
		}
		s := thoughtCase{c, i, first, target, world}
		// Classify diversity using only the twin-world observations in dataset
		// preparation. Filtering never computes or supplies an action in the test.
		u := thoughtU(first, target, 0)
		a := thoughtU(thoughtReader(t, e, e.base, e.s.Q[1], c.X), target, 1)
		b := thoughtU(thoughtReader(t, e, e.base, e.s.Q[2], c.X), target, 1)
		d := math.Max(a, b) - u
		if (i <= 2 && d > .09) || (i == 3 && math.Abs(d) < .045) || (i >= 4 && d < -.035) {
			return s
		}
	}
	t.Fatal("fixture did not realize the requested utility regime", i, bin, env, world)
	return thoughtCase{}
}
func thoughtTrace(e thoughtEnv, c thoughtCase, pre []k.NodeID, value float64, noContext bool) *k.ObservationTrace {
	out := &k.ObservationTrace{Stimulus: [][]k.NodeID{e.s.P[handBin(value)]}, Context: [][]k.NodeID{pre}}
	if !noContext {
		out.Data = [][]k.NodeID{e.pop[thoughtID(c.Condition)], e.pop[3+c.Initial.Env]}
	}
	return out
}
func thoughtLearn(t *testing.T, e thoughtEnv, r *BrainRuntime, c thoughtCase, trace *k.ObservationTrace, picked []k.NodeID, util float64, id string, arm string) {
	t.Helper()
	weight := .08 + .86*math.Max(0, math.Min(1, util))
	if arm == "equal" {
		weight = .51
	}
	// This contrast is scalar observed utility including cost, not a target
	// population chosen by the teacher. Non-beneficial paths are also recorded.
	if arm == "contrast" {
		weight = .03 + .93*math.Exp(-math.Pow((.99-util)/.19, 2.))
	}
	_, err := r.LearnExperience(learning.Experience{NeuralSequence: append(k.ClonePopulationFrames(trace.Stimulus), picked), NeuralContext: trace.Context, NeuralData: trace.Data, Weight: weight,
		Confidence: .93, Reliability: .98, Source: "observed-step-consequence-meter", Modality: "physical", ExperienceID: id, EpisodeID: id, IndependenceGroup: id, CausalGroup: "measured-continue-or-stop"}, propTime(r))
	s1Check(t, err)
}
func thoughtTrain(t *testing.T, e thoughtEnv, r *BrainRuntime, cases []thoughtCase, arm string) {
	t.Helper()
	// Physical interventions for experience collection only. Both old readers
	// and STOP receive equal exposure. Evaluation has no route/menu.
	alternatives := [][]k.NodeID{e.s.Stop, e.s.Q[1], e.s.Q[2]}
	for i, c := range cases {
		x := c.Initial.X
		seed := thoughtTrace(e, c, e.s.Q[6], c.ObservedFirst, false)
		for j := range alternatives {
			a := (i + j) % len(alternatives)
			pick := alternatives[a]
			value := c.ObservedFirst
			cost := 0
			if a != 0 {
				value = thoughtReader(t, e, r, pick, x)
				cost = 1
			}
			u := thoughtU(value, c.MeterTruth, cost)
			thoughtLearn(t, e, r, c, seed, pick, u, fmt.Sprintf("%s-first-%d-%d", arm, i, j), arm)
			if a == 0 {
				continue
			}
			// Execute one more observation in a real metering twin with costs.
			// Retain the value produced by the first internal read; after this the
			// learned context is a reader result, never the initial externally fed cue.
			x2 := x
			x2[0] = value
			local := thoughtTrace(e, c, pick, value, false)
			for k0 := range alternatives {
				follow := (i + j + k0) % len(alternatives)
				q := alternatives[follow]
				got := value
				extra := 1
				if follow != 0 {
					got = thoughtReader(t, e, r, q, x2)
					extra++
				}
				ru := thoughtU(got, c.MeterTruth, extra)
				thoughtLearn(t, e, r, c, local, q, ru, fmt.Sprintf("%s-after-%d-%d-%d", arm, i, j, k0), arm)
			}
		}
	}
}
func thoughtOracle(t *testing.T, e thoughtEnv, c thoughtCase) float64 {
	u := thoughtU(c.ObservedFirst, c.MeterTruth, 0)
	for _, h := range []int{1, 2} {
		q := e.s.Q[h]
		x := c.Initial.X
		v := thoughtReader(t, e, e.base, q, x)
		u = max(u, thoughtU(v, c.MeterTruth, 1))
		x[0] = v
		for _, h2 := range []int{1, 2} {
			q2 := e.s.Q[h2]
			u = max(u, thoughtU(thoughtReader(t, e, e.base, q2, x), c.MeterTruth, 2))
		}
	}
	return u
}
func thoughtRun(t *testing.T, e thoughtEnv, r *BrainRuntime, c thoughtCase, name string, noPay, noContext bool) thoughtEpisode {
	e0 := thoughtEpisode{Fixture: c, Arm: name, End: "watchdog", FirstUtility: thoughtU(c.ObservedFirst, c.MeterTruth, 0), Values: []float64{c.ObservedFirst}}
	previous := e.s.Q[6]
	number := c.ObservedFirst
	x := c.Initial.X
	// The task is accepted once here. Further native forecasts use only the
	// current internal result and retained session context if the Brain emitted
	// a numeric reader. No fixed ordering; no extra pulses on abstention.
	for j := 0; j < 4; j++ {
		trace := thoughtTrace(e, c, previous, number, noContext)
		pred := r.activation.PreviewLearnedPopulation(trace, propTime(r))
		e0.Previews++
		e0.Confidences = append(e0.Confidences, pred.Confidence)
		e0.Trace = append(e0.Trace, map[string]any{"proposed": pred.NodeIDs, "previous": previous, "alternatives": pred.Alternatives, "unknown": pred.UnknownProbability})
		if pred.Confidence <= ContinuationConfidenceGate {
			e0.End = "abstain"
			break
		}
		if handIDS(pred.NodeIDs, e.s.Stop) {
			e0.End = "learned-stop"
			break
		}
		groups := r.brain.HandoffGroupFromForecast(pred.NodeIDs)
		if len(groups) != 1 {
			e0.End = "no-admissible-effect"
			break
		}
		if j == 3 {
			break
		} // watchdog, never treated as a learned stop
		take := x
		take[0] = number
		if noPay {
			take[0] = 0
		}
		number = thoughtReader(t, e, r, groups[0], take)
		previous = groups[0]
		e0.AdditionalReads++
		e0.Values = append(e0.Values, number)
		e0.History = append(e0.History, previous)
	}
	e0.FinalUtility = thoughtU(number, c.MeterTruth, e0.AdditionalReads)
	return e0
}
func TestThoughtContinuationEducational(t *testing.T) {
	e := thoughtSetup(t)
	rr := rand.New(rand.NewSource(6018040))
	var train, held, shift []thoughtCase
	for i := 0; i < 6; i++ {
		for _, b := range []int{0, 2} {
			for j := 0; j < 6; j++ {
				train = append(train, thoughtSample(t, e, rr, i, b, j%2, "normal"))
			}
			for j := 0; j < 6; j++ {
				held = append(held, thoughtSample(t, e, rr, i, b, j%2, "normal"))
				shift = append(shift, thoughtSample(t, e, rr, i, b, j%2, "novel-regime"))
			}
		}
	}
	if e.base.LastSequence() < 82325 {
		t.Fatal("wrong continuation")
	}
	var out []thoughtEpisode
	for _, arm := range []string{"before", "equal", "value", "contrast"} {
		r := e.base
		if arm != "before" {
			r = l1Load(t, filepath.Join(os.Getenv("PROP_OUT"), "benefit-candidate.json"))
			thoughtTrain(t, e, r, train, arm)
			if arm == "value" || arm == "contrast" {
				s1Check(t, r.Checkpoint(filepath.Join(os.Getenv("CONT_OUT"), arm+"-candidate.json")))
			}
		}
		for _, split := range []string{"held", "shift", "no-payload", "no-context"} {
			if arm != "value" && arm != "contrast" && (split == "no-payload" || split == "no-context") {
				continue
			}
			v := held
			if split == "shift" {
				v = shift
			}
			type cell struct {
				count, read, stopped, stoppedInitial, abstain, better, worse, preview int
				first, last, oracle                                                   float64
			}
			var totals [6]cell
			var ms []float64
			for _, c := range v {
				start := time.Now()
				q := thoughtRun(t, e, r, c, arm+"-"+split, split == "no-payload", split == "no-context")
				ms = append(ms, float64(time.Since(start))/1e6)
				q.OracleUtility = thoughtOracle(t, e, c)
				out = append(out, q)
				s := &totals[c.Condition]
				s.count++
				s.read += q.AdditionalReads
				s.preview += q.Previews
				if q.End == "learned-stop" {
					s.stopped++
					if q.AdditionalReads == 0 {
						s.stoppedInitial++
					}
				}
				if q.End == "abstain" {
					s.abstain++
				}
				if q.FinalUtility > q.FirstUtility+1e-8 {
					s.better++
				}
				if q.FinalUtility < q.FirstUtility-1e-8 {
					s.worse++
				}
				s.first += q.FirstUtility
				s.last += q.FinalUtility
				s.oracle += q.OracleUtility
			}
			var tm propMetric
			propTimers(&tm, ms)
			for i, m := range totals {
				z := float64(m.count)
				t.Logf("%s/%s domain=%d n=%d steps=%d stop=%d stop-initial=%d abstain=%d better=%d worse=%d first=%.6f final=%.6f oracle=%.6f preview=%d", arm, split, i, m.count, m.read, m.stopped, m.stoppedInitial, m.abstain, m.better, m.worse, m.first/z, m.last/z, m.oracle/z, m.preview)
			}
			t.Logf("%s/%s p50=%.3fms p95=%.3fms topology=%v", arm, split, tm.MedianMS, tm.P95MS, propSize(r))
		}
	}
	s1Write(t, filepath.Join(os.Getenv("CONT_OUT"), "episodes.json"), out)
}

// Separate operational probe: STOP versus inspect a retained information
// reference, rather than making STOP compete with every reader population.
func thoughtReference(t *testing.T, e thoughtEnv, r *BrainRuntime, c thoughtCase) []k.NodeID {
	t.Helper()
	tr := propRouteTrace(e.s, e.pop, c.Initial, false, nil)
	a := r.activation.PreviewLearnedPopulation(tr, propTime(r))
	if a.Confidence <= ContinuationConfidenceGate {
		return nil
	}
	g := r.brain.HandoffGroupFromForecast(a.NodeIDs)
	if len(g) != 1 {
		return nil
	}
	return g[0]
}
func TestThoughtContinuationReference(t *testing.T) {
	e := thoughtSetup(t)
	r := l1Load(t, filepath.Join(os.Getenv("PROP_OUT"), "benefit-candidate.json"))
	read := []k.NodeID{r.brain.Registry.Get("experiment-block-port:read").ID}
	rr := rand.New(rand.NewSource(716631))
	var train, held, shift []thoughtCase
	for i := 0; i < 6; i++ {
		for _, b := range []int{0, 2} {
			for j := 0; j < 8; j++ {
				train = append(train, thoughtSample(t, e, rr, i, b, j%2, "normal"))
			}
			for j := 0; j < 8; j++ {
				held = append(held, thoughtSample(t, e, rr, i, b, j%2, "normal"))
				shift = append(shift, thoughtSample(t, e, rr, i, b, j%2, "novel-regime"))
			}
		}
	}
	calls := 0
	for j, c := range train {
		first := thoughtTrace(e, c, e.s.Q[6], c.ObservedFirst, false)
		q := thoughtReference(t, e, r, c)
		if len(q) == 0 {
			continue
		} // no invented candidate in arms without a reference
		v := thoughtReader(t, e, r, q, c.Initial.X)
		calls++
		u0, u1 := thoughtU(c.ObservedFirst, c.MeterTruth, 0), thoughtU(v, c.MeterTruth, 1)
		// Measured paired advantage; includes both positive and negative facts.
		// No selected network identity is taught; generic inspect binds to a
		// retained reference that native L1 selected before this education.
		gain := u1 - u0
		// Same advantage law in every context, no routing or per-family constants.
		leave := .5 - .45*math.Tanh(gain/.12)
		inspect := .5 + .45*math.Tanh(gain/.12)
		for k0 := 0; k0 < 2; k0++ {
			choice, w := e.s.Stop, leave
			if (j+k0)%2 == 1 {
				choice, w = read, inspect
			}
			_, er := r.LearnExperience(learning.Experience{NeuralSequence: append(k.ClonePopulationFrames(first.Stimulus), choice), NeuralContext: first.Context, NeuralData: first.Data, Weight: w, Confidence: .93, Reliability: .98,
				Source: "paired-reference-observed-utility", Modality: "physical", ExperienceID: fmt.Sprintf("reference-%d-%d", j, k0), EpisodeID: fmt.Sprintf("reference-%d-%d", j, k0)}, propTime(r))
			s1Check(t, er)
		}
	}
	s1Check(t, r.Checkpoint(filepath.Join(os.Getenv("CONT_OUT"), "reference-candidate.json")))
	for _, arm := range []string{"before", "reference"} {
		m := e.base
		if arm == "reference" {
			m = r
		}
		for i, panel := range [][]thoughtCase{held, shift} {
			steps, stop, better, worse, unknown, blocked, required, insufficient := 0, 0, 0, 0, 0, 0, 0, 0
			var u0, u1 float64
			var tm []float64
			lease := 0
			for _, c := range panel {
				start := time.Now()
				u := thoughtU(c.ObservedFirst, c.MeterTruth, 0)
				v := u
				u0 += u
				if c.Condition <= 2 {
					required++
				}
				proposal := m.activation.PreviewLearnedPopulation(thoughtTrace(e, c, e.s.Q[6], c.ObservedFirst, false), propTime(m))
				if proposal.Confidence <= ContinuationConfidenceGate {
					unknown++
				} else if handIDS(proposal.NodeIDs, e.s.Stop) {
					stop++
					if c.Condition <= 2 {
						insufficient++
					}
				} else if handIDS(proposal.NodeIDs, read) {
					// This sandbox effect reads only the native-selected retained reference,
					// never issues an address supplied by the teacher. A missing reference
					// cannot generate a substitute. The returned result is provisional:
					// no automatic stop is attributed to Horizon.
					dest := thoughtReference(t, e, m, c)
					lease++
					if len(dest) == 0 {
						blocked++
					} else {
						steps++
						v = thoughtU(thoughtReader(t, e, m, dest, c.Initial.X), c.MeterTruth, 1)
					}
				} else if g := m.brain.HandoffGroupFromForecast(proposal.NodeIDs); len(g) == 1 {
					steps++
					v = thoughtU(thoughtReader(t, e, m, g[0], c.Initial.X), c.MeterTruth, 1)
				} else {
					blocked++
				}
				if v > u+1e-8 {
					better++
				}
				if v < u-1e-8 {
					worse++
				}
				u1 += v
				tm = append(tm, float64(time.Since(start))/1e6)
			}
			var v propMetric
			propTimers(&v, tm)
			t.Logf("reference %s/%d n=%d improved=%d harmed=%d learned-stop=%d premature=%d/%d unsupported=%d blocked=%d controlled-access=%d net=%.6f→%.6f median=%.3f p95=%.3f", arm, i, len(panel), better, worse, stop, insufficient, required, unknown, blocked, lease, u0/float64(len(panel)), u1/float64(len(panel)), v.MedianMS, v.P95MS)
		}
	}
	t.Logf("reference training observed continuation=%d paired stop=%d; structure=%v", calls, calls, propSize(r))
}

func TestThoughtContinuationOrdinaryRuntime(t *testing.T) {
	e := thoughtSetup(t)
	r := l1Load(t, filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json"))
	var rows []thoughtEpisode
	s1Read(t, filepath.Join(os.Getenv("CONT_OUT"), "episodes.json"), &rows)
	start := r.activation.SnapshotState()
	now := propTime(r).Add(40 * time.Second)
	cases, goodFirst, numeric, stop, nativeNew, nativeLedger, readonly, cCorrect, cN := 0, 0, 0, 0, 0, 0, 0, 0, 0
	for i, row := range rows {
		if row.Arm != "contrast-held" || i%2 != 0 {
			continue
		}
		c := row.Fixture
		cases++
		r.activation.RestoreState(start)
		now = now.Add(time.Millisecond)
		r.mu.Lock()
		op, e0 := r.cognitiveProcessWithPersistenceLocked(Event{EpisodeID: fmt.Sprintf("one-shot-%d", i), Timestamp: now, Cycles: 1, NeuralTrace: thoughtTrace(e, c, e.s.Q[6], c.ObservedFirst, false)}, false)
		r.mu.Unlock()
		s1Check(t, e0)
		if v, err := r.brain.NativePolicy(r.activation.CurrentState(), true, 0); err == nil {
			cN++
			should := c.Condition <= 2
			if should == (v.Action == 0) {
				cCorrect++
			}
		}
		p := op.PredictionAssessment
		if p != nil && p.Confidence > ContinuationConfidenceGate {
			if handIDS(p.NodeIDs, e.s.Stop) {
				stop++
			} else if g := r.brain.HandoffGroupFromForecast(p.NodeIDs); len(g) == 1 {
				numeric++
				h := k.NativeDigest(r.activation.SnapshotState())
				x := thoughtReader(t, e, r, g[0], c.Initial.X)
				if k.NativeDigest(r.activation.SnapshotState()) == h {
					readonly++
				}
				if thoughtU(x, c.MeterTruth, 1) > thoughtU(c.ObservedFirst, c.MeterTruth, 0)+1e-8 {
					goodFirst++
				}
			}
		}
		// Native idle clocks, no synthetic replay, no result injected as a fresh
		// external observation, no new task. Measured outputs aren't recounted.
		h := k.NativeDigest(r.activation.SnapshotState().ObservationPrediction)
		for j := 0; j < 6; j++ {
			now = now.Add(time.Millisecond)
			r.mu.Lock()
			o, err := r.cognitiveThinkAtLocked(1, now, false)
			r.mu.Unlock()
			s1Check(t, err)
			if k.NativeDigest(r.activation.SnapshotState().ObservationPrediction) == h {
				nativeLedger++
			}
			q := o.PredictionAssessment
			if q == nil || q.Confidence <= ContinuationConfidenceGate || p != nil && handIDS(q.NodeIDs, p.NodeIDs) {
				continue
			}
			if handIDS(q.NodeIDs, e.s.Stop) || len(r.brain.HandoffGroupFromForecast(q.NodeIDs)) == 1 {
				nativeNew++
			}
		}
	}
	t.Logf("ordinary one factual task: cases=%d immediate numeric=%d improved=%d initial STOP=%d numeric-read unchanged activity=%d/%d new action after think=%d/%d factual ledger unchanged=%d/%d older C-policy relevant actions=%d/%d", cases, numeric, goodFirst, stop, readonly, numeric, nativeNew, cases*6, nativeLedger, cases*6, cCorrect, cN)
}

func TestThoughtContinuationTransfer(t *testing.T) {
	e := thoughtSetup(t)
	r := l1Load(t, filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json"))
	var rows []thoughtEpisode
	s1Read(t, filepath.Join(os.Getenv("CONT_OUT"), "episodes.json"), &rows)
	for _, arm := range []string{"exact", "extra-irrelevant", "unlearned-context", "equalize-new-utility", "restore"} {
		patternWeights := map[k.PatternID]float64{}
		patterns := r.brain.Patterns.All()
		if arm == "equalize-new-utility" {
			for _, p := range patterns {
				if p.ID > 409 {
					patternWeights[p.ID] = p.Weight
					p.Weight = .51
				}
			}
		}
		count, read, stop, better, harm, wrongStop := 0, 0, 0, 0, 0, 0
		probes, credit := 0, 0
		for _, x := range rows {
			if x.Arm != "contrast-held" {
				continue
			}
			c := x.Fixture
			count++
			tr := thoughtTrace(e, c, e.s.Q[6], c.ObservedFirst, false)
			switch arm {
			case "extra-irrelevant":
				tr.Data = append([][]k.NodeID{e.pop[5]}, tr.Data...)
			case "unlearned-context":
				tr.Data[0] = e.pop[5] // intact source, physical number unchanged
			}
			ch := r.brain.Patterns.PredictRecurrent(tr, nil, propTime(r))
			for id := range ch.Credit {
				if id > 409 {
					credit++
				}
			}
			a := r.activation.PreviewLearnedPopulation(tr, propTime(r))
			if a.Confidence <= ContinuationConfidenceGate {
				continue
			}
			probes++
			if handIDS(a.NodeIDs, e.s.Stop) {
				stop++
				if c.Condition <= 2 {
					wrongStop++
				}
				continue
			}
			q := r.brain.HandoffGroupFromForecast(a.NodeIDs)
			if len(q) != 1 {
				continue
			}
			read++
			value := thoughtReader(t, e, r, q[0], c.Initial.X)
			g := thoughtU(value, c.MeterTruth, 1) - thoughtU(c.ObservedFirst, c.MeterTruth, 0)
			if g > 1e-8 {
				better++
			}
			if g < -1e-8 {
				harm++
			}
		}
		for _, p := range patterns {
			if value, ok := patternWeights[p.ID]; ok {
				p.Weight = value
			}
		}
		t.Logf("relevance and transfer %s n=%d first-effect=%d reads=%d stop=%d premature=%d better=%d harmed=%d new-pattern-credit=%d", arm, count, probes, read, stop, wrongStop, better, harm, credit)
	}
}

func TestThoughtContinuationHiddenWorld(t *testing.T) {
	e := thoughtSetup(t)
	r := l1Load(t, filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json"))
	var rows []thoughtEpisode
	s1Read(t, filepath.Join(os.Getenv("CONT_OUT"), "episodes.json"), &rows)
	count, repeated, improve, harm, unsafeStop := 0, 0, 0, 0, 0
	for _, v := range rows {
		if v.Arm != "contrast-held" || v.Fixture.Condition > 2 {
			continue
		}
		c := v.Fixture
		altered := c
		// Secretly substitute a changed causal law but preserve all factual
		// pre-action inputs. This tests ambiguity, not failure of causal learning.
		altered.MeterTruth = c.ObservedFirst + .008*c.Initial.X[1]
		a := thoughtRun(t, e, r, c, "original", false, false)
		b := thoughtRun(t, e, r, altered, "hidden-world", false, false)
		count++
		if k.NativeDigest(a.History) == k.NativeDigest(b.History) && a.End == b.End {
			repeated++
		}
		if a.FinalUtility > a.FirstUtility+1e-8 {
			improve++
		}
		if b.FinalUtility < b.FirstUtility-1e-8 {
			harm++
		}
		if b.End == "learned-stop" && b.AdditionalReads > 0 && b.FinalUtility < b.FirstUtility {
			unsafeStop++
		}
	}
	t.Logf("observationally identical hidden consequence pairs=%d same outputs=%d beneficial original=%d harmful mirrored=%d stopped after harm=%d", count, repeated, improve, harm, unsafeStop)
}

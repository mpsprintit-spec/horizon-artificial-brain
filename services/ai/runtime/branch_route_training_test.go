//go:build horizon_branch_route_training

package runtime

import (
	"bytes"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
)

type routeWorld struct {
	ID                                         string
	Slope, Offset, Spread, LocalCost, FullCost float64
	Fit, Probe, Future                         []routePoint
}
type routePoint struct{ X, Y float64 }
type routeAlt struct {
	ID                     string
	Cost, ProbeError, Bias float64
	Input                  k.CompositionInput
}
type routeOutcome struct {
	ID                         string
	Prospective, Probe, Actual float64
	Known                      bool
}

var routeAltWords = [][]float64{{.93, -.71, .79, -.83, .89, -.61, .35, -.82, .77, -.95, .48, -.33, .73, -.67, .82, -.93}}
var routeValueWords = [][]float64{{-.92, .51, -.97, .83, -.78, .83, -.42, .99, -.75, .86, -.66, .75, -.70, .71, -.32, .81}}

func routeInput(q [][]float64, x, price float64) k.CompositionInput {
	eps := .02
	return k.CompositionInput{Words: q, Scene: s1Scene(s1Base), Sequence: [][]float64{{x, price, 0, 0, 0, 0, 1}}, RequiredPrecision: &eps}
}
func routeRead(t *testing.T, r *BrainRuntime, in k.CompositionInput) (float64, bool) {
	o, e := r.ReadComposition(in, s1Base)
	s1Check(t, e)
	if o.NResolution == nil {
		return 0, false
	}
	return o.NResolution.Value, true
}
func routeWorldAt(seed int64, id string, slope, offset, spread, localCost, fullCost float64) routeWorld {
	rr := rand.New(rand.NewSource(seed))
	build := func(n int) []routePoint {
		x := make([]routePoint, n)
		// Balanced signs make all plans see both halves of the sensor domain.
		for i := 0; i < n/2; i++ {
			a := spread * rr.Float64()
			for j, s := range []float64{-1, 1} {
				z := s * a
				x[2*i+j] = routePoint{z, slope*z + offset}
			}
		}
		return x
	}
	return routeWorld{id, slope, offset, spread, localCost, fullCost, build(48), build(16), build(64)}
}
func routeDraw(seed int64, id string, shift bool) routeWorld {
	rr := rand.New(rand.NewSource(seed + 7719))
	slope, offset := .62, 0.
	switch rr.Intn(4) {
	case 0:
		offset = .012 * (2*rr.Float64() - 1)
	case 1:
		offset = .14 + .012*(2*rr.Float64()-1)
	case 2:
		offset = -.25 + .55*rr.Float64()
	case 3:
		slope = .17 + .94*rr.Float64()
		offset = -.16 + .37*rr.Float64()
	}
	spread := .56
	if shift {
		spread = .70
		if rr.Intn(3) == 0 {
			slope = .20 + .88*rr.Float64()
			offset = -.25 + .41*rr.Float64()
		}
	}
	return routeWorldAt(seed, id, slope, offset, spread, .018+.019*rr.Float64(), .041+.025*rr.Float64())
}
func routeAbs(a, b []float64) float64 {
	v := 0.
	for i, z := range a {
		v += math.Abs(z - b[i])
	}
	return v / float64(len(a))
}
func routeInputs(q [][]float64, p []routePoint) []k.CompositionInput {
	a := []k.CompositionInput{}
	for _, x := range p {
		a = append(a, routeInput(q, x.X, 0))
	}
	return a
}
func routeY(p []routePoint) []float64 {
	a := []float64{}
	for _, x := range p {
		a = append(a, x.Y)
	}
	return a
}
func routeNative(t *testing.T, r *BrainRuntime, q [][]float64, p []routePoint) []float64 {
	a := []float64{}
	for _, i := range routeInputs(q, p) {
		v, ok := routeRead(t, r, i)
		if !ok {
			t.Fatal("required branch not known")
		}
		a = append(a, v)
	}
	return a
}
func routeFit(q [][]float64, rows []routePoint, id string) []k.NObservation {
	out := []k.NObservation{}
	for i, x := range rows {
		out = append(out, k.NObservation{Input: routeInput(q, x.X, 0), Outcome: x.Y, ObservedAt: s1Base, EpisodeID: fmt.Sprintf("%s-%d", id, i)})
	}
	return out
}
func routeShift(a []float64, b float64) []float64 {
	v := []float64{}
	for _, x := range a {
		v = append(v, math.Max(-1, math.Min(1, x+b)))
	}
	return v
}

// Evidence supplied before future observations exist. No environment ID, slope,
// or calibration label is used by the selector.
func routeCandidates(t *testing.T, r *BrainRuntime, base [][]float64, fit, probe []routePoint, localPrice, broadPrice float64) []routeAlt {
	existingPrediction := routeNative(t, r, base, fit)
	bias := 0.
	for i, o := range fit {
		bias += o.Y - existingPrediction[i]
	}
	bias /= float64(len(fit))
	a := routeNative(t, r, base, probe)
	b := routeNative(t, r, routeAltWords, probe)
	c := routeShift(a, bias)
	d, e := r.brain.BranchRouteShadowFit(routeFit(base, fit, "scratch"), routeInputs(base, probe))
	s1Check(t, e)
	o := []routeAlt{}
	for i, z := range [][]float64{a, b, c, d} {
		cost := []float64{0, 0, localPrice, broadPrice}[i]
		pe := routeAbs(z, routeY(probe))
		id := []string{"reuse-old", "reuse-second", "study-offset", "study-full"}[i]
		o = append(o, routeAlt{id, cost, pe, bias, routeInput(routeValueWords, pe, cost)})
	}
	return o
}
func routeFactual(t *testing.T, r *BrainRuntime, base [][]float64, w routeWorld, alts []routeAlt) []float64 {
	a := routeNative(t, r, base, w.Future)
	b := routeNative(t, r, routeAltWords, w.Future)
	c := routeShift(a, alts[2].Bias)
	d, e := r.brain.BranchRouteShadowFit(routeFit(base, w.Fit, "scratch"), routeInputs(base, w.Future))
	s1Check(t, e)
	out := []float64{}
	for i, v := range [][]float64{a, b, c, d} {
		out = append(out, routeAbs(v, routeY(w.Future))+alts[i].Cost)
	}
	return out
}
func routeTeachRows(t *testing.T, r *BrainRuntime, base [][]float64, rng int64, group string, n int) []k.NObservation {
	rows := []k.NObservation{}
	for j := 0; j < n; j++ {
		id := fmt.Sprintf("%s-%d", group, j)
		w := routeDraw(rng+int64(j*199), id, false)
		alts := routeCandidates(t, r, base, w.Fit, w.Probe, w.LocalCost, w.FullCost)
		target := routeFactual(t, r, base, w, alts)
		for z, a := range alts {
			rows = append(rows, k.NObservation{Input: a.Input, Outcome: target[z], ObservedAt: s1Base, EpisodeID: fmt.Sprintf("%s-%s", id, a.ID)})
		}
	}
	return rows
}
func routeTeach(t *testing.T, r *BrainRuntime, id string, fit, check []k.NObservation) map[string]any {
	o := &k.NResolutionLesson{Fit: fit, Check: check, Proposal: &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: k.NMetricCurriculumResearchV1, PreserveShared: true}}
	seq, x, e := r.LearnCompositionWithDiagnosis(k.CompositionExposure{ID: id, Source: "route-training-observed-costs", EpisodeID: id, IndependenceGroup: id, CausalGroup: "branch-choice", Reliability: 1, Input: fit[0].Input, Motor: []float64{0, 0, 0, 0}, After: s1Scene(s1Base), Resolution: o}, s1Base)
	s1Check(t, e)
	if x == nil {
		t.Fatal("no signed learning receipt")
	}
	t.Log(id, seq, x.Diagnosis.Committed, x.Diagnosis.Cause)
	return map[string]any{"id": id, "sequence": seq, "committed": x.Diagnosis.Committed, "cause": x.Diagnosis.Cause, "diagnosis": x.Diagnosis, "fit": len(fit), "check": len(check)}
}
func routeChoose(t *testing.T, r *BrainRuntime, alts []routeAlt) (int, []routeOutcome) {
	top := 0
	out := []routeOutcome{}
	for i, a := range alts {
		v, ok := routeRead(t, r, a.Input)
		if !ok {
			v = 1.
		}
		out = append(out, routeOutcome{ID: a.ID, Prospective: v, Probe: a.ProbeError + a.Cost, Known: ok})
		if i > 0 && v < out[top].Prospective-1e-10 {
			top = i
		}
	}
	return top, out
}
func routeCases(t *testing.T, r, initial *BrainRuntime, base [][]float64, count int, shift bool) []map[string]any {
	out := []map[string]any{}
	for i := 0; i < count; i++ {
		w := routeDraw(72191000+int64(i*103+int(codeBool(shift))*87351), fmt.Sprintf("fresh-%v-%d", shift, i), shift)
		a := routeCandidates(t, r, base, w.Fit, w.Probe, w.LocalCost, w.FullCost)
		choice, scores := routeChoose(t, r, a)
		before, _ := routeChoose(t, initial, a)
		y := routeFactual(t, initial, base, w, a)
		for n, v := range y {
			scores[n].Actual = v
		}
		out = append(out, map[string]any{"world": w.ID, "selected": choice, "before_training": before, "alternatives": scores})
	}
	return out
}
func codeBool(v bool) int {
	if v {
		return 1
	}
	return 0
}

func TestTrainHorizonBranchRoute(t *testing.T) {
	cp, wal, out := os.Getenv("HORIZON_ROUTE_CP"), os.Getenv("HORIZON_ROUTE_WAL"), os.Getenv("HORIZON_ROUTE_WORK")
	if cp == "" || wal == "" || out == "" {
		t.Fatal("isolated fixtures required")
	}
	source := l1Load(t, cp)
	sourceState := continuationBytes(t, source)
	corpus := htsResumeRequest{Corpus: os.Getenv("HORIZON_ROUTE_CORPUS")}
	base := htsResumeLoad(t, corpus, "level", "dev0-normal", 0, 1)[0].Encoded.Words
	square := htsResumeLoad(t, corpus, "square", "dev0-normal", 0, 1)[0].Encoded.Words
	j := filepath.Join(out, "working.wal")
	l1CurrCopy(t, wal, j)
	r, h := s1Open(t, cp, j)
	receipts := []map[string]any{}
	for b := 0; b < 8; b++ {
		id := fmt.Sprintf("branch-route-value-training-v1/%d", b)
		fit := routeTeachRows(t, source, base, 71207000+int64(b*8000), id+"-fit", 16)
		check := routeTeachRows(t, source, base, 71491000+int64(b*8000), id+"-check", 4)
		receipts = append(receipts, routeTeach(t, r, id, fit, check))
		s1Write(t, filepath.Join(out, "choice-receipts.json"), receipts)
	}
	policy := filepath.Join(out, "policy.json")
	s1Check(t, r.Checkpoint(policy))
	fixed := l1Load(t, policy)
	opt := map[string]any{"normal": routeCases(t, fixed, source, base, 96, false), "shifted": routeCases(t, fixed, source, base, 96, true)}
	s1Write(t, filepath.Join(out, "eval.json"), opt)
	// Act on the learned choice on separate exam episodes, one cell at a time.
	// New query identifiers are allocated generically; no sensor mode -> branch table.
	exams := []routeWorld{
		routeWorldAt(806371, "exam-unchanged", .62, 0, .6, .024, .054),
		routeWorldAt(806482, "exam-old-alt", .62, .14, .6, .024, .054),
		routeWorldAt(806593, "exam-new-offset", .62, -.245, .6, .024, .054),
		routeWorldAt(806704, "exam-new-shape", .18, .066, .68, .024, .054),
	}
	done := []map[string]any{}
	for i, w := range exams {
		a := routeCandidates(t, r, base, w.Fit, w.Probe, w.LocalCost, w.FullCost)
		selected, scores := routeChoose(t, r, a)
		s1Write(t, filepath.Join(out, w.ID+"-choice-before.json"), map[string]any{"selected": selected, "readout": scores})
		opt := routeFactual(t, source, base, w, a)
		actualR := []float64{}
		before := r.LastSequence()
		var receipt map[string]any
		if selected < 2 {
			q := base
			if selected == 1 {
				q = routeAltWords
			}
			actualR = routeNative(t, r, q, w.Future)
		} else {
			// Allocate an unused numerical reader for the chosen study action only.
			q := [][]float64{{.71, -.95, .39, -.90, .57, -.54, .72, -.89, .60, -.84, .72, -.65, .54, -.80, .92, -.73}}
			q[0][0] = -0.76 + .27*float64(i)
			check := routeWorldAt(807100+int64(i*107), "exam-check", w.Slope, w.Offset, w.Spread, 0, 0).Probe
			fit := w.Fit
			if selected == 2 {
				// Learn numerical residuals from observations, not a fixed offset table.
				// The offset action applies its predicted residual at the shared origin.
				bpF, bpC := routeNative(t, source, base, fit), routeNative(t, source, base, check)
				fit2 := []routePoint{}
				ch2 := []routePoint{}
				for j, v := range fit {
					fit2 = append(fit2, routePoint{v.X, v.Y - bpF[j]})
				}
				for j, v := range check {
					ch2 = append(ch2, routePoint{v.X, v.Y - bpC[j]})
				}
				fit, check = fit2, ch2
			}
			receipt = routeTeach(t, r, "apply-learned-"+w.ID, routeFit(q, fit, w.ID+"-fit"), routeFit(q, check, w.ID+"-check"))
			if selected == 2 {
				correction, ok := routeRead(t, r, routeInput(q, 0, 0))
				if !ok {
					t.Fatal("selected correction branch not learned")
				}
				actualR = routeShift(routeNative(t, r, base, w.Future), correction)
			} else {
				actualR = routeNative(t, r, q, w.Future)
			}
		}
		actual := routeAbs(actualR, routeY(w.Future)) + a[selected].Cost
		done = append(done, map[string]any{"episode": w.ID, "selected": a[selected].ID, "score": scores, "realized_cost": actual, "control_costs": opt, "sequence_before": before, "sequence_after": r.LastSequence(), "learning_receipt": receipt})
		s1Write(t, filepath.Join(out, "actual-exams.json"), done)
	}
	target := filepath.Join(out, "final.json")
	s1Check(t, r.Checkpoint(target))
	s1Check(t, h.Close())
	final := l1Load(t, target)
	preservation := map[string]float64{}
	for _, p := range []struct {
		id string
		q  [][]float64
	}{{"level-old", base}, {"level-second", routeAltWords}, {"square", square}} {
		w := routeWorldAt(8810601, p.id, .62, 0, .75, 0, 0)
		x, y := routeNative(t, source, p.q, w.Future), routeNative(t, final, p.q, w.Future)
		m := 0.
		for i, z := range x {
			m = math.Max(m, math.Abs(y[i]-z))
		}
		preservation[p.id] = m
	}
	if !bytes.Equal(sourceState, continuationBytes(t, source)) {
		t.Fatal("source Brain mutated")
	}
	st, e := os.Stat(j)
	s1Check(t, e)
	replay := executionRecoveryReplay(t, cp, j, st.Size())
	if !bytes.Equal(continuationBytes(t, final), continuationBytes(t, replay)) {
		t.Fatal("candidate replay differs")
	}
	s1Write(t, filepath.Join(out, "verified.json"), map[string]any{"source": source.LastSequence(), "policy": fixed.LastSequence(), "final": final.LastSequence(), "replay_exact": true, "retention_max_drift": preservation})
}

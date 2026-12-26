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

var broadTestWord = [][]float64{{.97, -.91, .59, -.45, -.83, .93, -.18, .71, -.88, .92, -.60, -.87, .84, -.96, .53, .68}}

type testPlan struct {
	Tag   string
	Fee   float64
	Input k.CompositionInput
}

func testInitial(t *testing.T, base *BrainRuntime, q [][]float64, w broadTask) ([]broadCandidate, []testPlan) {
	z := w
	z.Near, z.Stress = w.Near[:2], w.Near[:2]
	// Never reads the outcome of the optional tests. Candidate disagreement is
	// measured on unlabelled copies of commands from the upcoming wider probe.
	baseAlts := broadPrepare(t, base, q, z)
	near := []float64{}
	for _, a := range baseAlts {
		near = append(near, a.Near+a.Fee)
	}
	j := broadBest(near)
	gap := math.Inf(1)
	for i, v := range near {
		if i != j {
			gap = math.Min(gap, math.Abs(v-near[j]))
		}
	}
	delta := 0.
	for _, s := range w.Stress[:4] {
		x := broadPath{Initial: s.Initial, Commands: s.Commands}
		a, b := math.Inf(1), math.Inf(-1)
		for _, m := range baseAlts {
			p := m.Predict(x)
			a = math.Min(a, p)
			b = math.Max(b, p)
		}
		delta += (b - a) / 4
	}
	plans := []testPlan{}
	for i, tag := range []string{"no-extra-test", "additional-near", "additional-wide"} {
		fee := []float64{0, .0015, .0035}[i] * w.Fee
		in := routeInput(broadTestWord, near[j], delta)
		a, b := 0., 0.
		if i == 1 {
			a = 1.
		}
		if i == 2 {
			b = 1.
		}
		in.Sequence[0][2] = gap
		in.Sequence[0][3] = fee
		in.Sequence[0][4] = a
		in.Sequence[0][5] = b
		tol := .017
		in.RequiredPrecision = &tol
		plans = append(plans, testPlan{tag, fee, in})
	}
	return baseAlts, plans
}
func testAfterChoice(t *testing.T, r *BrainRuntime, alt []broadCandidate, w broadTask, which int) (float64, float64, string) {
	a := append([]broadCandidate{}, alt...)
	switch which {
	case 1:
		for i, m := range a {
			e := broadError(m.Predict, w.Near)
			a[i].Near, a[i].Stress = e, e
		}
	case 2:
		for i, m := range a {
			a[i].Stress = broadError(m.Predict, w.Stress[:4])
		}
	}
	scores := []float64{}
	for _, m := range a {
		p, ok := routeRead(t, r, broadInput(m, true))
		if !ok {
			t.Fatal("prior reasoning scorer missing")
		}
		scores = append(scores, p)
	}
	m := a[broadBest(scores)]
	return broadError(m.Predict, w.Future) + m.Fee, m.Fee, m.Name
}
func testExamples(t *testing.T, r, base *BrainRuntime, q [][]float64, seed int64, n int, group string) []k.NObservation {
	out := []k.NObservation{}
	for i := 0; i < n; i++ {
		w := broadMake(seed+int64(i*157), i%5)
		a, p := testInitial(t, base, q, w)
		for j, v := range p {
			y, _, _ := testAfterChoice(t, r, a, w, j)
			out = append(out, k.NObservation{Input: v.Input, Outcome: y + v.Fee, ObservedAt: s1Base, EpisodeID: fmt.Sprintf("%s-%d-%d", group, w.ID, j)})
		}
	}
	return out
}
func TestBroadTestChoiceEducation(t *testing.T) {
	root := os.Getenv("HORIZON_BROAD_WORK")
	pre := filepath.Join(root, "final.json")
	wal := filepath.Join(root, "working.wal")
	if root == "" {
		t.Fatal("course source required")
	}
	out := filepath.Join(root, "test-choice")
	s1Check(t, os.Mkdir(out, 0700))
	postW := filepath.Join(out, "working.wal")
	l1CurrCopy(t, wal, postW)
	source := l1Load(t, pre)
	prior := continuationBytes(t, source)
	before := l1Load(t, os.Getenv("HORIZON_BROAD_CP"))
	c := htsResumeRequest{Corpus: os.Getenv("HORIZON_BROAD_CORPUS")}
	q := htsResumeLoad(t, c, "level", "dev0-normal", 0, 1)[0].Encoded.Words
	r, h := s1Open(t, pre, postW)
	receipts := []map[string]any{}
	for i := 0; i < 8; i++ {
		id := fmt.Sprintf("broad-test-choice-v1/%d", i)
		x := testExamples(t, source, before, q, 90917300+int64(i*17177), 16, id+"-fit")
		y := testExamples(t, source, before, q, 98102700+int64(i*19139), 6, id+"-check")
		receipts = append(receipts, routeTeach(t, r, id, x, y))
		s1Write(t, filepath.Join(out, "receipts.json"), receipts)
	}
	cp := filepath.Join(out, "final.json")
	s1Check(t, r.Checkpoint(cp))
	s1Check(t, h.Close())
	learned := l1Load(t, cp)
	snap := continuationBytes(t, learned)
	records := []map[string]any{}
	for f := 5; f <= 11; f++ {
		for j := 0; j < 18; j++ {
			w := broadMake(int64(128073000+f*39931+j*71), f)
			m, plans := testInitial(t, before, q, w)
			rank := []float64{}
			known := 0
			for _, p := range plans {
				x, ok := routeRead(t, learned, p.Input)
				if ok {
					known++
				} else {
					x = 1.
				}
				rank = append(rank, x)
			}
			picked := broadBest(rank)
			perm := append([]float64{}, rank...)
			rr := rand.New(rand.NewSource(w.ID + 9871))
			rr.Shuffle(len(perm), func(i, j int) { perm[i], perm[j] = perm[j], perm[i] })
			choices := map[string]int{"learned": picked, "masked": 0, "always-wide": 2, "always-near": 1, "permuted": broadBest(perm)}
			achieved, _, chosenMethod := testAfterChoice(t, learned, m, w, picked)
			actual := make([]float64, len(plans))
			for i, p := range plans {
				z, _, _ := testAfterChoice(t, learned, m, w, i)
				actual[i] = z + p.Fee
			}
			if math.Abs(actual[picked]-(achieved+plans[picked].Fee)) > 1e-10 {
				t.Fatal("executed path mismatch")
			}
			records = append(records, map[string]any{"family": f, "episode": w.ID, "choices": choices, "costs": actual, "scores": rank, "known": known, "chosen_method": chosenMethod, "observations_used": 2 + []int{0, 4, 4}[picked]})
		}
	}
	if !bytes.Equal(snap, continuationBytes(t, learned)) || !bytes.Equal(prior, continuationBytes(t, source)) {
		t.Fatal("probe choice corrupted prior")
	}
	outScores := 0.
	for i := 0; i < 64; i++ {
		m := broadCandidate{Near: .003 * float64(i), Stress: .0027 * float64(i), Fee: .013}
		a, b := routeReadPair(t, source, learned, broadInput(m, true))
		outScores = math.Max(outScores, math.Abs(a-b))
	}
	oldDelta := 0.
	for _, sub := range []string{"level", "ordering", "trend", "distance", "lag", "transfer_lag", "square"} {
		row := append(htsResumeLoad(t, c, sub, "dev0-normal", 0, 32), htsResumeLoad(t, c, sub, "dev1-shifted", 0, 32)...)
		_, a := htsResumeMeasure(t, source, row, sub == "ordering")
		_, b := htsResumeMeasure(t, learned, row, sub == "ordering")
		for j, v := range a {
			oldDelta = math.Max(oldDelta, math.Abs(v-b[j]))
		}
	}
	size, e := os.Stat(postW)
	s1Check(t, e)
	replay := executionRecoveryReplay(t, pre, postW, size.Size())
	if !bytes.Equal(continuationBytes(t, replay), snap) {
		t.Fatal("probe choice replay mismatch")
	}
	s1Write(t, filepath.Join(out, "eval.json"), records)
	s1Write(t, filepath.Join(out, "verified.json"), map[string]any{"source": source.LastSequence(), "end": learned.LastSequence(), "replay_exact": true, "old_reader_drift": oldDelta, "prior_reasoning_score_drift": outScores})
}

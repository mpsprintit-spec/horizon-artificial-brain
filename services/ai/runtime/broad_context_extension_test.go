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

var broadWideWord = [][]float64{{-.69, .91, -.98, -.58, .94, -.42, .61, .90, -.97, .75, -.60, .44, -.86, .96, .63, -.89}}

func extendInput(m broadCandidate, w broadTask) k.CompositionInput {
	x := broadInput(m, true)
	x.Words = broadWideWord
	n := 0.
	for _, p := range w.Stress {
		n += float64(len(p.Commands))
	}
	x.Sequence[0][3] = n / (8 * float64(len(w.Stress)))
	return x
}
func extendCases(t *testing.T, old, pre, education *BrainRuntime, q [][]float64, families []int, seed int64, n int) []map[string]any {
	out := []map[string]any{}
	for _, f := range families {
		for j := 0; j < n; j++ {
			w := broadMake(seed+int64(f*12737+j*231), f)
			methods := broadPrepare(t, old, q, w)
			a, b, c, d := []float64{}, []float64{}, []float64{}, []float64{}
			known := 0
			for _, m := range methods {
				x, ok := routeRead(t, education, extendInput(m, w))
				if ok {
					known++
				} else {
					x = 1
				}
				p, _ := routeRead(t, pre, broadInput(m, true))
				q, _ := routeRead(t, old, routeInput(routeValueWords, m.Stress, m.Fee))
				a = append(a, x)
				b = append(b, p)
				c = append(c, q)
				d = append(d, m.Stress+m.Fee)
			}
			scrambled := append([]float64{}, a...)
			rr := rand.New(rand.NewSource(w.ID + 81))
			rr.Shuffle(len(a), func(i, j int) { scrambled[i], scrambled[j] = scrambled[j], scrambled[i] })
			chosen := map[string]int{"wide-educated": broadBest(a), "original-educated": broadBest(b), "prior-with-stress": broadBest(c), "probe-heuristic": broadBest(d), "always-imagine": 2, "no-score": 0, "permuted": broadBest(scrambled)}
			facts, names := []float64{}, []string{}
			for _, m := range methods {
				facts = append(facts, broadError(m.Predict, w.Future)+m.Fee)
				names = append(names, m.Name)
			}
			out = append(out, map[string]any{"family": f, "episode": w.ID, "chosen": chosen, "costs": facts, "names": names, "known": known})
		}
	}
	return out
}
func extendTeach(t *testing.T, old *BrainRuntime, q [][]float64, seed int64, n, b int, group string) []k.NObservation {
	out := []k.NObservation{}
	families := []int{0, 1, 2, 3, 4, 12, 13, 14}
	for j := 0; j < n; j++ {
		f := families[(j+b)%len(families)]
		w := broadMake(seed+int64(j*181), f)
		for i, m := range broadPrepare(t, old, q, w) {
			out = append(out, k.NObservation{Input: extendInput(m, w), Outcome: broadError(m.Predict, w.Future) + m.Fee, ObservedAt: s1Base, EpisodeID: fmt.Sprintf("%s-%d-%d", group, w.ID, i)})
		}
	}
	return out
}
func TestBroadContextExtension(t *testing.T) {
	base := os.Getenv("HORIZON_BROAD_WORK")
	if base == "" {
		t.Fatal("explicit source required")
	}
	cp, wal := filepath.Join(base, "final.json"), filepath.Join(base, "working.wal")
	out := filepath.Join(base, "wide")
	s1Check(t, os.Mkdir(out, 0700))
	pre, old := l1Load(t, cp), l1Load(t, os.Getenv("HORIZON_BROAD_CP"))
	start := continuationBytes(t, pre)
	c := htsResumeRequest{Corpus: os.Getenv("HORIZON_BROAD_CORPUS")}
	q := htsResumeLoad(t, c, "level", "dev0-normal", 0, 1)[0].Encoded.Words
	working := filepath.Join(out, "working.wal")
	l1CurrCopy(t, wal, working)
	r, h := s1Open(t, cp, working)
	receipts := []map[string]any{}
	for i := 0; i < 10; i++ {
		id := fmt.Sprintf("broad-mixed-context-v1/%d", i)
		f := extendTeach(t, old, q, 133177000+int64(i*17947), 12, i, id+"-fit")
		check := extendTeach(t, old, q, 140663000+int64(i*18127), 5, i, id+"-check")
		receipts = append(receipts, routeTeach(t, r, id, f, check))
		s1Write(t, filepath.Join(out, "receipts.json"), receipts)
	}
	dest := filepath.Join(out, "final.json")
	s1Check(t, r.Checkpoint(dest))
	s1Check(t, h.Close())
	educated := l1Load(t, dest)
	state := continuationBytes(t, educated)
	s1Write(t, filepath.Join(out, "temporal.json"), extendCases(t, old, pre, educated, q, []int{5, 6, 7, 8}, 155710000, 24))
	s1Write(t, filepath.Join(out, "static.json"), extendCases(t, old, pre, educated, q, []int{9, 10, 11, 15, 16}, 161770000, 24))
	drift := map[string]float64{}
	for _, subject := range []string{"level", "ordering", "trend", "distance", "lag", "transfer_lag", "square"} {
		panel := append(htsResumeLoad(t, c, subject, "dev0-normal", 0, 32), htsResumeLoad(t, c, subject, "dev1-shifted", 0, 32)...)
		_, a := htsResumeMeasure(t, pre, panel, subject == "ordering")
		_, b := htsResumeMeasure(t, educated, panel, subject == "ordering")
		d := 0.
		for j, x := range a {
			d = math.Max(d, math.Abs(x-b[j]))
		}
		drift[subject] = d
	}
	for i := 0; i < 64; i++ {
		m := broadCandidate{Near: .003 * float64(i), Stress: .0027 * float64(i), Fee: .013}
		x, y := routeReadPair(t, pre, educated, broadInput(m, true))
		drift["first-strategy"] = math.Max(drift["first-strategy"], math.Abs(x-y))
		x, y = routeReadPair(t, pre, educated, routeInput(routeValueWords, m.Near, m.Fee))
		drift["original-route"] = math.Max(drift["original-route"], math.Abs(x-y))
		x, y = routeReadPair(t, pre, educated, routeInput(routeAltWords, .76*(float64(i)-31.5)/31.5, 0))
		drift["level-second"] = math.Max(drift["level-second"], math.Abs(x-y))
	}
	if !bytes.Equal(start, continuationBytes(t, pre)) || !bytes.Equal(state, continuationBytes(t, educated)) {
		t.Fatal("read-only scope altered")
	}
	s, e := os.Stat(working)
	s1Check(t, e)
	replay := executionRecoveryReplay(t, cp, working, s.Size())
	if !bytes.Equal(state, continuationBytes(t, replay)) {
		t.Fatal("replay differs")
	}
	s1Write(t, filepath.Join(out, "verified.json"), map[string]any{"source": pre.LastSequence(), "end": educated.LastSequence(), "exact": true, "retention": drift})
}

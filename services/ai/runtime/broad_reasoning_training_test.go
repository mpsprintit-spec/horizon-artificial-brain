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

type broadStep struct{ U, V float64 }
type broadPath struct {
	Initial  float64
	Commands []broadStep
	Truth    []float64
}
type broadTask struct {
	ID                             int64
	Family                         int
	Examples, Near, Stress, Future []broadPath
	Fee                            float64
}
type broadCandidate struct {
	Name              string
	Near, Stress, Fee float64
	Predict           func(broadPath) float64
}
type broadRecord struct {
	Name                             string
	Near, Stress, Fee, Target, Score float64
	Known                            bool
}

var broadWord = [][]float64{{-.87, -.82, .46, .87, -.86, .63, -.92, .79, .61, -.57, .97, -.35, -.94, .53, .79, -.51}}

func broadTruth(kind int, x, u, v, prev, scale, bias float64) float64 {
	y := 0.
	switch kind {
	case 0:
		y = .62 * u
	case 1:
		y = .62*x + .28*u - .13*v
	case 2:
		y = .19*x + .43*u + .28*v + .04
	case 3:
		y = .57*x + .27*u + .56*u*v
	case 4:
		y = .46*x + .33*u - .24*math.Abs(v)
	case 5:
		y = .53*x + .20*u + .52*u*v + .35*x*u + .12*math.Abs(v)
	case 6:
		y = .49*x + .23*u + .49*x*x - .34*v*v
	case 7:
		y = .52*x + .28*prev - .11*v + .025*u
	case 9:
		y = .56*math.Abs(u-v) + .21*x*x - .13
	case 10:
		y = .57*u/(1+.88*math.Abs(v)) + .19*x
	case 11:
		y = .36*x + .31*v
		if u*v < 0 {
			y = -.31*x + .21*u
		}
	case 12:
		y = .41*math.Abs(u+v) - .21*x + .24*v*v
	case 13:
		y = .36*x/(1+.62*math.Abs(u)) - .35*v
	case 14:
		y = .53*u - .28*v + .21*x*v
		if x > 0 {
			y += .22 * u * v
		}
	case 15:
		y = .33*math.Abs(x-v) - .40*u*v + .22*u
	case 16:
		y = .42*x/(1+.73*math.Abs(u-v)) + .27*u*v
	default:
		y = .48*x + .27*u - .13*v
		if prev > 0 {
			y += .24*v + .11*x*v
		} else {
			y -= .14 * u * v
		}
	}
	return math.Max(-.98, math.Min(.98, scale*y+bias))
}
func broadMake(seed int64, kind int) broadTask {
	rr := rand.New(rand.NewSource(seed))
	scale := .89 + .22*rr.Float64()
	bias := .05 * (rr.Float64() - .5)
	sym := func(q float64) float64 { return q * (2*rr.Float64() - 1) }
	makeP := func(n, n1, n2 int, limit float64) []broadPath {
		out := []broadPath{}
		for i := 0; i < n; i++ {
			s := sym(limit)
			z := broadPath{Initial: s}
			prev := 0.
			length := n1 + rr.Intn(n2-n1+1)
			if kind >= 9 {
				length = 1
			}
			for j := 0; j < length; j++ {
				u, v := sym(limit), sym(limit)
				z.Commands = append(z.Commands, broadStep{u, v})
				s = broadTruth(kind, s, u, v, prev, scale, bias)
				z.Truth = append(z.Truth, s)
				prev = u
			}
			out = append(out, z)
		}
		return out
	}
	return broadTask{seed, kind, makeP(18, 2, 5, .47), makeP(6, 2, 5, .50), makeP(8, 4, 7, .75), makeP(24, 4, 7, .75), .75 + .5*rr.Float64()}
}
func broadEnd(z broadPath) float64 { return z.Truth[len(z.Truth)-1] }
func broadDot(a, b []float64) float64 {
	out := 0.
	for i, x := range a {
		out += x * b[i]
	}
	return out
}

// A disposable generic fitter, used only to create candidate approaches.
func broadFit(x [][]float64, y []float64, ridge float64) []float64 {
	d := len(x[0])
	aug := make([][]float64, d)
	for i := 0; i < d; i++ {
		aug[i] = make([]float64, d+1)
		for n, row := range x {
			for j := 0; j < d; j++ {
				aug[i][j] += row[i] * row[j]
			}
			aug[i][d] += row[i] * y[n]
		}
		aug[i][i] += ridge
	}
	for i := 0; i < d; i++ {
		z := i
		for j := i + 1; j < d; j++ {
			if math.Abs(aug[j][i]) > math.Abs(aug[z][i]) {
				z = j
			}
		}
		aug[i], aug[z] = aug[z], aug[i]
		val := aug[i][i]
		for j := i; j <= d; j++ {
			aug[i][j] /= val
		}
		for j := 0; j < d; j++ {
			if j == i {
				continue
			}
			q := aug[j][i]
			for k := i; k <= d; k++ {
				aug[j][k] -= q * aug[i][k]
			}
		}
	}
	out := []float64{}
	for _, r := range aug {
		out = append(out, r[d])
	}
	return out
}
func broadBasis(x []float64, grow bool) []float64 {
	a := append([]float64{1}, x...)
	if grow {
		// Same grammar across families; no environment law or method label enters it.
		for i, u := range x {
			a = append(a, math.Abs(u))
			for j := i; j < len(x); j++ {
				a = append(a, u*x[j])
			}
		}
	}
	return a
}
func broadSummary(p broadPath) []float64 {
	u, v := 0., 0.
	for j, a := range p.Commands {
		w := math.Pow(.68, float64(len(p.Commands)-1-j))
		u += w * a.U
		v += w * a.V
	}
	a := p.Commands[len(p.Commands)-1]
	return []float64{1, p.Initial, a.U, a.V, u, v, float64(len(p.Commands)) / 8}
}
func broadBound(x float64) float64 { return math.Max(-1, math.Min(1, x)) }
func broadError(a func(broadPath) float64, rows []broadPath) float64 {
	e := 0.
	for _, p := range rows {
		e += math.Abs(a(p) - broadEnd(p))
	}
	return e / float64(len(rows))
}
func broadPrepare(t *testing.T, brain *BrainRuntime, q [][]float64, w broadTask) []broadCandidate {
	// Only Examples and probes are available to this planner; Future is never read here.
	directX := [][]float64{}
	directY := []float64{}
	for _, p := range w.Examples {
		directX = append(directX, broadSummary(p))
		directY = append(directY, broadEnd(p))
	}
	direct := broadFit(directX, directY, .003)
	rows, y := [][]float64{}, []float64{}
	for _, p := range w.Examples {
		x, prev := p.Initial, 0.
		for i, z := range p.Commands {
			rows = append(rows, []float64{x, z.U, z.V, prev})
			y = append(y, p.Truth[i])
			x, prev = p.Truth[i], z.U
		}
	}
	roll := func(grow bool) func(broadPath) float64 {
		x := [][]float64{}
		for _, r := range rows {
			x = append(x, broadBasis(r, grow))
		}
		fit := broadFit(x, y, .001)
		return func(p broadPath) float64 {
			x, prev := p.Initial, 0.
			for _, z := range p.Commands {
				x = broadBound(broadDot(broadBasis([]float64{x, z.U, z.V, prev}, grow), fit))
				prev = z.U
			}
			return x
		}
	}
	reuse := func(p broadPath) float64 {
		x, ok := routeRead(t, brain, routeInput(q, p.Commands[len(p.Commands)-1].U, 0))
		if !ok {
			t.Fatal("old native reader is missing")
		}
		return x
	}
	simple := func(p broadPath) float64 { return broadBound(broadDot(broadSummary(p), direct)) }
	analogy := func(p broadPath) float64 {
		a := broadSummary(p)
		best := math.Inf(1)
		which := 0
		for i, r := range directX {
			d := 0.
			for j, u := range r {
				d += (a[j] - u) * (a[j] - u)
			}
			if d < best {
				best, which = d, i
			}
		}
		return directY[which]
	}
	methods := []func(broadPath) float64{reuse, simple, roll(false), roll(true), analogy}
	names := []string{"reuse-native", "fit-direct", "imagine-linear", "compose-and-imagine", "analogy"}
	costs := []float64{0, .016, .027, .041, .019}
	out := []broadCandidate{}
	for i, a := range methods {
		out = append(out, broadCandidate{names[i], broadError(a, w.Near), broadError(a, w.Stress), costs[i] * w.Fee, a})
	}
	return out
}
func broadInput(a broadCandidate, stress bool) k.CompositionInput {
	near, hard := a.Near, a.Stress
	if !stress {
		hard = near
	}
	in := routeInput(broadWord, near, a.Fee)
	in.Sequence[0][2] = hard
	precision := .022
	in.RequiredPrecision = &precision
	return in
}
func broadData(t *testing.T, base *BrainRuntime, q [][]float64, seed int64, n int, split string) []k.NObservation {
	out := []k.NObservation{}
	for j := 0; j < n; j++ {
		w := broadMake(seed+int64(j*127), j%5)
		alts := broadPrepare(t, base, q, w)
		for i, a := range alts {
			future := broadError(a.Predict, w.Future) + a.Fee
			out = append(out, k.NObservation{Input: broadInput(a, true), Outcome: future, ObservedAt: s1Base, EpisodeID: fmt.Sprintf("broad-%s-%d-%d", split, w.ID, i)})
		}
	}
	return out
}
func broadBest(x []float64) int {
	z := 0
	for i, v := range x {
		if v < x[z]-1e-10 {
			z = i
		}
	}
	return z
}
func broadCases(t *testing.T, old, educated *BrainRuntime, q [][]float64, families []int, seed int64, n int) []map[string]any {
	out := []map[string]any{}
	for _, f := range families {
		for j := 0; j < n; j++ {
			w := broadMake(seed+int64(j*131+f*28009), f)
			alts := broadPrepare(t, old, q, w)
			rank, narrow, oldHard, raw, hide := []float64{}, []float64{}, []float64{}, []float64{}, []float64{}
			records := []broadRecord{}
			for _, a := range alts {
				val, known := routeRead(t, educated, broadInput(a, true))
				if !known {
					val = 1
				}
				h, _ := routeRead(t, educated, broadInput(a, false))
				x, _ := routeRead(t, old, routeInput(routeValueWords, a.Near, a.Fee))
				y, _ := routeRead(t, old, routeInput(routeValueWords, a.Stress, a.Fee))
				rank = append(rank, val)
				narrow = append(narrow, x)
				oldHard = append(oldHard, y)
				raw = append(raw, a.Stress+a.Fee)
				hide = append(hide, h)
				records = append(records, broadRecord{a.Name, a.Near, a.Stress, a.Fee, 0, val, known})
			}
			rr := rand.New(rand.NewSource(w.ID + 7133))
			per := append([]float64{}, rank...)
			rr.Shuffle(len(per), func(i, j int) { per[i], per[j] = per[j], per[i] })
			choice := map[string]int{"educated": broadBest(rank), "prior-near": broadBest(narrow), "prior-with-stress": broadBest(oldHard), "probe-heuristic": broadBest(raw), "masked-score": 0, "hidden-stress": broadBest(hide), "permuted-score": broadBest(per), "always-imagine": 2}
			// Actual future outcomes are measured after every arm has selected.
			for i, a := range alts {
				records[i].Target = broadError(a.Predict, w.Future) + a.Fee
			}
			out = append(out, map[string]any{"family": f, "episode": w.ID, "choices": choice, "candidates": records})
		}
	}
	return out
}

func TestBroadReasoningEducation(t *testing.T) {
	cp, wal, out := os.Getenv("HORIZON_BROAD_CP"), os.Getenv("HORIZON_BROAD_WAL"), os.Getenv("HORIZON_BROAD_WORK")
	if cp == "" || wal == "" || out == "" {
		t.Fatal("isolated artifacts required")
	}
	old := l1Load(t, cp)
	before := continuationBytes(t, old)
	if old.LastSequence() != 81118 {
		t.Fatal("unexpected parent")
	}
	c := htsResumeRequest{Corpus: os.Getenv("HORIZON_BROAD_CORPUS")}
	q := htsResumeLoad(t, c, "level", "dev0-normal", 0, 1)[0].Encoded.Words
	_, known := routeRead(t, old, routeInput(broadWord, 0, 0))
	if known {
		t.Fatal("target strategy reader already present")
	}
	j := filepath.Join(out, "working.wal")
	l1CurrCopy(t, wal, j)
	r, h := s1Open(t, cp, j)
	receipts := []map[string]any{}
	for i := 0; i < 10; i++ {
		id := fmt.Sprintf("broad-thinking-v1/%d", i)
		f := broadData(t, old, q, 71459000+int64(i*14981), 12, id+"-fit")
		ch := broadData(t, old, q, 77803000+int64(i*15779), 4, id+"-check")
		receipts = append(receipts, routeTeach(t, r, id, f, ch))
		s1Write(t, filepath.Join(out, "receipts.json"), receipts)
	}
	final := filepath.Join(out, "final.json")
	s1Check(t, r.Checkpoint(final))
	s1Check(t, h.Close())
	trained := l1Load(t, final)
	state := continuationBytes(t, trained)
	s1Write(t, filepath.Join(out, "seen.json"), broadCases(t, old, trained, q, []int{0, 1, 2, 3, 4}, 80815700, 14))
	s1Write(t, filepath.Join(out, "unseen.json"), broadCases(t, old, trained, q, []int{5, 6, 7, 8}, 89150000, 24))
	retain := map[string]float64{}
	for _, sub := range []string{"level", "ordering", "trend", "distance", "lag", "transfer_lag", "square"} {
		a := htsResumeLoad(t, c, sub, "dev0-normal", 0, 32)
		b := htsResumeLoad(t, c, sub, "dev1-shifted", 0, 32)
		row := append(a, b...)
		_, n := htsResumeMeasure(t, old, row, sub == "ordering")
		_, z := htsResumeMeasure(t, trained, row, sub == "ordering")
		v := 0.
		for i, x := range n {
			v = math.Max(v, math.Abs(x-z[i]))
		}
		retain[sub] = v
	}
	// Also check the prior second reader and trained branch selection.
	altDelta, polDelta := 0., 0.
	for i := 0; i < 64; i++ {
		xx := .76 * (float64(i) - 31.5) / 31.5
		a, b := routeReadPair(t, old, trained, routeInput(routeAltWords, xx, 0))
		altDelta = math.Max(altDelta, math.Abs(a-b))
		a, b = routeReadPair(t, old, trained, routeInput(routeValueWords, .006*float64(i), .01+.01*float64(i%5)))
		polDelta = math.Max(polDelta, math.Abs(a-b))
	}
	retain["level-second"] = altDelta
	retain["prior-route"] = polDelta
	if !bytes.Equal(continuationBytes(t, old), before) || !bytes.Equal(continuationBytes(t, trained), state) {
		t.Fatal("assessment mutated a stored model")
	}
	size, e := os.Stat(j)
	s1Check(t, e)
	rep := executionRecoveryReplay(t, cp, j, size.Size())
	if !bytes.Equal(state, continuationBytes(t, rep)) {
		t.Fatal("exact replay failed")
	}
	s1Write(t, filepath.Join(out, "verified.json"), map[string]any{"source": old.LastSequence(), "end": r.LastSequence(), "exact_replay": true, "retention": retain})
}
func routeReadPair(t *testing.T, a, b *BrainRuntime, in k.CompositionInput) (float64, float64) {
	x, ok := routeRead(t, a, in)
	y, yes := routeRead(t, b, in)
	if !ok || !yes {
		t.Fatal("lost old reader")
	}
	return x, y
}

func TestBroadStaticTransfer(t *testing.T) {
	p, out := os.Getenv("HORIZON_BROAD_CP"), os.Getenv("HORIZON_BROAD_WORK")
	if p == "" || out == "" {
		t.Fatal("explicit artifacts")
	}
	a, b := l1Load(t, p), l1Load(t, filepath.Join(out, "final.json"))
	snap := continuationBytes(t, b)
	corpus := htsResumeRequest{Corpus: os.Getenv("HORIZON_BROAD_CORPUS")}
	q := htsResumeLoad(t, corpus, "level", "dev0-normal", 0, 1)[0].Encoded.Words
	result := broadCases(t, a, b, q, []int{9, 10, 11}, 118200100, 24)
	if !bytes.Equal(snap, continuationBytes(t, b)) {
		t.Fatal("static transfer wrote training")
	}
	s1Write(t, filepath.Join(out, "static.json"), result)
}

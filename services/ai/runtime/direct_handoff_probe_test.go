//go:build horizon_direct_handoff

package runtime

import (
	"bufio"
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

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

var handNames = []string{"trend", "square", "lag", "level", "distance", "transfer_lag"}

type handFrame [4]float64

// The only data in the run request are one initial query and a numeric
// register. This detached pilot uses native learned continuation for lookup.
type handProbe struct {
	R      *BrainRuntime
	Signs  [3][]k.NodeID
	Max    int
	Shapes map[string]int
}
type handStep struct {
	Query      []k.NodeID
	Value      float64
	Confidence float64
	Returned   []k.NodeID
	Support    float64
	Rejected   string
}
type handRun struct {
	Steps    []handStep
	Complete bool
	Last     float64
}

func handInput(x handFrame) k.CompositionInput {
	tol := .09
	return k.CompositionInput{Scene: s1Scene(s1Base), RequiredPrecision: &tol, Sequence: [][]float64{
		{x[3], 0, 0, 0, 0, 0, 1}, {x[2], 0, 0, 0, 0, 0, 1}, {x[0], x[1], 0, 0, 0, 0, 1},
	}}
}
func handBin(x float64) int {
	if x < -.025 {
		return 0
	}
	if x > .025 {
		return 2
	}
	return 1
}
func handIDS(a, b []k.NodeID) bool {
	i, j := slices.Clone(a), slices.Clone(b)
	slices.Sort(i)
	slices.Sort(j)
	return slices.Equal(i, j)
}
func handKey(q []k.NodeID) string {
	sorted := slices.Clone(q)
	slices.Sort(sorted)
	return fmt.Sprint(sorted)
}

// Learned checkpoints keep a bounded global witness window; older input
// contracts are recovered from their authenticated numerical lesson journal.
// Only words for exact population lookup and frame counts are read here.
func handShapes(t *testing.T, r *BrainRuntime, journal string) map[string]int {
	file, e := os.Open(journal)
	s1Check(t, e)
	defer file.Close()
	s := bufio.NewScanner(file)
	s.Buffer(make([]byte, 65536), 32<<20)
	histogram := map[string]map[int]int{}
	for s.Scan() {
		if !bytes.Contains(s.Bytes(), []byte(`"type":"composition_exposure"`)) {
			continue
		}
		var record struct {
			Exposure *struct {
				Resolution *struct {
					Fit, Check []struct {
						Input struct{ Words, Sequence [][]float64 }
					}
				}
			} `json:"composition_exposure"`
		}
		s1Check(t, json.Unmarshal(s.Bytes(), &record))
		if record.Exposure == nil || record.Exposure.Resolution == nil {
			continue
		}
		for _, block := range [][]struct {
			Input struct{ Words, Sequence [][]float64 }
		}{record.Exposure.Resolution.Fit, record.Exposure.Resolution.Check} {
			for _, example := range block {
				if len(example.Input.Words) != 1 || len(example.Input.Sequence) == 0 {
					continue
				}
				id := r.brain.DirectHandoffQuery(example.Input.Words[0])
				if len(id) == 0 {
					continue
				}
				key := handKey(id)
				if histogram[key] == nil {
					histogram[key] = map[int]int{}
				}
				histogram[key][len(example.Input.Sequence)]++
			}
		}
	}
	s1Check(t, s.Err())
	out := map[string]int{}
	for q, h := range histogram {
		win, count := 0, 0
		for size, n := range h {
			if n > count || (n == count && size < win) {
				win, count = size, n
			}
		}
		out[q] = win
	}
	return out
}
func handValue(t *testing.T, r *BrainRuntime, query []k.NodeID, x handFrame, shapes map[string]int) (k.CompositionReadout, bool) {
	in := handInput(x)
	n, available := shapes[handKey(query)]
	if !available || n < 1 || n > len(in.Sequence) {
		return k.CompositionReadout{Status: "input-shape-unavailable"}, false
	}
	in.Sequence = in.Sequence[len(in.Sequence)-n:]
	out, err := r.brain.DirectHandoffRead(r.composition.Config, query, in, s1Base)
	s1Check(t, err)
	return out, out.NResolution != nil && len(out.NResolution.Units) > 0
}
func (p handProbe) run(t *testing.T, first []k.NodeID, x handFrame, mask string) handRun {
	q := slices.Clone(first)
	out := handRun{}
	for j := 0; j <= p.Max; j++ {
		v, trained := handValue(t, p.R, q, x, p.Shapes)
		s := handStep{Query: slices.Clone(q)}
		if !trained {
			s.Rejected = v.Status
			out.Steps = append(out.Steps, s)
			return out
		}
		s.Value = v.NResolution.Value
		if j == p.Max {
			out.Complete = true
			out.Last = s.Value
			out.Steps = append(out.Steps, s)
			return out
		}
		sign := handBin(s.Value)
		switch mask {
		case "zero-output":
			sign = 1
		case "flip-initial-output":
			if j == 0 {
				sign = 2 - sign
			}
		}
		// No tester options, target IDs, decoder dictionary, or oracle in this loop.
		seed := &k.ObservationTrace{Stimulus: [][]k.NodeID{p.Signs[sign]}, Context: [][]k.NodeID{q}}
		f := p.R.activation.PreviewLearnedPopulation(seed, s1Base)
		s.Returned = slices.Clone(f.NodeIDs)
		s.Confidence = f.Confidence
		s.Support = f.ContextSupport
		if len(f.NodeIDs) == 0 || f.Confidence <= ContinuationConfidenceGate {
			s.Rejected = "unknown-or-low-confidence"
			out.Steps = append(out.Steps, s)
			return out
		}
		out.Steps = append(out.Steps, s)
		q = s.Returned
		if mask != "no-data-payload" {
			x[0] = s.Value
		}
	}
	return out
}

// Only used during teaching and for independently scoring test output.
func handTruth(head int, x handFrame) float64 {
	a, b, p, q := x[0], x[1], x[2], x[3]
	v := 0.
	switch head {
	case 0:
		v = .56 * (a - p)
	case 1:
		v = .66*a*a - .22
	case 2:
		v = .44*p + .23*a - .18*q
	case 3:
		v = .62 * a
	case 4:
		v = .55*math.Abs(a-b) - .20
	case 5:
		v = .38*a - .27*p + .16*q
	}
	return math.Max(-1, math.Min(1, v))
}
func handNext(head, bin int, swapped bool) int {
	if bin == 1 {
		return -1
	}
	if head == 0 && swapped {
		bin = 2 - bin
	}
	if head == 0 {
		if bin == 2 {
			return 1
		}
		return 2
	}
	if head == 1 {
		if bin == 2 {
			return 4
		}
		return 3
	}
	if head == 2 {
		if bin == 2 {
			return 3
		}
		return 5
	}
	return -1
}
func handDraw(rr *rand.Rand, shift bool) handFrame {
	x := handFrame{}
	for i := range x {
		if shift {
			s := 1.
			if rr.Intn(2) == 0 {
				s = -1
			}
			x[i] = s * (.25 + .64*rr.Float64())
		} else {
			x[i] = 1.62*rr.Float64() - .81
		}
	}
	return x
}
func handIDs(t *testing.T, r *BrainRuntime, c htsResumeRequest) [][]k.NodeID {
	all := [][]k.NodeID{}
	for _, name := range handNames {
		row := htsResumeLoad(t, c, name, "dev0-normal", 0, 1)[0]
		v := r.brain.DirectHandoffQuery(row.Encoded.Words[0])
		if len(v) == 0 {
			t.Fatal("missing old network", name)
		}
		all = append(all, v)
	}
	return all
}
func handTeach(t *testing.T, p handProbe, q [][]k.NodeID, swap bool) map[string]int {
	t.Helper()
	receipts := map[string]int{}
	rr := rand.New(rand.NewSource(11853241))
	for round := 0; round < 12; round++ {
		for stage := 0; stage < 3; stage++ {
			for _, sign := range []int{0, 2} {
				var x handFrame
				ok := false
				for attempt := 0; attempt < 256; attempt++ {
					x = handDraw(rr, round%2 == 0)
					truth := handTruth(stage, x)
					if handBin(truth) != sign || math.Abs(truth) < .058 {
						continue
					}
					v, found := handValue(t, p.R, q[stage], x, p.Shapes)
					if found && handBin(v.NResolution.Value) == sign {
						ok = true
						break
					}
				}
				if !ok {
					t.Fatal("did not find condition", stage, sign)
				}
				next := handNext(stage, sign, swap)
				var id = fmt.Sprintf("handoff-%v-%d-%d-%d", swap, round, stage, sign)
				// A local observed pair. The complete chain, test inputs and outputs
				// are never experience. Grounded output code is based on the old head's
				// independently checked value; the observed next instrument supplies q.
				_, err := p.R.LearnExperience(learning.Experience{NeuralSequence: [][]k.NodeID{p.Signs[sign], q[next]}, NeuralContext: [][]k.NodeID{q[stage]}, Weight: .93, Confidence: .94, Source: "observed-local-numerical-pair", Modality: "numerical", ExperienceID: id, IndependenceGroup: id, EpisodeID: id, CausalGroup: "numeric-output-to-population", Reliability: .97}, s1Base)
				s1Check(t, err)
				receipts[fmt.Sprintf("%d/%d>%d", stage, sign, next)]++
			}
		}
	}
	return receipts
}
func handEdgeKeys(r *BrainRuntime) map[[2]k.NodeID]bool {
	m := map[[2]k.NodeID]bool{}
	for _, source := range r.brain.Registry.Nodes() {
		for target := range source.Synapses {
			m[[2]k.NodeID{source.ID, target}] = true
		}
	}
	return m
}
func handAblate(t *testing.T, before, r *BrainRuntime, patterns, edges bool) map[string]int {
	base := map[k.PatternID]bool{}
	for _, p := range before.brain.Patterns.All() {
		base[p.ID] = true
	}
	edgeSet := handEdgeKeys(before)
	report := map[string]int{}
	if patterns {
		for _, p := range r.brain.Patterns.All() {
			if !base[p.ID] {
				p.Weight = 0
				p.Confidence = 0
				p.Frequency = 0
				p.Evidence = nil
				report["temporal_patterns_neutralized"]++
			}
		}
	}
	if edges {
		for _, source := range r.brain.Registry.Nodes() {
			for target := range source.Synapses {
				if !edgeSet[[2]k.NodeID{source.ID, target}] {
					delete(source.Synapses, target)
					report["new_edges_removed"]++
				}
			}
		}
	}
	if len(report) == 0 {
		t.Fatal("no new route connections to ablate")
	}
	return report
}
func handCompare(t *testing.T, a, b *BrainRuntime, q [][]k.NodeID, c htsResumeRequest, shapes map[string]int) map[string]float64 {
	d := map[string]float64{}
	for j, name := range handNames {
		panel := append(htsResumeLoad(t, c, name, "dev0-normal", 0, 48), htsResumeLoad(t, c, name, "dev1-shifted", 0, 48)...)
		_, x := htsResumeMeasure(t, a, panel, false)
		_, y := htsResumeMeasure(t, b, panel, false)
		d[name] = 0.
		for i, v := range x {
			d[name] = math.Max(d[name], math.Abs(v-y[i]))
		}
		rr := rand.New(rand.NewSource(211901091 + int64(j)))
		for i := 0; i < 80; i++ {
			f := handDraw(rr, i%2 == 0)
			x, ok1 := handValue(t, a, q[j], f, shapes)
			y, ok2 := handValue(t, b, q[j], f, shapes)
			if !ok1 || !ok2 {
				t.Fatal("old numeric reader lost")
			}
			d[name+"-probe-format"] = math.Max(d[name+"-probe-format"], math.Abs(x.NResolution.Value-y.NResolution.Value))
		}
	}
	return d
}
func handDigest(t *testing.T, r *BrainRuntime) []byte {
	t.Helper()
	return continuationBytes(t, r)
}
func TestHorizonHandoffNoMenu(t *testing.T) {
	root, corp := os.Getenv("HORIZON_HANDOFF_ROOT"), os.Getenv("HORIZON_HANDOFF_CORPUS")
	if root == "" || corp == "" {
		t.Skip("source required")
	}
	path := func(s string) string { return filepath.Join(root, s) }
	src := path("wide/candidate-mixed-strategy.json")
	input := path("source.wal")
	c := htsResumeRequest{Corpus: corp}
	teacherClock := s1Base
	official := l1Load(t, src)
	if official.LastSequence() != 81138 {
		t.Fatal("source sequence")
	}
	prior := handDigest(t, official)
	q := handIDs(t, official, c)
	shapes := handShapes(t, official, input)
	headShape := map[string]int{}
	for j, m := range q {
		headShape[handNames[j]] = shapes[handKey(m)]
		if headShape[handNames[j]] == 0 {
			t.Fatal("missing observed historic input profile", handNames[j])
		}
	}
	t.Log("observed input layout", headShape)
	// Baseline: the original metric numerical read admits one explicit query;
	// calling it with only data is not equivalent to an internally discovered path.
	missing, e := official.ReadComposition(handInput(handFrame{.6, .2, -.2, .1}), teacherClock)
	missingStatus := missing.Status
	if e != nil {
		missingStatus = e.Error()
	}
	fixtureWal := path("out/fixture.wal")
	l1CurrCopy(t, input, fixtureWal)
	init, j := s1Open(t, src, fixtureWal)
	p := handProbe{R: init, Max: 2, Shapes: shapes}
	for sign := range p.Signs {
		coords := make([]float64, 53)
		coords[47+sign] = 1
		port, e := init.GroundVectorAt(k.NewNeuralVector(coords), teacherClock)
		s1Check(t, e)
		p.Signs[sign] = port.Population
	}
	basecp := path("out/fixture.json")
	s1Check(t, init.Checkpoint(basecp))
	s1Check(t, j.Close())
	base := l1Load(t, basecp)
	const handcases = 288
	// The source adapter itself is generic and does not know the destination.
	cp := path("out/learned.json")
	wc := path("out/learned.wal")
	l1CurrCopy(t, fixtureWal, wc)
	learn, h := s1Open(t, basecp, wc)
	p.R = learn
	lessons := handTeach(t, p, q, false)
	s1Check(t, learn.Checkpoint(cp))
	s1Check(t, h.Close())
	trained := l1Load(t, cp)
	t.Log("trained local links", trained.LastSequence(), lessons)
	permCP := path("out/swap.json")
	swapW := path("out/swap.wal")
	l1CurrCopy(t, fixtureWal, swapW)
	other, sh := s1Open(t, basecp, swapW)
	p.R = other
	handTeach(t, p, q, true)
	s1Check(t, other.Checkpoint(permCP))
	s1Check(t, sh.Close())
	swapped := l1Load(t, permCP)
	knocked := l1Load(t, cp)
	patOnly := l1Load(t, cp)
	interventions := handAblate(t, base, knocked, true, true)
	patAblate := handAblate(t, base, patOnly, true, false)
	// Original raw metric activation is an extra negative/control condition.
	rawFound := 0
	rawExposed := 0
	rows := []map[string]any{}
	rr := rand.New(rand.NewSource(124456822))
	for i := 0; i < handcases; i++ {
		x := handDraw(rr, i%2 == 1)
		y := x
		targets := []int{0}
		for n := 0; n < 2; n++ {
			part := handTruth(targets[len(targets)-1], y)
			j := handNext(targets[len(targets)-1], handBin(part), false)
			if j < 0 {
				break
			}
			y[0] = part
			targets = append(targets, j)
		}
		val := handTruth(targets[len(targets)-1], y)
		row := map[string]any{"episode": i, "shifted": i%2 == 1, "values": x, "oracle_heads": targets, "oracle_final": val}
		for _, run := range []struct {
			name string
			r    *BrainRuntime
			mask string
		}{{"before", base, ""}, {"trained", trained, ""}, {"patterns-off", patOnly, ""}, {"routes-off", knocked, ""}, {"zero-output", trained, "zero-output"}, {"flip-output", trained, "flip-initial-output"}, {"disconnected-value", trained, "no-data-payload"}, {"swapped-learning", swapped, ""}} {
			p.R = run.r
			row[run.name] = p.run(t, q[0], x, run.mask)
		}
		// Instrumentation only: can the standard runtime's raw feature outputs by
		// themselves predict a recognized numeric population without this bridge?
		if i < 64 {
			originalTemplate := htsResumeLoad(t, c, handNames[0], "dev0-normal", 0, 1)[0]
			in := handInput(x)
			in.Words = originalTemplate.Encoded.Words
			r, e := official.ReadComposition(in, teacherClock)
			s1Check(t, e)
			act, e := official.brain.CompositionActivation(r)
			s1Check(t, e)
			l := []k.NodeID{}
			for id, a := range act {
				if a > .60 {
					l = append(l, id)
				}
			}
			sort.Slice(l, func(i, j int) bool { return l[i] < l[j] })
			if len(l) > 64 {
				l = l[:64]
			}
			if len(l) > 0 {
				rawExposed++
				got := official.activation.PreviewLearnedPopulation(&k.ObservationTrace{Stimulus: [][]k.NodeID{l}}, teacherClock)
				for _, v := range q[1:] {
					if handIDS(got.NodeIDs, v) && got.Confidence > ContinuationConfidenceGate {
						rawFound++
						break
					}
				}
			}
		}
		rows = append(rows, row)
	}
	s1Write(t, path("out/trials.json"), rows)
	learnedCheck := handDigest(t, trained)
	for _, a := range []struct {
		cp, w string
		r     *BrainRuntime
	}{{src, fixtureWal, base}, {basecp, wc, trained}, {basecp, swapW, swapped}} {
		s, e := os.Stat(a.w)
		s1Check(t, e)
		d := executionRecoveryReplay(t, a.cp, a.w, s.Size())
		if !bytes.Equal(handDigest(t, d), handDigest(t, a.r)) {
			t.Fatal("handoff replay mismatch", a.w)
		}
	}
	if !bytes.Equal(prior, handDigest(t, official)) || !bytes.Equal(learnedCheck, handDigest(t, trained)) {
		t.Fatal("evaluation wrote source or learned brain")
	}
	s1Write(t, path("out/verified.json"), map[string]any{"source": official.LastSequence(), "fixture": base.LastSequence(), "learned": trained.LastSequence(), "countertrained": swapped.LastSequence(), "missing_query_status": missingStatus, "raw_probe_count": rawExposed, "raw_followup_count": rawFound, "lessons": lessons, "ablations": interventions, "pattern_ablation": patAblate, "replay_exact": true, "retention": handCompare(t, official, trained, q, c, shapes), "retention_with_routes_off": handCompare(t, official, knocked, q, c, shapes), "numeric_ids": q, "observed_shapes": headShape})
}

func TestHorizonHandoffFreshInputs(t *testing.T) {
	root, corp := os.Getenv("HORIZON_HANDOFF_ROOT"), os.Getenv("HORIZON_HANDOFF_CORPUS")
	if root == "" || corp == "" {
		t.Skip("source required")
	}
	path := func(x string) string { return filepath.Join(root, x) }
	orig := l1Load(t, path("wide/candidate-mixed-strategy.json"))
	r := l1Load(t, path("out/learned.json"))
	hold := r.brain.ProjectionPopulations
	p := handProbe{R: r, Max: 2, Shapes: handShapes(t, orig, path("source.wal"))}
	for _, g := range hold {
		if len(g.Prototype) != 53 {
			continue
		}
		for i := range p.Signs {
			if g.Prototype[47+i] != 1 {
				continue
			}
			only := 0
			for _, x := range g.Prototype {
				if x != 0 {
					only++
				}
			}
			if only != 1 {
				continue
			}
			for _, u := range g.Units {
				p.Signs[i] = append(p.Signs[i], u.NodeID)
			}
		}
	}
	if len(p.Signs[0]) == 0 || len(p.Signs[1]) == 0 || len(p.Signs[2]) == 0 {
		t.Fatal("missing port populations")
	}
	q := handIDs(t, orig, htsResumeRequest{Corpus: corp})
	start := handDigest(t, r)
	rr := rand.New(rand.NewSource(2615390791))
	rows := []map[string]any{}
	for i := 0; i < 192; i++ {
		group := i % 3
		x := handDraw(rr, group == 1)
		if group == 2 {
			// Held sensor distribution: period readings exhibit correlated change,
			// unlike both independent training distributions.
			x[2] = .69*x[0] + .18*x[2]
			x[3] = .57*x[2] + .24*x[3]
		}
		oracle := []int{0}
		y := x
		for j := 0; j < 2; j++ {
			k := oracle[len(oracle)-1]
			v := handTruth(k, y)
			n := handNext(k, handBin(v), false)
			if n < 0 {
				break
			}
			y[0] = v
			oracle = append(oracle, n)
		}
		row := map[string]any{"case": i, "group": group, "values": x, "oracle_heads": oracle, "oracle_final": handTruth(oracle[len(oracle)-1], y)}
		for _, m := range []string{"", "no-data-payload", "zero-output", "flip-initial-output"} {
			name := m
			if m == "" {
				name = "trained"
			}
			row[name] = p.run(t, q[0], x, m)
		}
		rows = append(rows, row)
	}
	if !bytes.Equal(start, handDigest(t, r)) {
		t.Fatal("fresh test mutated training checkpoint")
	}
	s1Write(t, path("out/fresh-trials.json"), rows)
}

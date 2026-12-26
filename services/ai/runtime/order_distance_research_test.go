//go:build horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

type odPair struct{ A, B float64 }
type odMeasure struct {
	X                  odPair
	O, D, WantO, WantD float64
}
type odResult struct {
	ReadO, ReadD, ActualO, ActualD, ErrorO, ErrorD, Cost, Loss float64
	OPresent, DPresent                                         bool
}
type odRecord struct {
	State                odMeasure
	Goal, Attempt, Index int
	Result, Taught       odResult
	Input                *k.ObservationTrace
	Outcome              []k.NodeID
	Full                 [][]k.NodeID
}
type odTrial struct {
	State            odMeasure
	Goal, Id, Choice int
	Assessment       *k.PredictionAssessment
	Correct          bool
	Consequences     []odPred
	Score            odResult
}
type odPred struct {
	Attempt    int
	Expected   float64
	Recalled   *float64
	Confidence float64
	Population []k.NodeID
}

func odStates(seed int64, count int) []odPair {
	rr := rand.New(rand.NewSource(seed))
	out := []odPair{}
	for i := 0; i < count; i++ {
		center := float64(rr.Intn(401)-200) / 1000
		close := float64(150+rr.Intn(100)) / 1000
		far := float64(375+rr.Intn(140)) / 1000
		out = append(out, odPair{center + close, center - close}, odPair{center - close, center + close}, odPair{center + far, center - far}, odPair{center - far, center + far})
	}
	return out
}
func odMeasureRead(t *testing.T, e thoughtEnv, r *BrainRuntime, states []odPair) []odMeasure {
	var out []odMeasure
	for _, p := range states {
		x := handFrame{p.A, p.B, 0, 0}
		a, d := thoughtReader(t, e, r, e.s.Q[6], x), thoughtReader(t, e, r, e.s.Q[4], x)
		wo := .5
		if p.A < p.B {
			wo = -.5
		}
		out = append(out, odMeasure{X: p, O: a, D: d, WantO: wo, WantD: .55*math.Abs(p.A-p.B) - .20})
	}
	return out
}
func odBaseline(t *testing.T, e thoughtEnv, r *BrainRuntime, states []odPair) bool {
	z := odMeasureRead(t, e, r, states)
	var eo, ed float64
	ro, rd := 0, 0
	for _, v := range z {
		eo += math.Pow(v.O-v.WantO, 2)
		ed += math.Pow(v.D-v.WantD, 2)
		if math.Signbit(v.O) == math.Signbit(v.WantO) {
			ro++
		}
		if math.Abs(v.D-v.WantD) <= .025 {
			rd++
		}
	}
	t.Logf("native baseline %d: order sign %d distance abs .025 %d; RMSE order %.6f distance %.6f", len(z), ro, rd, math.Sqrt(eo/float64(len(z))), math.Sqrt(ed/float64(len(z))))
	return ro*100 >= 85*len(z) && rd*100 >= 85*len(z)
}
func TestODBaseline(t *testing.T) {
	e := thoughtSetup(t)
	r := l1Load(t, filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json"))
	odBaseline(t, e, r, odStates(8372017, 32))
}

type odPort struct {
	Bits                        [16][2]k.NodeID
	Cue, Done                   []k.NodeID
	Demand                      [2][2][]k.NodeID
	Stop, Order, Distance, Both []k.NodeID
}

func odInit(t *testing.T, e thoughtEnv, r *BrainRuntime) odPort {
	p := odPort{Stop: e.s.Stop, Order: e.s.Q[6], Distance: e.s.Q[4]}
	p.Both = append(slices.Clone(p.Order), p.Distance...)
	one := func(index int) []k.NodeID {
		v := make([]float64, 103)
		v[index] = 1
		g, err := r.GroundVectorAt(k.NewNeuralVector(v), propTime(r))
		s1Check(t, err)
		if len(g.Population) != 4 || g.Existing {
			t.Fatalf("nonunique experiment sensor channel %d %+v", index, g)
		}
		return g.Population
	}
	for i := range p.Bits {
		for j := 0; j < 2; j++ {
			pop := one(2*i + j)
			p.Bits[i][j] = pop[len(pop)-1]
		}
	}
	seen := map[k.NodeID]bool{}
	for _, bits := range p.Bits {
		for _, id := range bits {
			if seen[id] {
				t.Fatal("non-injective ADC representation", id)
			}
			seen[id] = true
		}
	}
	p.Cue = one(32)
	p.Done = one(33)
	for i := range p.Demand {
		for j := 0; j < 2; j++ {
			p.Demand[i][j] = one(34 + i*2 + j)
		}
	}
	return p
}

// Physical sensor ADC: fixed 0.001 resolution, no task semantics, no target
// selection. A frame uses one evidence-bearing unit for each of 16 bit positions.
func (p odPort) encode(x float64) []k.NodeID {
	n := uint16(int16(math.Round(1000 * x)))
	a := make([]k.NodeID, 16)
	for i := range a {
		a[i] = p.Bits[i][(n>>i)&1]
	}
	return a
}
func (p odPort) decode(nodes []k.NodeID) (float64, bool) {
	if len(nodes) != 16 {
		return 0, false
	}
	var n uint16
	for i := range p.Bits {
		a, b := slices.Contains(nodes, p.Bits[i][0]), slices.Contains(nodes, p.Bits[i][1])
		if a == b {
			return 0, false
		}
		if b {
			n |= 1 << i
		}
	}
	return float64(int16(n)) / 1000, true
}
func (p odPort) effect(a int) []k.NodeID { return [][]k.NodeID{p.Stop, p.Order, p.Distance, p.Both}[a] }
func (p odPort) trace(v odMeasure, g int) *k.ObservationTrace {
	return &k.ObservationTrace{Stimulus: [][]k.NodeID{p.Cue}, Data: [][]k.NodeID{p.encode(v.X.A), p.encode(v.X.B), p.Demand[0][g&1], p.Demand[1][(g>>1)&1]}}
}

// Separate actual instrument: delivering wrong/missing direction or gap loses
// different physical channels. Raw values and measured error stay separate.
func odWorld(v odMeasure, g, a int) odResult {
	z := odResult{ActualO: v.WantO, ActualD: v.WantD, OPresent: a&1 == 1, DPresent: a&2 == 2}
	if z.OPresent {
		z.ReadO = v.O
		z.Cost += .045
	}
	if z.DPresent {
		z.ReadD = v.D
		z.Cost += .045
	}
	if g&1 == 1 {
		if !z.OPresent {
			z.ErrorO = .5
		} else {
			z.ErrorO = math.Abs(z.ReadO - z.ActualO)
		}
	}
	if g&2 == 2 {
		if !z.DPresent {
			z.ErrorD = .5
		} else {
			z.ErrorD = math.Abs(z.ReadD - z.ActualD)
		}
	}
	z.Loss = z.Cost + z.ErrorO + z.ErrorD
	return z
}
func boolToNumber(x bool) float64 {
	if x {
		return 1
	}
	return 0
}
func (p odPort) full(x *k.ObservationTrace, y odResult) [][]k.NodeID {
	return append(k.ClonePopulationFrames(x.Data), p.encode(y.ReadO), p.encode(y.ReadD), p.encode(y.ActualO), p.encode(y.ActualD), p.encode(y.ErrorO), p.encode(y.ErrorD), p.encode(y.Cost), p.encode(y.Loss), p.encode(boolToNumber(y.OPresent)), p.encode(boolToNumber(y.DPresent)))
}
func odLearn(t *testing.T, r *BrainRuntime, data [][]k.NodeID, seq [][]k.NodeID, id, group string) {
	_, err := r.LearnExperience(learning.Experience{NeuralSequence: seq, NeuralData: data, Source: "two-channel-instrument", Modality: "virtual-physical", Reliability: 1, ExperienceID: id, EpisodeID: group, IndependenceGroup: group, CausalGroup: group}, propTime(r))
	s1Check(t, err)
}
func odPolicy(t *testing.T, p odPort, e thoughtEnv, r *BrainRuntime, z []odMeasure) []odTrial {
	before, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	at := propTime(r).Add(time.Millisecond)
	var rows []odTrial
	for i, x := range z {
		for g := 0; g < 4; g++ {
			tr := p.trace(x, g)
			a := r.activation.PreviewLearnedPopulation(tr, at)
			rec := odTrial{Goal: g, Id: i, State: x, Choice: -1, Assessment: a}
			for h := 0; h < 4; h++ {
				if a.Confidence > ContinuationConfidenceGate && handIDS(a.NodeIDs, p.effect(h)) {
					rec.Choice = h
					// Read present known ports natively, in parallel from the same original
					// input if both have been emitted, no sequencing or reentry.
					y := x
					raw := handFrame{x.X.A, x.X.B, 0, 0}
					if h&1 != 0 {
						y.O = thoughtReader(t, e, r, p.Order, raw)
					}
					if h&2 != 0 {
						y.D = thoughtReader(t, e, r, p.Distance, raw)
					}
					rec.Score = odWorld(y, g, h)
					rec.Correct = (h == g && rec.Score.ErrorO <= .025 && rec.Score.ErrorD <= .025)
				}
				// Diagnostic prospecting after locking the decision, separate one-shot
				// queries with known action supplied; never a chooser or fallback.
				c := tr.Clone()
				c.Stimulus = append(c.Stimulus, p.effect(h))
				a2 := r.activation.PreviewLearnedPopulation(c, at)
				q := odPred{Attempt: h, Expected: odWorld(x, g, h).Loss, Confidence: a2.Confidence, Population: a2.NodeIDs}
				if n, ok := p.decode(a2.NodeIDs); ok {
					q.Recalled = &n
				}
				rec.Consequences = append(rec.Consequences, q)
			}
			rows = append(rows, rec)
		}
	}
	after, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	if !bytes.Equal(before, after) {
		t.Fatal("evaluation was not read-only")
	}
	return rows
}
func TestODComplete(t *testing.T) {
	e := thoughtSetup(t)
	src := filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json")
	root := os.Getenv("SINGLE_OUT")
	r := l1Load(t, src)
	fresh := odStates(8372017, 32)
	pass := odBaseline(t, e, r, fresh)
	ordinary := odStates(708922, 4)
	novel := odStates(941601, 8)
	fit := odMeasureRead(t, e, r, ordinary)
	held := odMeasureRead(t, e, r, novel)
	s1Write(t, filepath.Join(root, "baseline-readers.json"), odMeasureRead(t, e, r, fresh))
	p := odInit(t, e, r)
	s1Check(t, r.Checkpoint(filepath.Join(root, "grounded-source.json")))
	s1Write(t, filepath.Join(root, "ports.json"), p)
	s1Write(t, filepath.Join(root, "baseline-one-cycle.json"), odPolicy(t, p, e, r, held))
	t.Logf("precondition baseline pass on paired family: %v", pass)
	for _, arm := range []string{"complete", "broken-pair"} {
		if os.Getenv("OD_ARM") != "" && os.Getenv("OD_ARM") != arm {
			continue
		}
		r = l1Load(t, filepath.Join(root, "grounded-source.json"))
		var records []odRecord
		for i, x := range fit {
			for g := 0; g < 4; g++ {
				tr := p.trace(x, g)
				for r0 := 0; r0 < 4; r0++ {
					a := (r0 + i + g) % 4
					y := odWorld(x, g, a)
					taught := y
					if arm == "broken-pair" {
						taught = odWorld(x, g, a^3)
					}
					af := p.effect(a)
					om := p.encode(taught.Loss)
					full := p.full(tr, taught)
					for j, f := range full {
						if j == 2 || j == 3 {
							continue
						}
						if _, ok := p.decode(f); !ok {
							t.Fatal("ADC representation missing")
						}
					}
					id := fmt.Sprintf("od-%s-%d-%d-%d", arm, i, g, a)
					// Which attempted action occurred is never favored by frequency or
					// supplied as "correct". Shared precondition uses demand observations.
					odLearn(t, r, tr.Data[2:], [][]k.NodeID{p.Cue, af}, id+"-attempt", id)
					odLearn(t, r, tr.Data, [][]k.NodeID{p.Cue, af, om}, id+"-actual", id)
					// Record the whole before-after observation, including values, errors, and
					// cost, as canonical neural pattern data, not as a tester-only register.
					odLearn(t, r, full, [][]k.NodeID{p.Cue, af, om, p.Done}, id+"-provenance", id)
					records = append(records, odRecord{State: x, Goal: g, Index: i, Attempt: a, Result: y, Taught: taught, Input: tr, Outcome: om, Full: full})
				}
			}
		}
		if !pass {
			t.Log("did not promote: prior-reader precondition failed")
		}
		s1Write(t, filepath.Join(root, arm+"-education.json"), records)
		s1Check(t, r.Checkpoint(filepath.Join(root, arm+".json")))
		canonical, err := r.brain.CanonicalJSON()
		s1Check(t, err)
		t.Logf("%s: episodes=%d sequence=%d shape=%v canonical SHA=%x", arm, len(records), r.LastSequence(), propSize(r), sha256.Sum256(canonical))
		s1Write(t, filepath.Join(root, arm+"-seen.json"), odPolicy(t, p, e, r, fit))
		s1Write(t, filepath.Join(root, arm+"-new.json"), odPolicy(t, p, e, r, held))
	}
}

func TestODPriorNumericalReadouts(t *testing.T) {
	e := thoughtSetup(t)
	before := l1Load(t, filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json"))
	after := l1Load(t, filepath.Join(os.Getenv("SINGLE_OUT"), "complete.json"))
	rng := rand.New(rand.NewSource(770588214))
	var rows []map[string]any
	for i := 0; i < 64; i++ {
		x := handDraw(rng, i%2 == 1)
		for j, group := range e.s.Q {
			a, oka := longMeasured(t, e.s, before, group, x, e.z)
			b, okb := longMeasured(t, e.s, after, group, x, e.z)
			v, w := 0., 0.
			if oka {
				v = a.NResolution.Value
			}
			if okb {
				w = b.NResolution.Value
			}
			rows = append(rows, map[string]any{"probe": i, "reader": j, "oldSupported": oka, "newSupported": okb, "old": v, "new": w})
		}
	}
	s1Write(t, filepath.Join(os.Getenv("SINGLE_OUT"), "prior-numeric-retention.json"), rows)
	n, d := 0, 0.
	for _, r := range rows {
		if r["oldSupported"] == r["newSupported"] && r["old"] == r["new"] {
			n++
		}
		d = math.Max(d, math.Abs(r["old"].(float64)-r["new"].(float64)))
	}
	t.Logf("historical eight numeric readers exact=%d/%d max_abs_drift=%g", n, len(rows), d)
}

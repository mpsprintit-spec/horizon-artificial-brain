//go:build horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

var cwNames = []string{"air", "panas", "beban", "persediaan", "jarak", "urutan", "pegas", "konveyor"}

type cwWorld struct {
	Family, Mask, Polarity int
	Pair                   odMeasure
	Initial, Goal          float64
}
type cwState struct{ State, Flow, Loss float64 }
type cwResult struct {
	Act                            int
	Control, Opening, ReadO, ReadD float64
	OP, DP                         bool
	Steps                          [3]cwState
	Within                         bool
}

func cwClip(x, a, b float64) float64 { return math.Min(b, math.Max(a, x)) }
func cwWorlds(t *testing.T, e thoughtEnv, r *BrainRuntime, start, n int, seed int64) []cwWorld {
	m := odMeasureRead(t, e, r, odStates(seed, n))
	var worlds []cwWorld
	for f := start; f < n+start; f++ {
		for i := 0; i < 4; i++ {
			q := m[(f-start)*4+i]
			for g := 0; g < 4; g++ {
				init := []float64{.25, .31, .40, .20, .35, .1, .38, .29}[f] + .01*float64(i)
				sign := .5
				if i%2 == 1 {
					sign = -.5
				}
				w := cwWorld{f, g, i, q, init, 0}
				// The desired physical state is the specification of each world:
				// balance, set-point, reserve etc. Compute an ideal trajectory with
				// reference measurements, not with Horizon's learned estimates.
				a := cwDynamics(w, sign, math.Abs(q.X.A-q.X.B))
				w.Goal = a[2].State
				worlds = append(worlds, w)
			}
		}
	}
	return worlds
}
func cwDynamics(w cwWorld, direction, opening float64) [3]cwState {
	x := w.Initial
	gap := math.Abs(w.Pair.X.A - w.Pair.X.B)
	var all [3]cwState
	for i := 0; i < 3; i++ {
		var f, h float64
		switch w.Family {
		case 0: // resistive gravity flow, pressure drop reduces the flow
			f = direction * opening * math.Sqrt(math.Max(.04, gap-.14*math.Abs(x-w.Initial))) * .16
			h = .007 * opening * opening
		case 1: // exchange proportional to thermal gradient, ambient loss
			f = direction * opening * (gap - .42*math.Abs(x-w.Initial)) * .21
			h = .057 * (x - .19)
		case 2: // torque under a counterweight, sticking friction
			f = math.Copysign(math.Max(0, math.Abs(direction*opening)*.32-.016), direction)
			h = .034 * (x - w.Initial)
		case 3: // refill/withdraw inventory, discrete demand, capacity spill
			f = direction * opening * .24
			h = []float64{.015, .032, .011}[i]
		case 4: // separation under inertia-free incremental motion
			f = direction * math.Min(opening*.19, math.Max(.02, gap-.9*math.Abs(x-w.Initial)))
			h = 0
		case 5: // event sequence, no effect until a gate opens on tick 2
			if i > 0 {
				f = direction * opening * .41 * float64(i) / 2
			}
			if i == 0 {
				h = .015
			}
		case 6: // held-out spring: a restoring term and inertial accumulation
			v := 0.
			if i > 0 {
				v = all[i-1].Flow
			}
			f = .33*v + direction*opening*.19 - .11*(x-w.Initial)
			h = .004
		case 7: // held-out conveyor: propagation delay plus bounded delivery
			if i > 0 {
				f = direction * math.Min(opening, .84) * .27
			}
			h = .018 * math.Abs(direction)
		}
		y := x + f - h
		// Preserve the actual spill separately from the achieved physical state.
		y0 := cwClip(y, 0, 1)
		all[i] = cwState{y0, f, h + math.Abs(y-y0)}
		x = y0
	}
	return all
}
func cwExecute(w cwWorld, a int) cwResult {
	r := cwResult{Act: a, OP: a&1 != 0, DP: a&2 != 0}
	d := .5
	if w.Pair.X.A < w.Pair.X.B {
		d = -.5
	}
	// Exogenous hardware features. The first circuit can sense direction
	// mechanically (else fixed positive); the second can meter its own gap
	// (else has a fixed opening). Neither is a Brain routing instruction.
	r.Control = .5
	if w.Mask&1 == 0 {
		r.Control = d
	}
	r.Opening = .24
	if w.Mask&2 == 0 {
		r.Opening = math.Abs(w.Pair.X.A - w.Pair.X.B)
	}
	if r.OP {
		r.ReadO = w.Pair.O
		if a == 5 {
			r.ReadO = -r.ReadO
		} // misconnected actuator leads
		// Readout sign determines actuator direction only; amplitude tied to the
		// fixed world apparatus, never compared with a label in the Brain.
		r.Control = math.Copysign(math.Abs(d), r.ReadO)
	}
	if r.DP {
		r.ReadD = w.Pair.D
		if a == 6 {
			r.ReadD = -r.ReadD
		} // wrong meter calibration
		r.Opening = cwClip((r.ReadD+.20)/.55, 0, 1.4)
	}
	// Physical actuator semantics: use only the measured command (or the
	// hardware defaults); output here is the world, not a network selection.
	r.Steps = cwDynamics(w, r.Control, r.Opening)
	r.Within = math.Abs(r.Steps[2].State-w.Goal) <= .035
	return r
}

type cwPort struct {
	odPort
	Attempt                 [6][]k.NodeID
	Local                   [8][]k.NodeID
	Direction, Extent, Loss [3][]k.NodeID
}

func cwInit(t *testing.T, e thoughtEnv, r *BrainRuntime) cwPort {
	c := cwPort{odPort: odInit(t, e, r)}
	c.Attempt = [6][]k.NodeID{c.Stop, c.Order, c.Distance, c.Both, nil, nil}
	used := map[k.NodeID]bool{}
	g := func(i int) []k.NodeID {
		v := make([]float64, 103)
		v[i] = 1
		z, err := r.GroundVectorAt(k.NewNeuralVector(v), propTime(r))
		s1Check(t, err)
		if z.Existing || len(z.Population) != 4 {
			t.Fatalf("channel %d was not unique", i)
		}
		id := z.Population[3]
		if used[id] {
			t.Fatal("duplicate carrier", id)
		}
		used[id] = true
		// Single distinguished carrier from native grounded population so sensor
		// identities did not all share the same learned association anchor.
		return []k.NodeID{id}
	}
	c.Attempt[4] = g(38)
	c.Attempt[5] = g(39)
	for i := 0; i < 8; i++ {
		c.Local[i] = g(40 + i)
	}
	for i := 0; i < 3; i++ {
		c.Direction[i] = g(48 + i)
		c.Extent[i] = g(51 + i)
		c.Loss[i] = g(54 + i)
	}
	return c
}
func (p cwPort) shared(w cwWorld) *k.ObservationTrace {
	return &k.ObservationTrace{Stimulus: [][]k.NodeID{p.Cue}, Data: [][]k.NodeID{p.Demand[0][w.Mask&1], p.Demand[1][w.Mask>>1]}}
}
func (p cwPort) localized(w cwWorld) *k.ObservationTrace {
	z := p.shared(w)
	z.Context = [][]k.NodeID{p.Local[w.Family]}
	return z
}
func (p cwPort) measured(w cwWorld, tr *k.ObservationTrace) *k.ObservationTrace {
	z := tr.Clone()
	z.Data = append([][]k.NodeID{p.encode(w.Pair.X.A), p.encode(w.Pair.X.B), p.encode(w.Initial), p.encode(w.Goal)}, z.Data...)
	return z
}
func (p cwPort) raw(w cwWorld, a cwResult) [][]k.NodeID {
	z := [][]k.NodeID{p.Local[w.Family], p.Demand[0][w.Mask&1], p.Demand[1][w.Mask>>1]}
	for _, v := range []float64{w.Pair.X.A, w.Pair.X.B, w.Initial, w.Goal, a.ReadO, a.ReadD, boolToNumber(a.OP), boolToNumber(a.DP), a.Control, a.Opening} {
		z = append(z, p.encode(v))
	}
	for _, s := range a.Steps {
		z = append(z, p.encode(s.State), p.encode(s.Flow), p.encode(s.Loss))
	}
	return z
}

// Quantized physical sensors, not classes of utility, correct routes, or answers.
// Components preserve the sign of net travel, the displacement band and losses.
func (p cwPort) effectOf(w cwWorld, z cwResult) []k.NodeID {
	d := z.Steps[2].State - w.Initial
	i := 1
	if d < -.012 {
		i = 0
	}
	if d > .012 {
		i = 2
	}
	j := 0
	if math.Abs(d) >= .05 {
		j = 1
	}
	if math.Abs(d) >= .16 {
		j = 2
	}
	lost := z.Steps[0].Loss + z.Steps[1].Loss + z.Steps[2].Loss
	h := 0
	if lost >= .018 {
		h = 1
	}
	if lost >= .05 {
		h = 2
	}
	return []k.NodeID{p.Direction[i][0], p.Extent[j][0], p.Loss[h][0]}
}
func cwLearn(t *testing.T, r *BrainRuntime, tr *k.ObservationTrace, seq [][]k.NodeID, id, episode string) {
	_, err := r.LearnExperience(learning.Experience{NeuralSequence: seq, NeuralData: tr.Data, NeuralContext: tr.Context, Source: "apparatus-observation", Modality: "virtual-physical", Reliability: 1, ExperienceID: id, EpisodeID: episode, CausalGroup: episode, IndependenceGroup: episode}, propTime(r))
	s1Check(t, err)
}

type cwEvidence struct {
	World                cwWorld
	Attempt              int
	Actual, Taught       cwResult
	Episode              string
	Raw                  [][]k.NodeID
	Cue, Action, Outcome []k.NodeID
}
type cwQuery struct {
	World    cwWorld
	Mode     string
	Choice   int
	Native   *k.PredictionAssessment
	Cases    []cwCase
	MinReads int
	Correct  bool
}
type cwCase struct {
	Attempt             int
	Actual              cwResult
	Error               float64
	Physical, Predicted []k.NodeID
	Confidence          float64
	Components          int
}

func cwTest(t *testing.T, r *BrainRuntime, p cwPort, worlds []cwWorld) []cwQuery {
	before, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	at := propTime(r).Add(time.Millisecond)
	var outs []cwQuery
	for _, w := range worlds {
		modes := []string{"physical-input"}
		// Matched removal of the source ID is a diagnostic for held-out worlds;
		// it does not choose or supply a target. Baseline needs no duplicate.
		if w.Family >= 6 && os.Getenv("CW_NO_ABLATION") == "" {
			modes = append(modes, "without-source")
		}
		for _, mode := range modes {
			tr := p.localized(w)
			if mode == "without-source" {
				tr = p.shared(w)
			}
			// Same sensor order for all families. No knowledge target is supplied.
			tr = p.measured(w, tr)
			// Lock this output before scoring or running instructed-action probes.
			a := r.activation.PreviewLearnedPopulation(tr, at)
			o := cwQuery{World: w, Mode: mode, Choice: -1, Native: a, MinReads: 99}
			for i := 0; i < 4; i++ {
				if a.Confidence > ContinuationConfidenceGate && handIDS(a.NodeIDs, p.Attempt[i]) {
					o.Choice = i
				}
				z := cwExecute(w, i)
				n := int(boolToNumber(z.OP)) + int(boolToNumber(z.DP))
				if z.Within && n < o.MinReads {
					o.MinReads = n
				}
				c := cwCase{Attempt: i, Actual: z, Error: math.Abs(z.Steps[2].State - w.Goal), Physical: p.effectOf(w, z)}
				probe := tr.Clone()
				probe.Stimulus = append(probe.Stimulus, p.Attempt[i])
				a2 := r.activation.PreviewLearnedPopulation(probe, at)
				c.Predicted = a2.NodeIDs
				c.Confidence = a2.Confidence
				for _, id := range c.Physical {
					if slices.Contains(c.Predicted, id) {
						c.Components++
					}
				}
				o.Cases = append(o.Cases, c)
			}
			if o.Choice >= 0 {
				x := o.Cases[o.Choice].Actual
				o.Correct = x.Within && int(boolToNumber(x.OP)+boolToNumber(x.DP)) == o.MinReads
			}
			outs = append(outs, o)
		}
	}
	after, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	if !bytes.Equal(before, after) {
		t.Fatal("test mutated Brain")
	}
	return outs
}
func TestODWorlds(t *testing.T) {
	e := thoughtSetup(t)
	src := filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json")
	root := os.Getenv("SINGLE_OUT")
	original, err := os.ReadFile(src)
	s1Check(t, err)
	if fmt.Sprintf("%x", sha256.Sum256(original)) != "acfdb8eaa2829a39c56a13402f1db050caa9d25b815a6f683a73f53a4d6cd08a" {
		t.Fatal("invalid authentic parent")
	}
	r := l1Load(t, src)
	fit := cwWorlds(t, e, r, 0, 6, 8345)
	t.Log("fit worlds measured", len(fit))
	fresh := cwWorlds(t, e, r, 0, 6, 73338)
	unseen := cwWorlds(t, e, r, 6, 2, 81678)
	p := cwInit(t, e, r)
	s1Check(t, r.Checkpoint(filepath.Join(root, "grounded.json")))
	s1Write(t, filepath.Join(root, "ports.json"), p)
	// Save baseline after the factual checkpoint is available for parallel read-only
	// retention, using a separate untouched copy of the same grounded parent.
	for _, arm := range []string{"factual", "shuffled"} {
		r = l1Load(t, filepath.Join(root, "grounded.json"))
		var rows []cwEvidence
		for i, w := range fit {
			if i%16 == 0 {
				t.Logf("%s teaching apparatus %s", arm, cwNames[w.Family])
			}
			for j := 0; j < 6; j++ {
				a := (j + i) % 6
				act := []int{0, 1, 2, 3, 5, 6}[a]
				y := cwExecute(w, act)
				taught := y
				if arm == "shuffled" {
					ta := (a + 3) % 6
					taught = cwExecute(w, []int{0, 1, 2, 3, 5, 6}[ta])
				}
				id := fmt.Sprintf("world-%s-%03d-%d", arm, i, a)
				outcome := p.effectOf(w, taught)
				tr := p.localized(w)
				af := p.Attempt[a]
				raw := p.raw(w, taught)
				// Learning safeguards: no outcome decides frequency, no score enters
				// observations, and the outcome is always subsequent to executed trials.
				cwLearn(t, r, tr, [][]k.NodeID{p.Cue, af}, id+"-tried", id)
				cwLearn(t, r, tr, [][]k.NodeID{p.Cue, af, outcome}, id+"-local", id)
				cwLearn(t, r, p.shared(w), [][]k.NodeID{p.Cue, af, outcome}, id+"-shared", id)
				cwLearn(t, r, p.measured(w, tr), [][]k.NodeID{p.Cue, af, outcome}, id+"-measured", id)
				z := tr.Clone()
				z.Data = raw
				cwLearn(t, r, z, [][]k.NodeID{p.Cue, af, outcome, p.Done}, id+"-raw", id)
				rows = append(rows, cwEvidence{w, a, y, taught, id, raw, p.Cue, af, outcome})
			}
		}
		s1Check(t, r.Checkpoint(filepath.Join(root, arm+".json")))
		canonical, err := r.brain.CanonicalJSON()
		s1Check(t, err)
		t.Logf("%s: episodes=%d sequence=%d shape=%v canonical SHA=%x", arm, len(rows), r.LastSequence(), propSize(r), sha256.Sum256(canonical))
		s1Write(t, filepath.Join(root, arm+"-evidence.json"), rows)
		s1Write(t, filepath.Join(root, arm+"-seen.json"), cwTest(t, r, p, fit))
		s1Write(t, filepath.Join(root, arm+"-fresh.json"), cwTest(t, r, p, fresh))
		s1Write(t, filepath.Join(root, arm+"-unseen.json"), cwTest(t, r, p, unseen))
	}
	r = l1Load(t, filepath.Join(root, "grounded.json"))
	s1Write(t, filepath.Join(root, "baseline.json"), cwTest(t, r, p, append(slices.Clone(fresh), unseen...)))

}

func TestODWorldsInputs(t *testing.T) {
	root := os.Getenv("SINGLE_OUT")
	r := l1Load(t, filepath.Join(root, "factual.json"))
	var rows []cwEvidence
	var p cwPort
	c := func(n string, v any) {
		b, err := os.ReadFile(filepath.Join(root, n+".json"))
		s1Check(t, err)
		s1Check(t, json.Unmarshal(b, v))
	}
	c("factual-evidence", &rows)
	c("ports", &p)
	before, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	out := []map[string]any{}
	// Full factorial ablation of input groups, two contrasting numerical states
	// per phenomenon and two contrasting actions, on seen episodes only.
	for _, q := range rows {
		if q.World.Polarity != 0 && q.World.Polarity != 3 || q.World.Mask != 3 || q.Attempt != 0 && q.Attempt != 3 {
			continue
		}
		for _, cut := range []string{"none", "measurement", "goal", "source", "apparatus"} {
			tr := p.measured(q.World, p.localized(q.World))
			switch cut {
			case "measurement":
				tr.Data = tr.Data[2:]
			case "goal":
				tr.Data = append(slices.Clone(tr.Data[:3]), tr.Data[4:]...)
			case "source":
				tr.Context = nil
			case "apparatus":
				tr.Data = tr.Data[:4]
			}
			tr.Stimulus = append(tr.Stimulus, q.Action)
			a := r.activation.PreviewLearnedPopulation(tr, propTime(r).Add(time.Millisecond))
			out = append(out, map[string]any{"world": q.World, "probe": cut, "assessment": a, "exact": handIDS(a.NodeIDs, q.Outcome), "attempt": q.Attempt})
		}
	}
	after, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	if !bytes.Equal(before, after) {
		t.Fatal("diagnostic mutated Brain")
	}
	s1Write(t, filepath.Join(root, "sensor-ablation.json"), out)
}

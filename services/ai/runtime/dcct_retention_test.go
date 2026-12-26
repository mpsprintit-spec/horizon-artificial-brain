//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestDCAERetention(t *testing.T) {
	cp, root := os.Getenv("DC_CHECK"), os.Getenv("DC_FIX")
	if cp == "" {
		t.Skip("requires DC_CHECK")
	}
	pop := s1Pop(t, root)
	ad := e1Retention(t, cp, pop)
	e := e1Measure(t, cp, pop)
	s1Write(t, filepath.Join(os.Getenv("DC_OUT"), "ae.json"), map[string]any{"ad": ad, "e1": e})
	t.Logf("E1 accuracy %.9f regret %.9f", e.Accuracy, e.Regret)
}

type dcSingle struct {
	Panel string
	ID    int
	Case  thoughtCase
	Trace *k.ObservationTrace
}
type dcAnswer struct {
	Panel      string
	ID         int
	Population []k.NodeID
	Confidence float64
	Value      *float64
	Meter      float64
	Correct    bool
}

func dcHistoricalSpec(t *testing.T, r *BrainRuntime, root string) longSpec {
	var meta struct {
		Numbers [][]k.NodeID
		Signs   [3][]k.NodeID `json:"sign_ports"`
		Stop    []k.NodeID
	}
	s1Read(t, filepath.Join(root, "metadata.json"), &meta)
	path := filepath.Join(root, "source-81138.wal")
	data, err := os.ReadFile(path)
	s1Check(t, err)
	if s1Digest(data) != "00e8355939bb3de2f63f9f78f6e0a0683bcdf88e350730282ea5386da00ef16a" {
		t.Fatal("unverified sensor contract")
	}
	s := longSpec{Root: root, Q: meta.Numbers, P: meta.Signs, Stop: meta.Stop, Shapes: handShapes(t, r, path)}
	if len(s.Q) != 8 {
		t.Fatal("wrong reader inventory")
	}
	for _, q := range s.Q {
		n := s.Shapes[handKey(q)]
		if n < 1 || n > 3 {
			t.Fatal("missing sensor shape", q)
		}
	}
	return s
}

func dcPathsEqual(s longSpec, result integratedResult, path [][]int) bool {
	if len(result.Stages) != len(path) {
		return false
	}
	for i, stage := range result.Stages {
		var expected [][]k.NodeID
		for _, id := range path[i] {
			expected = append(expected, s.Q[id])
		}
		if !handIDS(longUnion(stage.Actual...), longUnion(expected...)) {
			return false
		}
	}
	return true
}

func TestDCHistorical(t *testing.T) {
	cp, root, out := os.Getenv("DC_CHECK"), os.Getenv("DC_FIX"), os.Getenv("DC_OUT")
	if cp == "" {
		t.Skip("requires DC_CHECK")
	}
	r := l1Load(t, cp)
	dcHistoricalLoaded(t, r, root, out)
}
func dcHistoricalLoaded(t *testing.T, r *BrainRuntime, root, out string) {
	s := dcHistoricalSpec(t, r, root)
	z := longZeroMask(t, s, r)
	before, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	stamp := k.NativeDigest([]any{r.activation.SnapshotState(), r.evidence.Snapshot(), r.LastSequence()})
	rng := rand.New(rand.NewSource(770588214))
	var readings []map[string]any
	for i := 0; i < 64; i++ {
		x := handDraw(rng, i%2 == 1)
		for j, q := range s.Q {
			res, ok := longMeasured(t, s, r, q, x, z)
			v := 0.
			if ok {
				v = res.NResolution.Value
			}
			readings = append(readings, map[string]any{"probe": i, "reader": j, "supported": ok, "value": v, "truth": longTruth(j, x)})
		}
	}
	s1Write(t, filepath.Join(out, "readers.json"), readings)
	var cases []dcSingle
	s1Read(t, filepath.Join(root, "first-output.json"), &cases)
	var answers []dcAnswer
	at := propTime(r).Add(100 * time.Millisecond)
	for _, c := range cases {
		// Only the stored neural input crosses the selection boundary.
		p := r.activation.PreviewLearnedPopulation(c.Trace, at)
		row := dcMeter(t, r, s, z, c, p)
		answers = append(answers, row)
	}
	s1Write(t, filepath.Join(out, "one-cycle.json"), answers)
	var private [3][]k.NodeID
	for j := range private {
		for _, g := range r.brain.ProjectionPopulations {
			if len(g.Prototype) != 57 || g.Prototype[54+j] != 1 {
				continue
			}
			count := 0
			for _, v := range g.Prototype {
				if v != 0 {
					count++
				}
			}
			if count == 1 {
				for _, u := range g.Units {
					private[j] = append(private[j], u.NodeID)
				}
			}
		}
		if len(private[j]) != 4 {
			t.Fatal("missing private historical signs")
		}
	}
	goals := [][]k.NodeID{longGroundLookup(t, r, 51), longGroundLookup(t, r, 52)}
	rng = rand.New(rand.NewSource(823909853))
	var results []map[string]any
	stopped, paths, values := 0, 0, 0
	for i := 0; i < 216; i++ {
		x := handDraw(rng, i%3 == 1)
		if i%3 == 2 {
			x[2] = .63*x[0] + .2*x[2]
			x[3] = .51*x[2] + .22*x[3]
		}
		for g, goal := range goals {
			result := integratedRun(t, s, r, s.Q[4], x, integratedOptions{Goal: goal, Drop: -1, Cap: 14, Zeros: z, PrivateSigns: private})
			path, _, end := integratedOracle(x, g)
			right := dcPathsEqual(s, result, path)
			if right {
				paths++
			}
			if result.Why == "learned-stop" {
				stopped++
				if math.Abs(result.Last-end) <= .025 {
					values++
				}
			}
			results = append(results, map[string]any{"case": i, "goal": g, "path": path, "target": end, "matchingRoute": right, "result": result})
		}
	}
	s1Write(t, filepath.Join(out, "integrated.json"), results)
	after, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	if !bytes.Equal(before, after) || stamp != k.NativeDigest([]any{r.activation.SnapshotState(), r.evidence.Snapshot(), r.LastSequence()}) {
		t.Fatal("read-only panel changed state")
	}
	t.Log(fmt.Sprintf("seq=%d readers=%d one-cycle=%d STOP=%d paths=%d final=%d of %d", r.LastSequence(), len(readings), len(answers), stopped, paths, values, len(results)))
}

func dcMeter(t *testing.T, r *BrainRuntime, s longSpec, z map[string][][]bool, c dcSingle, p *k.PredictionAssessment) dcAnswer {
	row := dcAnswer{Panel: c.Panel, ID: c.ID, Confidence: p.Confidence, Population: p.NodeIDs}
	if p.Confidence > ContinuationConfidenceGate {
		if handIDS(p.NodeIDs, s.Stop) {
			v := c.Case.ObservedFirst
			row.Value = &v
		} else if groups := r.brain.HandoffGroupFromForecast(p.NodeIDs); len(groups) == 1 {
			if q, ok := longMeasured(t, s, r, groups[0], c.Case.Initial.X, z); ok {
				v := q.NResolution.Value
				row.Value = &v
			}
		}
	}
	row.Meter = c.Case.MeterTruth
	row.Correct = row.Value != nil && math.Abs(*row.Value-row.Meter) <= .025
	return row
}

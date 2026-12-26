//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
	"math"
	"os"
	"path/filepath"

	"slices"
	"testing"
	"time"
)

func TestReconstructedSensorOnly(t *testing.T) {
	e := thoughtSetup(t)
	r := l1Load(t, filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json"))
	sensor := odInit(t, e, r)
	for n := 0; n < 16; n++ {
		for j, x := range []float64{-.25, .25} {
			id := fmt.Sprintf("voltmeter-%d-%d", n, j)
			_, err := r.LearnExperience(learning.Experience{NeuralSequence: [][]k.NodeID{sensor.encode(x), sensor.encode(x / 2)}, Source: "voltmeter", Modality: "observed-transition", ExperienceID: id, IndependenceGroup: id, Reliability: 1}, propTime(r))
			s1Check(t, err)
		}
	}
	root := os.Getenv("UC_OUT")
	pre := filepath.Join(root, "sensor-calibration.json")
	s1Check(t, r.Checkpoint(pre))
	// An ideal full-wave sensor rectifier has an independently measured supply
	// polarity. Each arm sees the same balanced inputs and absolute voltages.
	// These two isolated terminals are known BEFORE the reading. Neither is
	// the ADC used for the future voltage.
	var supply [2][]k.NodeID
	for i := range supply {
		v := make([]float64, 111)
		v[69+i] = 1
		g, err := r.GroundVectorAt(k.NewNeuralVector(v), propTime(r))
		s1Check(t, err)
		supply[i] = []k.NodeID{g.Population[len(g.Population)-1]}
	}
	s1Check(t, r.Checkpoint(pre))
	type score struct {
		Arm, Ablation, Polarity, Probe int
		Value, Confidence              float64
		IDs                            []k.NodeID
	}
	var scores [2][2][]score
	var labels [2][]float64
	for arm := 0; arm < 2; arm++ {
		brain := l1Load(t, pre)
		for n := 0; n < 1; n++ {
			for polarity := 0; polarity < 2; polarity++ {
				for j, x := range []float64{-.25, .25} {
					id := fmt.Sprintf("emission-%d-%d-%d", n, polarity, j)
					at := propTime(brain)
					cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{sensor.encode(x)}, Context: [][]k.NodeID{supply[polarity]}}
					out, seq, err := brain.Process(Event{ID: id, EpisodeID: id, ResetContext: true, NeuralTrace: cue, TrackContribution: "forecast", Timestamp: at, Cycles: 1})
					s1Check(t, err)
					reading, ok := sensor.decode(out.EmittedPopulation)
					if !ok {
						t.Fatalf("missing delivered reading at %s (%v)", id, out.EmittedPopulation)
					}
					// External monitor consumes the released value. Its comparison can be
					// logged, but it cannot set the physical terminal voltage.
					actual := float64(2*polarity-1) * math.Abs(x) / 2
					if arm == 1 {
						actual = -actual
					}
					labels[arm] = append(labels[arm], actual)
					if seq != brain.LastSequence() {
						t.Fatal("unlocked output")
					}
					start := time.Now()
					_, _, err = brain.Process(Event{ID: "feedback-" + id, ObservedFeedbackTo: id, ConsumedPopulation: out.EmittedPopulation, EpisodeID: "physical-" + id, ResetContext: true, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{sensor.encode(actual)}}, Source: "rectifier", Timestamp: at.Add(time.Second), Cycles: 1})
					s1Check(t, err)
					t.Logf("measurement arm=%d seq=%d initial=%g supply=%d forecast=%g terminal=%g feedback_us=%d", arm, seq, x, polarity, reading, actual, time.Since(start).Microseconds())
				}
			}
		}
		cp := filepath.Join(root, fmt.Sprintf("sensor-arm-%d.json", arm))
		s1Check(t, brain.Checkpoint(cp))
		for ab := 0; ab < 2; ab++ {
			rr := l1Load(t, cp)
			if ab == 1 {
				for _, p := range rr.brain.Patterns.All() {
					p.Conductance = nil
				}
			}
			at := propTime(rr)
			for polarity := 0; polarity < 2; polarity++ {
				for probe, aux := range []float64{-.9, -.6, -.3, 0, .3, .6, .9} {
					// Same two physical input channels, plus an independently swept
					// ambient ADC, in both arms. No consequence or reader cue.
					combined := append(sensor.encode(-.25), sensor.encode(.25)...)
					cue := (&k.ObservationTrace{Stimulus: [][]k.NodeID{combined}, Context: [][]k.NodeID{supply[polarity]}, Data: [][]k.NodeID{sensor.encode(aux)}}).Canonical()
					out, err := rr.ReadLearnedContinuation(cue, 1, at)
					s1Check(t, err)
					if len(out.Steps) != 1 {
						t.Fatal("no first step")
					}
					f := out.Steps[0].Forecast
					val, _ := sensor.decode(f.NodeIDs)
					scores[arm][ab] = append(scores[arm][ab], score{arm, ab, polarity, probe, val, f.Confidence, f.NodeIDs})
				}
			}
		}
	}
	slices.Sort(labels[0])
	slices.Sort(labels[1])
	if !slices.Equal(labels[0], labels[1]) {
		t.Fatal("unbalanced physical feedback")
	}
	changed, released, ablated, aligned := 0, 0, 0, 0
	for i, a := range scores[0][0] {
		b := scores[1][0][i]
		if !slices.Equal(a.IDs, b.IDs) {
			changed++
			if a.Confidence > .5 && b.Confidence > .5 {
				released++
			}
		}
		if a.Value*float64(2*a.Polarity-1) > 0 && b.Value*float64(2*a.Polarity-1) < 0 {
			aligned++
		}
		if !slices.Equal(scores[0][1][i].IDs, scores[1][1][i].IDs) {
			ablated++
		}
	}
	blob, err := json.MarshalIndent(scores, "", " ")
	s1Check(t, err)
	s1Check(t, os.WriteFile(filepath.Join(root, "sensor-scores.json"), blob, 0600))
	t.Logf("sensor-only probes=14 changed=%d bothReleased=%d physicalDirectionBoth=%d changedAfterAblation=%d", changed, released, aligned, ablated)
	if released == 0 || aligned == 0 || ablated != 0 {
		t.Error("failed independent first-output mediation")
	}
}

func TestReconstructedSynapticFlow(t *testing.T) {
	base := l1Load(t, filepath.Join(os.Getenv("UC_OUT"), "sensor-arm-0.json"))
	// Fresh device units grounded by native API. Observe a pair of beams
	// feeding a junction and the junction preceding the downstream detector.
	var ids []k.NodeID
	for i := 0; i < 8; i++ {
		v := make([]float64, 113)
		v[72+i] = 1
		g, err := base.GroundVectorAt(k.NewNeuralVector(v), propTime(base))
		s1Check(t, err)
		ids = append(ids, g.Population[len(g.Population)-1])
	}
	for n := 0; n < 16; n++ {
		for j, pair := range [][2]int{{0, 2}, {1, 2}, {2, 3}, {3, 5}} {
			id := fmt.Sprintf("passive-%d-%d", n, j)
			_, err := base.LearnExperience(learning.Experience{NeuralSequence: [][]k.NodeID{{ids[pair[0]]}, {ids[pair[1]]}}, Source: "optical-sensors", Modality: "observed-transition", ExperienceID: id, IndependenceGroup: id}, propTime(base))
			s1Check(t, err)
		}
	}
	root := os.Getenv("UC_OUT")
	pre := filepath.Join(root, "edge-calibration.json")
	s1Check(t, base.Checkpoint(pre))
	var arms [2][2]float64
	for arm := 0; arm < 2; arm++ {
		r := l1Load(t, pre)
		at := propTime(r)
		wal, err := OpenEventLog(filepath.Join(t.TempDir(), "segment.wal"))
		s1Check(t, err)
		r.SetEventLog(wal)
		walName := wal.file.Name()
		cue := &k.ObservationTrace{Stimulus: [][]k.NodeID{{ids[0], ids[1], ids[4]}, {ids[4]}, {ids[4]}}}
		_, _, err = r.Process(Event{ID: "dispatch", EpisodeID: "dispatch", ResetContext: true, TrackContribution: "activation", NeuralTrace: cue, Timestamp: at, Cycles: 1})
		s1Check(t, err)
		v := r.activation.SnapshotState().Pending["dispatch"]
		g := v.Group.Edges
		t.Logf("arm=%d captured %d actual pulse addresses, ranked size=%d", arm, len(g), len(v.Output))
		has := func(a, b int) bool {
			for _, p := range g {
				if p.Source == ids[a] && p.Target == ids[b] {
					return true
				}
			}
			return false
		}
		if !has(0, 2) || !has(1, 2) || !has(2, 3) {
			t.Errorf("missing chain: %v", g)
		}
		mid := filepath.Join(root, fmt.Sprintf("pending-%d.json", arm))
		r.SetEventLog(nil)
		s1Check(t, r.Checkpoint(mid))
		r = l1Load(t, mid)
		r.SetEventLog(wal)
		_, _, err = r.Process(Event{ID: "unrelated", NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{{ids[7]}}}, Cycles: 1, Timestamp: at.Add(time.Millisecond)})
		s1Check(t, err)
		// Simulated independent optical meter samples after emission. Both beams
		// illuminate the detector. Swapping the meter leads exchanges two
		// equal-energy, disjoint result populations.
		flux := 0.0
		for _, beam := range ids[:2] {
			if slices.Contains(cue.Stimulus[0], beam) {
				flux += .5
			}
		}
		terminal := 6
		if flux >= 1 {
			terminal = 5
		}
		if arm == 1 {
			terminal = 11 - terminal
		}
		_, _, err = r.Process(Event{ID: "measurement", EpisodeID: "meter", ResetContext: true, ObservedFeedbackTo: "dispatch", NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{{ids[terminal]}}}, Timestamp: at.Add(2 * time.Second), Cycles: 1})
		s1Check(t, err)
		cp := filepath.Join(root, fmt.Sprintf("edge-arm-%d.json", arm))
		r.SetEventLog(nil)
		s1Check(t, wal.Close())
		s1Check(t, r.Checkpoint(cp))
		events, err := readEventSegment(walName, base.LastSequence()+1)
		s1Check(t, err)
		replay := l1Load(t, pre)
		s1Check(t, replayEventLogFromSequence(replay, events, base.LastSequence()+1))
		want, err := r.brain.CanonicalJSON()
		s1Check(t, err)
		got, err := replay.brain.CanonicalJSON()
		s1Check(t, err)
		if !bytes.Equal(want, got) {
			t.Fatal("nonidentical canonical replay")
		}
		raw, err := os.ReadFile(walName)
		s1Check(t, err)
		s1Check(t, os.WriteFile(filepath.Join(root, fmt.Sprintf("edge-arm-%d.wal", arm)), raw, 0600))
		t.Logf("arm=%d replay canonical equal, events=%d walBytes=%d", arm, len(events), len(raw))
		for ab := 0; ab < 2; ab++ {
			rr := l1Load(t, cp)
			if ab == 1 {
				for _, edge := range g {
					rr.brain.ConductedSynapse(edge).Dynamic.Conductance = nil
				}
			}
			test := cue.Clone()
			if len(test.Data)+len(test.Context) != 0 {
				t.Fatal("unexpected contextual input")
			}
			for _, frame := range test.Stimulus {
				if slices.Contains(frame, ids[5]) || slices.Contains(frame, ids[6]) {
					t.Fatal("future meter reading in query")
				}
			}
			res, _, err := rr.Process(Event{ID: "locked-first", EpisodeID: "novel", ResetContext: true, NeuralTrace: test, Cycles: 1, Timestamp: at.Add(3 * time.Second)})
			s1Check(t, err)
			arms[arm][ab] = res.Activations[ids[3]]
			t.Logf("locked arm=%d ablated=%d detector=%.12f upstream=%.12f ranked=%v", arm, ab, arms[arm][ab], res.Activations[ids[2]], res.RankedNodes != nil)
		}
	}
	t.Logf("downstream activation factual/ablated=%v swapped/ablated=%v", arms[0], arms[1])
	if math.Abs((arms[0][0]-arms[0][1])-(arms[1][0]-arms[1][1])) < 1e-8 {
		t.Error("no mediated effect on returned neural output")
	}
	// Hold the pilot trigger constant while removing both incoming payloads.
	r := l1Load(t, pre)
	at := propTime(r)
	_, _, err := r.Process(Event{ID: "pilot-only", TrackContribution: "activation", NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{{ids[4]}}}, Cycles: 1, Timestamp: at})
	s1Check(t, err)
	for _, v := range r.activation.SnapshotState().Pending["pilot-only"].Group.Edges {
		if v.Source == ids[0] || v.Source == ids[1] {
			t.Fatal("missing payload was credited")
		}
	}

}

func TestReconstructedGroupControls(t *testing.T) {
	base := l1Load(t, filepath.Join(os.Getenv("UC_OUT"), "edge-calibration.json"))
	// Recover the same ordinary sensor populations by sending their physical
	// vectors to the existing native encoder. The tracer receives no addresses.
	var ids []k.NodeID
	for i := 0; i < 9; i++ {
		v := make([]float64, 113)
		v[72+i] = 1
		g, err := base.GroundVectorAt(k.NewNeuralVector(v), propTime(base))
		s1Check(t, err)
		ids = append(ids, g.Population[len(g.Population)-1])
	}
	_, err := base.LearnExperience(learning.Experience{NeuralSequence: [][]k.NodeID{{ids[7]}, {ids[8]}}, Source: "independent-weak-pair", ExperienceID: "weak-pair"}, propTime(base))
	s1Check(t, err)
	cp := filepath.Join(t.TempDir(), "group-base")
	s1Check(t, base.Checkpoint(cp))
	for _, c := range []struct {
		name               string
		left, right, extra bool
	}{{"single", true, false, false}, {"joint", true, true, false}, {"remove-left", false, true, false}, {"extra", true, true, true}, {"pilot-only", false, false, false}} {
		rr := l1Load(t, cp)
		first := []k.NodeID{ids[4]}
		if c.left {
			first = append(first, ids[0])
		}
		if c.right {
			first = append(first, ids[1])
		}
		last := []k.NodeID{ids[4]}
		if c.extra {
			last = append(last, ids[7])
		}
		tr := &k.ObservationTrace{Stimulus: [][]k.NodeID{first, {ids[4]}, last}}
		out, _, er := rr.Process(Event{ID: c.name, EpisodeID: c.name, ResetContext: true, TrackContribution: "activation", NeuralTrace: tr, Cycles: 1, Timestamp: propTime(rr)})
		s1Check(t, er)
		g := rr.activation.SnapshotState().Pending[c.name].Group
		has := func(a, b int) bool {
			for _, p := range g.Edges {
				if p.Source == ids[a] && p.Target == ids[b] {
					return true
				}
			}
			return false
		}
		if has(0, 2) != c.left || has(1, 2) != c.right || has(7, 8) {
			t.Fatalf("false or missing attribution %s %v", c.name, g)
		}
		if c.extra && (out.Activations[ids[8]] <= 0 || slices.Contains(out.EmittedPopulation, ids[8])) {
			t.Fatalf("extra control did not produce a subthreshold received signal: %v", out.Activations[ids[8]])
		}
		t.Logf("case=%s traced=%d extraReceived=%.10f extraCredited=%t", c.name, len(g.Edges), out.Activations[ids[8]], has(7, 8))
	}
}

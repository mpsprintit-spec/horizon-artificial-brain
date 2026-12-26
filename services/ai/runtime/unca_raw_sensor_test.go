//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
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

// The operating adapter projects raw numbers. No test-supplied node IDs or
// reader context enter dispatch, feedback, or the locked verification sample.
func TestIndependentRawSensor(t *testing.T) {
	root := os.Getenv("UC_OUT")
	base := l1Load(t, filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json"))
	dev := func(ch int, id string, at time.Time) SensorObservation {
		vals := make([]float64, 20)
		vals[ch] = 1
		return SensorObservation{ChannelStates: vals, Source: "optical-bench", Modality: "simulator", SampleID: id, SessionID: id, Timestamp: at, Confidence: 1}
	}
	var pop [4][]k.NodeID
	for ch := range pop {
		input := dev(ch, fmt.Sprintf("register-%d", ch), propTime(base))
		o, err := NewCognitiveOrchestrator(base).ProcessSensorObservation(input)
		s1Check(t, err)
		pop[ch] = slices.Clone(o.GroundedRepresentations[0].Population)
	}
	// Calibrate native links by passive observation of a lamp, its detector
	// and a separate photometer. The fourth channel is its dark terminal.
	for n := 0; n < 16; n++ {
		for i, pair := range [][2]int{{0, 1}, {1, 2}} {
			id := fmt.Sprintf("cal-%d-%d", n, i)
			_, err := base.LearnExperience(learning.Experience{NeuralSequence: [][]k.NodeID{pop[pair[0]], pop[pair[1]]}, Source: "passive-monitor", ExperienceID: id, IndependenceGroup: id}, propTime(base))
			s1Check(t, err)
		}
	}
	cal := filepath.Join(root, "raw-calibration.json")
	s1Check(t, base.Checkpoint(cal))
	var values [2][2]float64
	var ranked [2][2][]k.NodeID
	for arm := 0; arm < 2; arm++ {
		r := l1Load(t, cal)
		orch := NewCognitiveOrchestrator(r)
		wal, err := OpenEventLog(filepath.Join(t.TempDir(), "sensor.wal"))
		s1Check(t, err)
		path := wal.file.Name()
		r.SetEventLog(wal)
		input := dev(0, "emit", propTime(r))
		input.TrackContribution = "activation"
		out, err := orch.ProcessSensorObservation(input)
		s1Check(t, err)
		v := r.activation.SnapshotState().Pending["emit"]
		if len(v.Group.Edges) == 0 {
			t.Fatalf("raw sensor has no conducting witnesses, ranked=%v", out.State.ActiveNodeIDs)
		}
		// Read only the lamp's supplied physical intensity to compute the
		// delayed photometer terminal. Forecast and neural IDs are unavailable.
		det := 3
		if input.ChannelStates[0] > .5 {
			det = 2
		}
		if arm == 1 {
			det = 5 - det
		}
		measurement := dev(det, "meter", input.Timestamp.Add(time.Second))
		measurement.ObservedFeedbackTo = input.SampleID
		_, err = orch.ProcessSensorObservation(measurement)
		s1Check(t, err)
		r.SetEventLog(nil)
		s1Check(t, wal.Close())
		cp := filepath.Join(root, fmt.Sprintf("raw-arm-%d.json", arm))
		s1Check(t, r.Checkpoint(cp))
		records, err := readEventSegment(path, base.LastSequence()+1)
		s1Check(t, err)
		rep := l1Load(t, cal)
		s1Check(t, replayEventLogFromSequence(rep, records, base.LastSequence()+1))
		a, err := r.brain.CanonicalJSON()
		s1Check(t, err)
		b, err := rep.brain.CanonicalJSON()
		s1Check(t, err)
		if !bytes.Equal(a, b) {
			t.Fatal("physical sensor WAL mismatch")
		}
		raw, err := os.ReadFile(path)
		s1Check(t, err)
		s1Check(t, os.WriteFile(filepath.Join(root, fmt.Sprintf("raw-arm-%d.wal", arm)), raw, 0600))
		for ab := 0; ab < 2; ab++ {
			rr := l1Load(t, cp)
			if ab == 1 {
				for _, e := range v.Group.Edges {
					rr.brain.ConductedSynapse(e).Dynamic.Conductance = nil
				}
			}
			probe := dev(0, "first", measurement.Timestamp.Add(time.Second))
			ans, err := NewCognitiveOrchestrator(rr).ProcessSensorObservation(probe)
			s1Check(t, err)
			for _, id := range pop[1] {
				values[arm][ab] += ans.State.Activations[id] / float64(len(pop[1]))
			}
			ranked[arm][ab] = ans.State.ActiveNodeIDs
		}
		t.Logf("raw arm=%d edgeAddresses=%d rankedFirst=%v detector=%v replayRecords=%d bytes=%d", arm, len(v.Group.Edges), ranked[arm][0], values[arm], len(records), len(raw))
	}
	did := (values[0][0] - values[0][1]) - (values[1][0] - values[1][1])
	t.Logf("raw first detector interaction=%.12g rankedChanged=%t ablatedRankChanged=%t", did, !slices.Equal(ranked[0][0], ranked[1][0]), !slices.Equal(ranked[0][1], ranked[1][1]))
	if math.Abs(did) < 1e-7 {
		t.Fatal("no mediated raw sensor effect")
	}
}

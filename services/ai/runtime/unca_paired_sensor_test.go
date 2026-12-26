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
)

// Test the bytes from the independent-sensor archive. Each counterfactual starts
// from the same stored event stream. All probes run on disposable restores.
func TestArchivedRawRetention(t *testing.T) {
	src := os.Getenv("UNCA_ARCHIVED_OUT")
	if src == "" {
		t.Skip("set UNCA_ARCHIVED_OUT to independent/out in the original package")
	}
	root := os.Getenv("UC_OUT")
	cal := filepath.Join(src, "raw-calibration.json")
	var scores [2][2][2][]float64
	var ranks [2][2][2][]k.NodeID
	for arm := 0; arm < 2; arm++ {
		r := l1Load(t, cal)
		records, err := readEventSegment(filepath.Join(src, fmt.Sprintf("raw-arm-%d.wal", arm)), r.LastSequence()+1)
		s1Check(t, err)
		if len(records) != 2 {
			t.Fatal("unexpected physical WAL length", len(records))
		}
		emit := *records[0].Event.SensorObservation
		_, err = r.ProcessSensorObservation(emit)
		s1Check(t, err)
		edges := r.activation.SnapshotState().Pending[emit.SampleID].Group.Edges
		if len(edges) != 1 || edges[0].Source != edges[0].Target {
			t.Fatalf("unexpected archived conductors %v", edges)
		}
		meter := *records[1].Event.SensorObservation
		_, err = r.ProcessSensorObservation(meter)
		s1Check(t, err)
		archived := l1Load(t, filepath.Join(src, fmt.Sprintf("raw-arm-%d.json", arm)))
		want, err := archived.brain.CanonicalJSON()
		s1Check(t, err)
		got, err := r.brain.CanonicalJSON()
		s1Check(t, err)
		if !bytes.Equal(want, got) || r.LastSequence() != archived.LastSequence() {
			t.Fatal("WAL and archived state diverged")
		}
		// Identify the original detector via an independent read of its raw
		// channel, using a separate restore to avoid priming the locked query.
		detector := emit
		detector.ChannelStates = slices.Clone(emit.ChannelStates)
		detector.ChannelStates[0], detector.ChannelStates[1] = 0, 1
		detector.SampleID, detector.SessionID = "detector-id", "detector-id"
		detector.TrackContribution = ""
		detector.Timestamp = meter.Timestamp.Add(time.Second)
		d, err := archived.ProcessSensorObservation(detector)
		s1Check(t, err)
		ids := d.GroundedRepresentations[0].Population
		if !slices.Contains(ids, edges[0].Target) || len(ids) < 2 {
			t.Fatalf("unexpected shared projection %v", ids)
		}
		for interval, delay := range []time.Duration{time.Second, 24 * time.Hour} {
			for ab := 0; ab < 2; ab++ {
				rr := l1Load(t, filepath.Join(src, fmt.Sprintf("raw-arm-%d.json", arm)))
				if ab == 1 {
					rr.brain.ConductedSynapse(edges[0]).Dynamic.Conductance = nil
				}
				probe := emit
				probe.TrackContribution = ""
				probe.SampleID, probe.SessionID = "locked", "locked"
				probe.Timestamp = meter.Timestamp.Add(delay)
				before := rr.LastSequence()
				result, err := rr.ProcessSensorObservation(probe)
				s1Check(t, err)
				if rr.LastSequence() != before+1 {
					t.Fatal("probe advanced more than one sequence")
				}
				ranks[interval][arm][ab] = result.State.ActiveNodeIDs
				for _, id := range ids {
					scores[interval][arm][ab] = append(scores[interval][arm][ab], result.State.Activations[id])
				}
				t.Logf("delay=%s arm=%d ablated=%d edge=%v detector=%v rank=%v values=%v", delay, arm, ab, edges[0], ids, result.State.ActiveNodeIDs, scores[interval][arm][ab])
				if interval == 1 && ab == 0 {
					s1Check(t, rr.Checkpoint(filepath.Join(root, fmt.Sprintf("retained-raw-%d.json", arm))))
				}
			}
			if arm == 1 {
				for i, id := range ids {
					effect := (scores[interval][0][0][i] - scores[interval][0][1][i]) - (scores[interval][1][0][i] - scores[interval][1][1][i])
					if (math.Abs(effect) > 1e-8) != (id == edges[0].Target) {
						t.Errorf("unexpected mediated effect %g at %d", effect, id)
					}
				}
				if !slices.Equal(ranks[interval][0][0], ranks[interval][1][0]) {
					t.Error("archived native rank unexpectedly differs")
				}
			}
		}
	}
}

// Each intervention is performed only on a disposable restore. Addresses are
// fixture-specific audit locations from the pending trace; the input always
// comes from the pre-measurement WAL record.
func TestArchivedJointPaths(t *testing.T) {
	src := os.Getenv("UNCA_ARCHIVED_OUT")
	if src == "" {
		t.Skip("requires original independent/out checkpoint package")
	}
	const left, right, junction, distal k.NodeID = 605, 608, 611, 614
	type intervention struct {
		name           string
		silence, erase []k.NodeID
	}
	cases := []intervention{{"intact", nil, nil}, {"silence-left", []k.NodeID{left}, nil}, {"silence-right", []k.NodeID{right}, nil}, {"silence-both", []k.NodeID{left, right}, nil}, {"erase-distal", nil, []k.NodeID{junction}}, {"erase-upstream", nil, []k.NodeID{left, right}}}
	var prior, delta [2][]float64
	for arm := 0; arm < 2; arm++ {
		cal := l1Load(t, filepath.Join(src, "edge-calibration.json"))
		wal, err := readEventSegment(filepath.Join(src, fmt.Sprintf("edge-arm-%d.wal", arm)), cal.LastSequence()+1)
		s1Check(t, err)
		if len(wal) != 3 || wal[0].Event.Cycles != 1 || wal[0].Event.ObservedFeedbackTo != "" {
			t.Fatal("unexpected dispatch")
		}
		for i, delay := range []time.Duration{time.Second, 24 * time.Hour} {
			for j, c := range cases {
				r := l1Load(t, filepath.Join(src, fmt.Sprintf("edge-arm-%d.json", arm)))
				for _, e := range []k.ConductedEdge{{Source: left, Target: junction}, {Source: right, Target: junction}, {Source: junction, Target: distal}} {
					syn := r.brain.ConductedSynapse(e)
					if syn == nil || syn.Dynamic.Conductance == nil {
						t.Fatal("missing learned relationship", e)
					}
					if slices.Contains(c.erase, e.Source) {
						syn.Dynamic.Conductance = nil
					}
					if slices.Contains(c.silence, e.Source) {
						source := r.brain.Registry.GetByID(e.Source)
						source.Synapses[e.Target] = slices.DeleteFunc(source.Synapses[e.Target], func(candidate *k.Synapse) bool { return candidate == syn })
						if r.brain.ConductedSynapse(e) != nil {
							t.Fatal("intervention failed to disconnect", e)
						}
					}
				}
				probe := *wal[0].Event
				probe.ID, probe.EpisodeID = "locked-joint", "locked-joint"
				probe.TrackContribution = ""
				probe.Timestamp = wal[2].Timestamp.Add(delay)
				out, _, err := r.Process(probe)
				s1Check(t, err)
				signal := out.Activations[distal]
				t.Logf("arm=%d delay=%s condition=%s junction=%.12g distal=%.12g", arm, delay, c.name, out.Activations[junction], signal)
				if arm == 0 {
					prior[i] = append(prior[i], signal)
				} else {
					delta[i] = append(delta[i], prior[i][j]-signal)
				}
			}
		}
	}
	for i, v := range delta {
		t.Logf("delay index=%d factual minus swapped by intervention=%v", i, v)
		if math.Abs(v[0]) < 1e-8 || math.Abs(v[1])+math.Abs(v[2])+math.Abs(v[3])+math.Abs(v[4]) > 1e-8 {
			t.Errorf("joint transmission and distal erasure controls failed at delay index %d", i)
		}
	}
}

// Change only the physical ADC vector. A different numeric stimulus can still
// project to the old neural population, so report both explicitly.
func TestArchivedRawTransfer(t *testing.T) {
	src := os.Getenv("UNCA_ARCHIVED_OUT")
	if src == "" {
		t.Skip("requires original independent/out checkpoint package")
	}
	for _, p := range []struct {
		channel int
		level   float64
	}{{0, .8}, {0, .4}, {6, .8}, {6, .4}} {
		var ranks [2][2][]k.NodeID
		var response [2][2]float64
		for arm := 0; arm < 2; arm++ {
			for ab := 0; ab < 2; ab++ {
				r := l1Load(t, filepath.Join(src, fmt.Sprintf("raw-arm-%d.json", arm)))
				syn := r.brain.ConductedSynapse(k.ConductedEdge{Source: 480, Target: 480})
				if syn == nil || syn.Dynamic.Conductance == nil {
					t.Fatal("missing archived credit")
				}
				if ab == 1 {
					syn.Dynamic.Conductance = nil
				}
				channels := make([]float64, 20)
				channels[p.channel] = p.level
				probe := SensorObservation{ChannelStates: channels, Source: "optical-bench", Modality: "simulator", SampleID: "transfer", SessionID: "transfer", Timestamp: r.lastObservationAt.Add(time.Second), Confidence: 1}
				out, err := r.ProcessSensorObservation(probe)
				s1Check(t, err)
				ranks[arm][ab] = out.State.ActiveNodeIDs
				response[arm][ab] = out.State.Activations[480]
				if arm == 0 && ab == 0 {
					t.Logf("channel=%d intensity=%g projection=%v", p.channel, p.level, out.GroundedRepresentations[0].Population)
				}
			}
		}
		t.Logf("channel=%d intensity=%g shared-unit interaction=%.12g rank intact=%v/%v rank ablated=%v/%v", p.channel, p.level, (response[0][0]-response[0][1])-(response[1][0]-response[1][1]), ranks[0][0], ranks[1][0], ranks[0][1], ranks[1][1])
		if !slices.Equal(ranks[0][1], ranks[1][1]) {
			t.Error("uncontrolled baseline rank difference")
		}
	}
}

// Replay the original observations at the original times and preserve exposure
// to the measured terminal while withholding the event-to-event credit link.
func TestArchivedEqualExposure(t *testing.T) {
	src := os.Getenv("UNCA_ARCHIVED_OUT")
	if src == "" {
		t.Skip("requires original independent/out checkpoint package")
	}
	dst := os.Getenv("UC_OUT")
	var inert [2]CognitiveInterpretation
	for arm := 0; arm < 2; arm++ {
		r := l1Load(t, filepath.Join(src, "raw-calibration.json"))
		wal, err := readEventSegment(filepath.Join(src, fmt.Sprintf("raw-arm-%d.wal", arm)), r.LastSequence()+1)
		s1Check(t, err)
		log, err := OpenEventLog(filepath.Join(dst, fmt.Sprintf("exposure-%d.wal", arm)))
		s1Check(t, err)
		r.SetEventLog(log)
		var locked SensorObservation
		for j, event := range wal {
			observation := *event.Event.SensorObservation
			if j == 0 {
				locked = observation
			}
			observation.TrackContribution = ""
			observation.ObservedFeedbackTo = ""
			_, err = r.ProcessSensorObservation(observation)
			s1Check(t, err)
		}
		locked.TrackContribution = ""
		locked.SampleID, locked.SessionID = "locked", "locked"
		locked.Timestamp = wal[len(wal)-1].Timestamp.Add(24 * time.Hour)
		inert[arm], err = r.ProcessSensorObservation(locked)
		s1Check(t, err)
		r.SetEventLog(nil)
		s1Check(t, log.Close())
		s1Check(t, r.Checkpoint(filepath.Join(dst, fmt.Sprintf("exposure-%d.json", arm))))
		aligned := l1Load(t, filepath.Join(src, fmt.Sprintf("raw-arm-%d.json", arm)))
		learned, err := aligned.ProcessSensorObservation(locked)
		s1Check(t, err)
		affected := 0
		for id, x := range learned.State.Activations {
			if math.Abs(x-inert[arm].State.Activations[id]) > 1e-9 {
				affected++
				if id != 480 {
					t.Errorf("equal exposure differs outside shared unit at %d", id)
				}
			}
		}
		t.Logf("arm=%d learned=%g equal-exposure=%g affected=%d ranks=%v/%v", arm, learned.State.Activations[480], inert[arm].State.Activations[480], affected, learned.State.ActiveNodeIDs, inert[arm].State.ActiveNodeIDs)
		if affected != 1 || !slices.Equal(learned.State.ActiveNodeIDs, inert[arm].State.ActiveNodeIDs) {
			t.Error("unexpected archived output contrast")
		}
	}
	if inert[0].State.Activations[480] != inert[1].State.Activations[480] {
		t.Error("swapped terminal alters shared unit without credit binding")
	}
}

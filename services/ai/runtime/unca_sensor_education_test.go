//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

var sensorEducationIndices = []int{0, 6, 12, 1, 7, 13}

type sensorEducationEpisode struct {
	ID            string
	Before        *k.ObservationTrace
	HistoricalCue *k.ObservationTrace
	After         *k.ObservationTrace
	Actual        u2Actual
	Consumed      []k.NodeID
	At            time.Time
}

func sensorEducationCollect(t *testing.T, capture *BrainRuntime, env thoughtEnv, ports cwPort, worlds []cwWorld) []sensorEducationEpisode {
	t.Helper()
	donors := u2Donors(t, capture, ports)
	start := propTime(capture).Add(time.Second)
	var data []sensorEducationEpisode
	for repeat := 0; repeat < 4; repeat++ {
		for _, index := range sensorEducationIndices {
			world := worlds[index]
			id := fmt.Sprintf("sensor-physical-%d-%02d", repeat, index)
			at := start.Add(time.Duration(len(data)) * 5 * time.Second)
			physical := ports.measured(world, ports.localized(world))
			historical := u2Cue(ports, world, donors)
			if !reflect.DeepEqual(physical.Data, historical.Data) {
				t.Fatal("factual sensor measurement changed in the historical observation")
			}
			_, _, err := capture.Process(Event{ID: id, EpisodeID: id, ResetContext: true, Timestamp: at,
				Cycles: 1, NeuralTrace: historical})
			s1Check(t, err)
			read := capture.activation.PredictionAssessment(at, capture.dynamicsEncoding)
			z := u2Execute(t, env, capture, ports, world, u2Choice(ports, read), read)
			var consumed []k.NodeID
			if z.Choice >= 0 {
				consumed = slices.Clone(read.NodeIDs)
			}
			data = append(data, sensorEducationEpisode{
				ID: id, Before: physical, HistoricalCue: historical, After: u2Feedback("D", z),
				Actual: z, Consumed: consumed, At: at,
			})
		}
	}
	return data
}

func sensorEducationExperience(episode sensorEducationEpisode, after bool) learning.Experience {
	x := learning.Experience{
		NeuralContext: k.ClonePopulationFrames(episode.Before.Context),
		NeuralData:    k.ClonePopulationFrames(episode.Before.Data),
		Source:        "physical-action-observation", Modality: "virtual-physical",
		Reliability: 1, EpisodeID: episode.ID, ExperienceID: episode.ID + "-dispatched",
		CausalGroup: episode.ID, IndependenceGroup: episode.ID,
		NeuralSequence: append(k.ClonePopulationFrames(episode.Before.Stimulus), slices.Clone(episode.Consumed)),
	}
	if after {
		x.Source = "physical-consequence-observation"
		x.ExperienceID = episode.ID + "-consequence"
		x.NeuralSequence = append([][]k.NodeID{slices.Clone(episode.Consumed)}, k.ClonePopulationFrames(episode.After.Stimulus)...)
		x.NeuralData = append(x.NeuralData, k.ClonePopulationFrames(episode.After.Data)...)
	}
	return x
}

func sensorEducationReplay(t *testing.T, target *BrainRuntime, data []sensorEducationEpisode, archiveAction, archiveOutcome bool) []learning.Experience {
	t.Helper()
	archives := []learning.Experience{}
	for _, episode := range data {
		_, _, err := target.Process(Event{ID: episode.ID + "-state", EpisodeID: episode.ID + "-state", ResetContext: true,
			Timestamp: episode.At, Cycles: 1, NeuralTrace: episode.Before})
		s1Check(t, err)
		at := episode.At.Add(time.Second)
		_, _, err = target.Process(Event{ID: episode.ID + "-effect", EpisodeID: episode.ID + "-effect", ResetContext: true,
			Timestamp: at, Cycles: 1, NeuralTrace: episode.After})
		s1Check(t, err)
		if len(episode.Consumed) == 0 {
			continue
		}
		if archiveAction {
			x := sensorEducationExperience(episode, false)
			_, err := target.LearnExperience(x, at)
			s1Check(t, err)
			archives = append(archives, x)
		}
		if archiveOutcome {
			x := sensorEducationExperience(episode, true)
			_, err := target.LearnExperience(x, at)
			s1Check(t, err)
			archives = append(archives, x)
		}
	}
	return archives
}

func TestUNCASensorEducation(t *testing.T) {
	source, out, parent, env, ports := sensorAuditSetup(t)
	before := u2Snapshot(t, parent)
	worlds := u2Worlds(t, env, parent, 7149127, 24)
	data := sensorEducationCollect(t, l1Load(t, source), env, ports, worlds)
	s1Write(t, filepath.Join(out, "factual-experience.json"), data)
	for _, arm := range []struct {
		name            string
		action, outcome bool
	}{
		{"exposure", false, false},
		{"observed-action", true, false},
		{"action-and-outcome", true, true},
	} {
		branch := l1Load(t, source)
		archives := sensorEducationReplay(t, branch, data, arm.action, arm.outcome)
		s1Write(t, filepath.Join(out, arm.name+"-native-experiences.json"), archives)
		dir := filepath.Join(out, arm.name)
		s1Check(t, os.MkdirAll(dir, 0700))
		path := filepath.Join(dir, "checkpoint.json")
		s1Check(t, branch.Checkpoint(path))
		again := l1Load(t, path)
		if u2Snapshot(t, branch) != u2Snapshot(t, again) {
			t.Fatal("education checkpoint did not round trip")
		}
		t.Logf("%s archives %d, pattern rows %d -> %d", arm.name, len(archives), len(parent.brain.Patterns.All()), len(branch.brain.Patterns.All()))
	}
	if before != u2Snapshot(t, parent) {
		t.Fatal("education changed the authentic parent")
	}
}

func TestUNCASensorEducationProbes(t *testing.T) {
	source, out, parent, env, ports := sensorAuditSetup(t)
	education := os.Getenv("HORIZON_SENSOR_EDUCATION")
	if education == "" {
		t.Fatal("education output is required")
	}
	var data []sensorEducationEpisode
	s1Read(t, filepath.Join(education, "factual-experience.json"), &data)
	held := u2Worlds(t, env, parent, 7149129, 24)
	f, err := os.Create(filepath.Join(out, "education-probes.jsonl"))
	s1Check(t, err)
	enc := json.NewEncoder(f)
	for _, arm := range []string{"parent", "exposure", "observed-action", "action-and-outcome"} {
		checkpoint := source
		if arm != "parent" {
			checkpoint = filepath.Join(education, arm, "checkpoint.json")
		}
		branch := l1Load(t, checkpoint)
		replay := newSensorAuditReplay(t, checkpoint, branch)
		for index, idx := range sensorEducationIndices {
			world := data[index].Actual.World
			mask := world
			mask.Mask ^= 1
			numeric := world
			numeric.Pair.X.A += .08
			if numeric.Pair.X.A > .75 {
				numeric.Pair.X.A -= .16
			}
			if numeric.Pair.X.A < numeric.Pair.X.B {
				numeric.Pair.WantO = -.5
			} else {
				numeric.Pair.WantO = .5
			}
			difference := numeric.Pair.X.A - numeric.Pair.X.B
			if difference < 0 {
				difference = -difference
			}
			numeric.Pair.WantD = .55*difference - .20
			cue := data[index].Before
			irrelevant := cue.Clone()
			irrelevant.Data = append(irrelevant.Data, ports.Local[7])
			prefixed := cue.Clone()
			prefixed.Data = append([][]k.NodeID{ports.Local[7]}, prefixed.Data...)
			for _, p := range []struct {
				label string
				world cwWorld
				cue   *k.ObservationTrace
			}{
				{"seen", world, cue},
				{"one-bit-mask", mask, ports.measured(mask, ports.localized(mask))},
				{"one-number", numeric, ports.measured(numeric, ports.localized(numeric))},
				{"irrelevant-suffix", world, irrelevant},
				{"irrelevant-prefix", world, prefixed},
				{"held-numbers", held[idx], ports.measured(held[idx], ports.localized(held[idx]))},
			} {
				id := fmt.Sprintf("sensor-educated-%s-%s-%02d", arm, p.label, index)
				row := sensorAuditOracle(t, parent, env, ports, p.world, p.cue)
				actual := replay.load(t)
				probe := sensorAuditRead(t, actual, env, ports, row, id, data[len(data)-1].At.Add(2*time.Second), nil)
				cut := sensorAuditRemoveWitness(actual, probe)
				control := u2Execute(t, env, actual, ports, p.world, u2Choice(ports, cut), cut)
				u2Record(t, enc, map[string]any{"arm": arm, "kind": p.label, "index": index, "state": row,
					"result": probe, "correct": sensorAuditScore(row, probe.Actual),
					"read_without_witness": cut, "action_from_cut_read": control})
			}
		}
	}
	s1Check(t, f.Close())
}

func TestUNCASensorAcknowledgements(t *testing.T) {
	_, out, _, env, ports := sensorAuditSetup(t)
	education := os.Getenv("HORIZON_SENSOR_EDUCATION")
	if education == "" {
		t.Fatal("education output is required")
	}
	path := filepath.Join(education, "observed-action", "checkpoint.json")
	parent := l1Load(t, path)
	replay := newSensorAuditReplay(t, path, parent)
	var data []sensorEducationEpisode
	s1Read(t, filepath.Join(education, "factual-experience.json"), &data)
	var rows []map[string]any
	for index := range sensorEducationIndices {
		ep := data[index]
		for _, tracking := range []string{a.DCUse, "forecast"} {
			brain := replay.load(t)
			id := fmt.Sprintf("sensor-endpoint-%s-%02d", tracking, index)
			at := data[len(data)-1].At.Add(2 * time.Second)
			result, _, err := brain.Process(Event{ID: id, EpisodeID: id, ResetContext: true, Timestamp: at,
				Cycles: 1, NeuralTrace: ep.Before, TrackContribution: tracking})
			s1Check(t, err)
			read := brain.activation.PredictionAssessment(at, brain.dynamicsEncoding)
			actual := u2Execute(t, env, brain, ports, ep.Actual.World, u2Choice(ports, read), read)
			st := brain.activation.SnapshotState()
			pending, ok := st.Pending[id]
			var consumed []k.NodeID
			if actual.Choice >= 0 {
				consumed = actual.Assessment.NodeIDs
			}
			ack := ok && len(consumed) > 0 && brain.activation.ConfirmedConsumption(id, consumed)
			row := map[string]any{"mode": tracking, "index": index, "actual": actual, "actual_reception": consumed,
				"emitted": result.EmittedPopulation, "pending_exists": ok, "pending": pending, "acknowledged": ack,
				"capture": brain.activation.DCReport()}
			if ack && tracking == "forecast" {
				witness := brain.brain.Patterns.CreditWitness(st.ObservationPrediction.Patterns, read.NodeIDs)
				if len(witness) == 0 || !slices.Equal(witness, pending.Group.Patterns) {
					t.Fatal("pending did not name the consumed population's pattern witness")
				}
				probe := sensorAuditProbe{Forecast: st.ObservationPrediction, Injected: st.ObservationPrediction.Source, Witness: witness}
				without := sensorAuditRemoveWitness(brain, probe)
				if u2Choice(ports, without) >= 0 {
					t.Fatal("pattern witness cannot justify binding this action")
				}
				feedback := Event{ID: id + "-physical-feedback", EpisodeID: id + "-physical", ResetContext: true,
					Timestamp: at.Add(time.Second), Cycles: 1, NeuralTrace: u2Feedback("D", actual), ObservedFeedbackTo: id}
				feedback.ConsumedPopulation = ports.Cue
				_, _, rejected := brain.Process(feedback)
				if rejected == nil {
					t.Fatal("invalid acknowledgement bound a consequence")
				}
				feedback.ConsumedPopulation = consumed
				started := time.Now()
				_, _, err := brain.Process(feedback)
				s1Check(t, err)
				row["confirmed_observation_and_binding_ns"] = time.Since(started).Nanoseconds()
				row["assessment_without_consumed_witness"] = without
				feedback.ID += "-duplicate"
				feedback.Timestamp = at.Add(2 * time.Second)
				_, _, duplicate := brain.Process(feedback)
				if duplicate == nil {
					t.Fatal("duplicate feedback bound a consequence")
				}
				_, stillPending := brain.activation.SnapshotState().Pending[id]
				row["bound_pattern_consequence"] = !stillPending
				row["invalid_receipt_error"] = rejected.Error()
				row["repeat_receipt_error"] = duplicate.Error()
				var stored []*k.PatternSynapse
				for _, p := range brain.brain.Patterns.All() {
					for _, evidence := range p.Evidence {
						if evidence.ExperienceID == id+"-physical-feedback" {
							stored = append(stored, p)
						}
					}
				}
				row["learned_consequences"] = stored
			}
			rows = append(rows, row)
		}
	}
	s1Write(t, filepath.Join(out, "actual-acknowledgements.json"), rows)
}

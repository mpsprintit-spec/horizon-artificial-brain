//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestHorizonInteractionReaderCalibration(t *testing.T) {
	source, out, parent, env, ports := sensorAuditSetup(t)
	var panel interactionPanel
	s1Read(t, filepath.Join(out, "panel-parent.json"), &panel)
	replay := newSensorAuditReplay(t, source, parent)
	var rows []map[string]any
	for _, row := range panel.Cases {
		if row.Group != "relation" {
			continue
		}
		w := row.State.World
		x := handFrame{w.Pair.X.A, w.Pair.X.B, 0, 0}
		for _, arm := range []string{"B", "C"} {
			branch := replay.load(t)
			actual := interactionRun(t, branch, env, ports, row, arm, panel.At, nil, false)
			// Detached instrument reads quantify the operation already available
			// under its historical sensor contract. They occur after release and
			// are never supplied to the Brain's selection operation.
			values := map[string]k.CompositionReadout{}
			for key, q := range map[string][]k.NodeID{"Ordering": ports.Order, "Distance": ports.Distance} {
				read, ok := longMeasured(t, env.s, branch, q, x, env.z)
				if !ok {
					t.Fatal("known instrument fell outside the native readout contract", key)
				}
				values[key] = read
			}
			rows = append(rows, map[string]any{"id": row.ID, "arm": arm,
				"expected_order": w.Pair.WantO, "expected_distance": w.Pair.WantD,
				"operands": x[:2], "meters": values, "first_release": actual.Actual,
				"current_context_resolution": actual.Composition})
		}
	}
	if len(rows) != 8 {
		t.Fatal("missing frozen numeric relations")
	}
	s1Write(t, filepath.Join(out, "numeric-calibration.json"), rows)
}

func interactionHistoryPanel(t *testing.T) []dcSingle {
	t.Helper()
	var cases []dcSingle
	s1Read(t, filepath.Join(os.Getenv("DC_FIX"), "first-output.json"), &cases)
	if len(cases) != 804 {
		t.Fatal("historical single-cycle panel changed", len(cases))
	}
	return cases
}

func interactionHistory(t *testing.T, r *BrainRuntime, env thoughtEnv, at time.Time, cases []dcSingle, out, name string) {
	t.Helper()
	revision := r.LastSequence()
	var answers []dcAnswer
	correct := 0
	for _, row := range cases {
		read := r.activation.PreviewLearnedPopulation(row.Trace, at)
		answer := dcMeter(t, r, env.s, env.z, row, read)
		if answer.Correct {
			correct++
		}
		answers = append(answers, answer)
	}
	if r.LastSequence() != revision {
		t.Fatal("historical previews mutated the runtime revision")
	}
	s1Write(t, filepath.Join(out, name+".json"), answers)
	t.Logf("%s: %d/%d at %s (rev %d)", name, correct, len(cases), at, revision)
}

func TestHorizonInteractionInterference(t *testing.T) {
	_, out, parent, env, ports := sensorAuditSetup(t)
	root := os.Getenv("HORIZON_SENSOR_EDUCATION")
	source := filepath.Join(root, "observed-action", "checkpoint.json")
	trained := l1Load(t, source)
	foundation := parent.activation.SnapshotState()
	immediate := trained.activation.SnapshotState()
	reference := u2Snapshot(t, trained)
	now := propTime(trained).Add(100 * time.Millisecond)
	future := propTime(parent).Add(100*5*time.Minute + 25*time.Hour)
	cases := interactionHistoryPanel(t)
	metrics := filepath.Join(out, "history")
	s1Check(t, os.MkdirAll(metrics, 0700))
	for _, mode := range []struct {
		name   string
		at     time.Time
		mutate func(*a.StateSnapshot)
	}{
		{"immediate", now, func(_ *a.StateSnapshot) {}},
		{"parent-activity-only", now, func(s *a.StateSnapshot) { s.InternalState = foundation.InternalState }},
		{"parent-confidence-only", now, func(s *a.StateSnapshot) { s.InternalConfidence = foundation.InternalConfidence }},
		{"parent-activity-and-confidence", now, func(s *a.StateSnapshot) {
			s.InternalState, s.InternalConfidence = foundation.InternalState, foundation.InternalConfidence
		}},
		{"parent-recurrent-context", now, func(s *a.StateSnapshot) { s.ContextState = foundation.ContextState }},
		{"observation-aligned-clock", immediate.ObservationPrediction.At.Add(100 * time.Millisecond), func(_ *a.StateSnapshot) {}},
		{"future-clock-only", future.Add(time.Second), func(_ *a.StateSnapshot) {}},
	} {
		state := immediate
		mode.mutate(&state)
		trained.activation.RestoreState(state)
		interactionHistory(t, trained, env, mode.at, cases, metrics, mode.name)
	}
	trained.activation.RestoreState(immediate)
	if u2Snapshot(t, trained) != reference {
		t.Fatal("state intervention escaped the test snapshot")
	}
	passive := l1Load(t, source)
	passive.settleMemoryTimeLocked(future)
	interactionHistory(t, passive, env, future.Add(time.Second), cases, metrics, "future-native-memory-only")
	var factual []sensorEducationEpisode
	s1Read(t, filepath.Join(root, "factual-experience.json"), &factual)
	for _, stage := range []struct {
		name string
		at   time.Time
	}{{"immediate-other-observation", factual[len(factual)-1].At.Add(2 * time.Second)}, {"future-other-observation", future}} {
		branch := l1Load(t, source)
		_, _, err := branch.Process(Event{ID: "horizon-interaction-" + stage.name, EpisodeID: "disjoint-apparatus",
			Timestamp: stage.at, ResetContext: true, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{ports.Local[7]}}})
		s1Check(t, err)
		interactionHistory(t, branch, env, stage.at.Add(time.Second), cases, metrics, stage.name)
		s1Write(t, filepath.Join(metrics, stage.name+"-state.json"), branch.activation.SnapshotState())
	}
	var panel interactionPanel
	s1Read(t, filepath.Join(out, "panel-observed-action.json"), &panel)
	for _, arm := range []string{"A", "B", "C"} {
		branch := l1Load(t, source)
		sample := panel.Cases[0]
		if sample.Group != "seen" {
			t.Fatal("interference probe must use the frozen exposed observation")
		}
		interactionRun(t, branch, env, ports, sample, arm, panel.At, nil, false)
		interactionHistory(t, branch, env, panel.At.Add(100*time.Millisecond), cases, metrics, "post-cycle-"+arm)
		s1Write(t, filepath.Join(metrics, "post-cycle-"+arm+"-state.json"), branch.activation.SnapshotState())
	}
	s1Write(t, filepath.Join(metrics, "entry-states.json"), map[string]any{"parent": foundation, "observed-action": immediate})
}

func TestHorizonInteractionConsumption(t *testing.T) {
	_, out, _, env, ports := sensorAuditSetup(t)
	source := filepath.Join(os.Getenv("HORIZON_SENSOR_EDUCATION"), "observed-action", "checkpoint.json")
	parent := l1Load(t, source)
	replay := newSensorAuditReplay(t, source, parent)
	var panel interactionPanel
	s1Read(t, filepath.Join(out, "panel-observed-action.json"), &panel)
	var results []map[string]any
	for _, obs := range panel.Cases {
		if obs.Group != "seen" {
			continue
		}
		for _, channel := range []string{"forecast", a.DCUse} {
			branch := replay.load(t)
			at := panel.At
			input := interactionActualInput(t, ports, obs, at, branch.composition)
			interactionPerceive(t, branch, input, at)
			id := "composition-" + obs.ID + "-" + channel
			read, err := branch.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: at,
				ResetContext: true, Cycles: 1, NeuralTrace: obs.State.Input, TrackContribution: channel})
			s1Check(t, err)
			actual := u2Execute(t, env, branch, ports, obs.State.World, u2Choice(ports, read.PredictionAssessment), read.PredictionAssessment)
			state := branch.activation.SnapshotState()
			pending, present := state.Pending[id]
			consumed := []k.NodeID(nil)
			if actual.Choice >= 0 {
				consumed = actual.Assessment.NodeIDs
			}
			ack := present && len(consumed) > 0 && branch.activation.ConfirmedConsumption(id, consumed)
			row := map[string]any{"case": obs.ID, "channel": channel, "pending": pending, "pending_exists": present,
				"capture": branch.activation.DCReport(), "acknowledged": ack, "actual": actual, "consumed": consumed,
				"readout": read.Composition}
			if ack {
				if channel == "forecast" {
					witness := branch.brain.Patterns.CreditWitness(state.ObservationPrediction.Patterns, consumed)
					if len(witness) == 0 || !slices.Equal(witness, pending.Group.Patterns) {
						t.Fatal("forecast endpoint does not bind the consumed pattern")
					}
					removed := sensorAuditRemoveWitness(branch, sensorAuditProbe{Forecast: state.ObservationPrediction,
						Injected: state.ObservationPrediction.Source, Witness: witness})
					row["action_without_pattern_witness"] = u2Choice(ports, removed)
				}
				feedback := Event{ID: id + "-actual-feedback", EpisodeID: id + "-effect", ResetContext: true, Cycles: 1,
					Timestamp: at.Add(time.Second), NeuralTrace: u2Feedback("D", actual), ObservedFeedbackTo: id,
					ConsumedPopulation: ports.Cue}
				_, _, rejected := branch.Process(feedback)
				if rejected == nil {
					t.Fatal("mismatched action unexpectedly accepted")
				}
				feedback.ConsumedPopulation = consumed
				_, _, err = branch.Process(feedback)
				s1Check(t, err)
				feedback.ID += "-repeat"
				feedback.Timestamp = at.Add(2 * time.Second)
				_, _, duplicate := branch.Process(feedback)
				if duplicate == nil {
					t.Fatal("duplicated real observation applied consequence twice")
				}
				_, remaining := branch.activation.SnapshotState().Pending[id]
				row["bound"] = !remaining
				row["wrong_receipt"] = rejected.Error()
				row["repeat_receipt"] = duplicate.Error()
				var committed []k.PatternID
				for _, p := range branch.brain.Patterns.All() {
					for _, e := range p.Evidence {
						if e.ExperienceID == id+"-actual-feedback" {
							committed = append(committed, p.ID)
						}
					}
				}
				slices.Sort(committed)
				row["new_consequence_patterns"] = committed
			}
			results = append(results, row)
		}
	}
	if len(results) != 12 {
		t.Fatal("missing registered consumption probes")
	}
	s1Write(t, filepath.Join(out, "composition-consequences.json"), results)
}

func BenchmarkHorizonInteraction(b *testing.B) {
	root, out := os.Getenv("P2_GROUNDED"), os.Getenv("P2_NATIVE_OUT")
	if root == "" || out == "" {
		b.Skip("requires authentic checkpoint and frozen panel")
	}
	data, err := os.ReadFile(filepath.Join(out, "panel-parent.json"))
	compositionCheck(b, err)
	var panel interactionPanel
	compositionCheck(b, json.Unmarshal(data, &panel))
	data, err = os.ReadFile(os.Getenv("P2_PORTS"))
	compositionCheck(b, err)
	var ports cwPort
	compositionCheck(b, json.Unmarshal(data, &ports))
	row, at := panel.Cases[0], panel.At
	makeBranch := func(b *testing.B) *BrainRuntime {
		r := NewBrainRuntime(k.NewBrain())
		compositionCheck(b, r.RestoreCheckpoint(root))
		in := interactionActualInput(b, ports, row, at, r.composition)
		_, err := r.ObserveCompositionInput(CompositionPerception{ID: "interaction-benchmark-perception",
			Source: "current-apparatus-analog-and-relay", Input: in}, at)
		compositionCheck(b, err)
		return r
	}
	for _, name := range []string{"A_process", "B_cognitive", "B_cognitive_traced", "V6_read", "V6_activation", "Recurrent_support", "Assessment"} {
		b.Run(name, func(b *testing.B) {
			r := makeBranch(b)
			read, err := r.compositionReadoutLocked(at)
			compositionCheck(b, err)
			example := Event{ID: "interaction-benchmark-warmup", EpisodeID: "independent-observation", ResetContext: true,
				Timestamp: at, Cycles: 1, NeuralTrace: row.State.Input}
			_, _, err = r.Process(example)
			compositionCheck(b, err)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				ev := example
				ev.ID = "interaction-bench-" + strconv.Itoa(i)
				switch name {
				case "A_process":
					_, _, err := r.Process(ev)
					compositionCheck(b, err)
				case "B_cognitive":
					_, err := r.CognitiveProcess(ev)
					compositionCheck(b, err)
				case "B_cognitive_traced":
					r.activation.DCCT = a.NewDCTrace(ev.ID, false, nil)
					_, err := r.CognitiveProcess(ev)
					r.activation.DCCT = nil
					compositionCheck(b, err)
				case "V6_read":
					_, err := r.compositionReadoutLocked(at)
					compositionCheck(b, err)
				case "V6_activation":
					_, err := r.brain.CompositionActivation(*read)
					compositionCheck(b, err)
				case "Recurrent_support":
					channels := r.brain.Patterns.PredictRecurrent(ev.NeuralTrace, nil, at)
					r.brain.Patterns.ModulatePatterns(&channels, ev.NeuralTrace)
				case "Assessment":
					_ = r.activation.PredictionAssessment(at, r.dynamicsEncoding)
				}
			}
		})
	}
}

func TestHorizonInteractionActivityContract(t *testing.T) {
	_, out, parent, _, _ := sensorAuditSetup(t)
	base := u2Snapshot(t, parent)
	state := parent.composition
	input := k.CompositionInput{Words: state.Words, Scene: *state.Scene, Sequence: state.Sequence, RequiredPrecision: state.RequiredPrecision}
	read, err := parent.ReadComposition(input, input.Scene.ObservedAt)
	s1Check(t, err)
	if read.NResolution == nil || len(read.NResolution.Units) == 0 {
		t.Fatal("V6 checkpoint lacks a trained, executable continuation")
	}
	acts, err := parent.brain.CompositionActivation(read)
	s1Check(t, err)
	var saturated int
	for _, unit := range read.NResolution.Units {
		expected := .5 * (1 + math.Tanh(unit.Code))
		if actual, ok := acts[unit.Node]; !ok || actual != expected || actual < 0 || actual > 1 {
			t.Fatal("feature address or activation is inconsistent", unit.Node)
		}
		if expected == 0 || expected == 1 {
			saturated++
		}
	}
	invalid := []struct {
		name   string
		change func(*k.NValue)
	}{
		{"unregistered", func(x *k.NValue) { x.Node = 0 }},
		{"nonfinite", func(x *k.NValue) { x.Code = math.Inf(1) }},
	}
	for _, v := range invalid {
		altered := read
		resolution := *read.NResolution
		resolution.Units = slices.Clone(resolution.Units)
		v.change(&resolution.Units[0])
		altered.NResolution = &resolution
		if _, err := parent.brain.CompositionActivation(altered); err == nil {
			t.Fatal("inadmissible feature accepted", v.name)
		}
	}
	detachedCopy, err := parent.ReadComposition(input, input.Scene.ObservedAt)
	s1Check(t, err)
	if !reflect.DeepEqual(read, detachedCopy) || u2Snapshot(t, parent) != base {
		t.Fatal("numeric preview mutated the canonical Brain")
	}
	s1Write(t, filepath.Join(out, "activity-contract.json"), map[string]any{
		"readout": read, "activity": acts, "feature_exact_saturation": saturated,
		"negative_controls": fmt.Sprintf("%d/%d", len(invalid), len(invalid)), "identity_unchanged": true,
	})
}

func TestHorizonInteractionCheckpointCost(t *testing.T) {
	source, out, parent, env, ports := sensorAuditSetup(t)
	var panel interactionPanel
	s1Read(t, filepath.Join(out, "panel-parent.json"), &panel)
	replay := newSensorAuditReplay(t, source, parent)
	type stored struct {
		Bytes, Units, Edges, Patterns int
		Digest                        string
		Revision                      uint64
	}
	measure := func(r *BrainRuntime, arm string) stored {
		path := filepath.Join(t.TempDir(), arm+".json")
		s1Check(t, r.Checkpoint(path))
		data, err := os.ReadFile(path)
		s1Check(t, err)
		units := r.brain.Registry.Nodes()
		edges := 0
		for _, node := range units {
			edges += len(node.OutboundAll())
		}
		return stored{len(data), len(units), edges, len(r.brain.Patterns.All()),
			fmt.Sprintf("%x", sha256.Sum256(data)), r.LastSequence()}
	}
	results := map[string]stored{"entry": measure(parent, "entry")}
	for _, arm := range interactionArms {
		branch := replay.load(t)
		interactionRun(t, branch, env, ports, panel.Cases[0], arm, panel.At, nil, false)
		results[arm] = measure(branch, arm)
		if path := os.Getenv("HORIZON_INTERACTION_B_CHECKPOINT"); path != "" && arm == "B" {
			s1Check(t, branch.Checkpoint(path))
			data, err := os.ReadFile(path)
			s1Check(t, err)
			if fmt.Sprintf("%x", sha256.Sum256(data)) != results[arm].Digest {
				t.Fatal("recorded checkpoint differs from the measured one")
			}
			if u2Snapshot(t, l1Load(t, path)) != u2Snapshot(t, branch) {
				t.Fatal("recorded native state did not survive checkpoint recovery")
			}
		}
	}
	s1Write(t, filepath.Join(out, "checkpoint-cost.json"), results)
}

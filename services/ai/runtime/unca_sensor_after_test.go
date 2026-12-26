//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
)

// Run the previously frozen, natively solvable demand changes again with the
// educated state, presenting only the corresponding apparatus observations.
func TestUNCASensorFreshPairGate(t *testing.T) {
	_, out, _, env, ports := sensorAuditSetup(t)
	education, panelPath := os.Getenv("HORIZON_SENSOR_EDUCATION"), os.Getenv("HORIZON_SENSOR_PANEL")
	if education == "" || panelPath == "" {
		t.Fatal("requires the frozen audit panel and a diagnostic checkpoint")
	}
	path := filepath.Join(education, "observed-action", "checkpoint.json")
	parent := l1Load(t, path)
	replay := newSensorAuditReplay(t, path, parent)
	var panel []sensorAuditPair
	s1Read(t, panelPath, &panel)
	at := parent.activation.SnapshotState().ObservationPrediction.At.Add(time.Second)
	var rows []map[string]any
	for _, pair := range panel {
		if len(pair.Left.NativeFeasible) == 0 || len(pair.Right.NativeFeasible) == 0 ||
			!sensorAuditDisjoint(pair.Left.Ideal, pair.Right.Ideal) {
			continue
		}
		id := fmt.Sprintf("educated-frozen-%s-%02d", pair.Kind, pair.Index)
		left, right := pair.Left, pair.Right
		left.Input = ports.measured(left.World, ports.localized(left.World))
		right.Input = ports.measured(right.World, ports.localized(right.World))
		x := sensorAuditRead(t, replay.load(t), env, ports, left, id+"-L", at, nil)
		y := sensorAuditRead(t, replay.load(t), env, ports, right, id+"-R", at, nil)
		rows = append(rows, map[string]any{"kind": pair.Kind, "index": pair.Index,
			"left": left, "right": right, "left_result": x, "right_result": y,
			"correct": sensorAuditScore(left, x.Actual) && sensorAuditScore(right, y.Actual) && x.Actual.Executed != y.Actual.Executed})
	}
	if len(rows) != 13 {
		t.Fatal("frozen natively solvable subset differs", len(rows))
	}
	s1Write(t, filepath.Join(out, "fresh-pair-gate.json"), rows)
}

// Change only one runtime operand in an ephemeral readout experiment. The
// canonical Brain and the stored trained snapshot are both intact afterwards.
func TestUNCASensorTransientRetention(t *testing.T) {
	_, out, initial, env, _ := sensorAuditSetup(t)
	education := os.Getenv("HORIZON_SENSOR_EDUCATION")
	if education == "" {
		t.Fatal("requires the verified diagnostic checkpoints")
	}
	foundation := initial.activation.SnapshotState()
	var cases []dcSingle
	s1Read(t, filepath.Join(os.Getenv("DC_FIX"), "first-output.json"), &cases)
	for _, arm := range []string{"exposure", "observed-action"} {
		r := l1Load(t, filepath.Join(education, arm, "checkpoint.json"))
		snapshot := r.activation.SnapshotState()
		revision := u2Snapshot(t, r)
		now := propTime(r).Add(100 * time.Millisecond)
		var modes = []struct {
			name   string
			at     time.Time
			change func(*a.StateSnapshot)
		}{
			{"as-restored", now, func(_ *a.StateSnapshot) {}},
			{"parent-context", now, func(s *a.StateSnapshot) { s.ContextState = foundation.ContextState }},
			{"parent-activity", now, func(s *a.StateSnapshot) {
				s.InternalState = foundation.InternalState
				s.InternalConfidence = foundation.InternalConfidence
			}},
			{"observation-aligned-clock", snapshot.ObservationPrediction.At.Add(100 * time.Millisecond), func(_ *a.StateSnapshot) {}},
		}
		for _, mode := range modes {
			state := snapshot
			mode.change(&state)
			r.activation.RestoreState(state)
			var answers []dcAnswer
			for _, c := range cases {
				assessment := r.activation.PreviewLearnedPopulation(c.Trace, mode.at)
				answers = append(answers, dcMeter(t, r, env.s, env.z, c, assessment))
			}
			s1Write(t, filepath.Join(out, arm+"-"+mode.name+".json"), answers)
		}
		r.activation.RestoreState(snapshot)
		if revision != u2Snapshot(t, r) {
			t.Fatal("intervention modified the Brain")
		}
	}
}

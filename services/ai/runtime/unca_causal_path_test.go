//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

type causalPathRun struct {
	Trace      *a.DCTrace
	Forecast   *a.ObservationPrediction
	Assessment *k.PredictionAssessment
	Actual     u2Actual
}

func causalProducer(t *testing.T, cp string, event Event, trace *a.DCTrace) (*BrainRuntime, a.Result, *k.PredictionAssessment) {
	t.Helper()
	r := l1Load(t, cp)
	r.activation.DCCT = trace
	result, _, err := r.Process(event)
	s1Check(t, err)
	r.activation.DCCT = nil
	return r, result, r.activation.PredictionAssessment(event.Timestamp, r.dynamicsEncoding)
}

func TestUNCACausalPath(t *testing.T) {
	cp, out := os.Getenv("P2_GROUNDED"), os.Getenv("P2_NATIVE_OUT")
	if cp == "" || out == "" {
		t.Skip("requires recovered authentic parent")
	}
	u2Original(t)
	s1Check(t, os.MkdirAll(out, 0700))
	parent := l1Load(t, cp)
	env := u2Env(t, parent)
	var ports cwPort
	s1Read(t, os.Getenv("P2_PORTS"), &ports)
	donors := u2Donors(t, parent, ports)
	worlds := u2Worlds(t, env, parent, 7130001, 12)
	file, err := os.Create(filepath.Join(out, "causal-path.jsonl"))
	s1Check(t, err)
	write := json.NewEncoder(file)
	at := propTime(parent).Add(time.Second)
	first, end := 0, len(worlds)
	if interval := os.Getenv("UNCA_AUDIT_CASES"); interval != "" {
		count, err := fmt.Sscanf(interval, "%d:%d", &first, &end)
		if err != nil || count != 2 || first < 0 || first >= end || end > len(worlds) {
			t.Fatal("UNCA_AUDIT_CASES must select a half-open interval of original case indices")
		}
	}
	for index := first; index < end; index++ {
		world := worlds[index]
		id := fmt.Sprintf("causal-path-%02d", index)
		cue := u2Cue(ports, world, donors)
		event := Event{ID: id, EpisodeID: id, Timestamp: at, ResetContext: true, NeuralTrace: cue, Cycles: 1}
		tracked := event
		tracked.TrackContribution = a.DCUse
		legacy, result, q := causalProducer(t, cp, tracked, nil)
		legacyState := legacy.activation.SnapshotState()
		actual := u2Execute(t, env, legacy, ports, world, u2Choice(ports, q), q)

		trace := a.NewConvergingTrace(id)
		native, _, assessment := causalProducer(t, cp, event, trace)
		base := causalPathRun{trace, native.activation.SnapshotState().ObservationPrediction, assessment, actual}
		if !trace.Complete || len(trace.Frames) != 2 || !reflect.DeepEqual(q, assessment) ||
			!reflect.DeepEqual(base.Forecast, legacyState.ObservationPrediction) {
			t.Fatalf("tracking changed native producer or trace incomplete in %s: %v", id, trace.Issues)
		}
		rows := native.brain.Patterns.CPSPrepare(cue.Canonical(), nil, at)
		vector := k.CPSVector{}
		channels := rows.Resolve(cue.Canonical().Data, vector)
		native.brain.Patterns.ModulatePatterns(&channels, cue.Canonical())
		if !reflect.DeepEqual(channels.Credit, base.Forecast.Patterns) {
			t.Fatal("assessment did not read reconstructed support")
		}
		u2Record(t, write, map[string]any{
			"case": index, "kind": "base", "cue": cue, "base": base,
			"pending": legacyState.Pending[id], "legacy_emission": result.EmittedPopulation,
			"rows": rows, "support": vector, "channels": channels,
		})

		var all, stimulus, prediction []a.DCAddress
		relations := map[k.ConductedEdge][]a.DCAddress{}
		for _, pulse := range trace.Events {
			if pulse.Signed.V == 0 && pulse.Confidence.V == 0 {
				continue
			}
			address := pulse.Address
			all = append(all, address)
			relations[address.Edge] = append(relations[address.Edge], address)
			if address.Phase == "stimulus" {
				stimulus = append(stimulus, address)
			} else {
				prediction = append(prediction, address)
			}
		}
		cut := func(kind string, addresses []a.DCAddress, key int) {
			t.Helper()
			branch := a.NewDCTrace(id, false, nil)
			branch.Cuts = map[a.DCAddress]a.DCMode{}
			for _, addr := range addresses {
				branch.Cuts[addr] = a.DCBoth
			}
			r, _, out := causalProducer(t, cp, event, branch)
			for _, addr := range addresses {
				if addr.K > len(branch.Events) || branch.Events[addr.K-1].Address != addr ||
					branch.Events[addr.K-1].Signed.V != 0 || branch.Events[addr.K-1].Confidence.V != 0 {
					t.Fatal("intervention did not cut exact native pulse", addr)
				}
			}
			x := r.activation.SnapshotState().ObservationPrediction
			z := u2Execute(t, env, r, ports, world, u2Choice(ports, out), out)
			u2Record(t, write, map[string]any{"case": index, "kind": kind, "addresses": addresses, "key": key,
				"forecast": x, "assessment": out, "actual": z, "issues": branch.Issues,
				"activation": branch.Frames[0].Field})
		}
		cut("all", all, 0)
		cut("stimulus", stimulus, 0)
		cut("prediction", prediction, 0)
		for _, edge := range legacyState.Pending[id].Group.Edges {
			edge.Lag = 0
			if addresses := relations[edge]; len(addresses) > 0 {
				cut("bound-relation", addresses, 0)
			}
		}

		// The first three cases cover the three inherited antecedents. Score
		// all nonzero producer events and all convergent producer groups here.
		if index < len(donors) {
			var keys []int
			for key, group := range trace.Groups {
				if group.Mode == a.DCBoth && trace.Events[group.Members[0]-1].Address.Phase == "stimulus" &&
					(key > 0 || len(group.Members) > 1) {
					keys = append(keys, key)
				}
			}
			slices.Sort(keys)
			for _, key := range keys {
				group := trace.Groups[key]
				var addresses []a.DCAddress
				for _, member := range group.Members {
					addresses = append(addresses, trace.Events[member-1].Address)
				}
				cut("group", addresses, key)
			}
			// Also test deliveries made during the prediction operation itself.
			for _, address := range prediction {
				cut("prediction-single", []a.DCAddress{address}, 0)
			}
		}

		// Interventions below keep the neural propagation state fixed and
		// remove only the named read operand. No credit is bound in them.
		selectedCredit := maps.Clone(base.Forecast.Patterns)
		for _, pattern := range native.brain.Patterns.CreditWitness(selectedCredit, assessment.NodeIDs) {
			credit := maps.Clone(selectedCredit)
			delete(credit, pattern)
			without := native.brain.AssessObservedPrediction(cue.Stimulus[0], credit, base.Forecast.Prediction)
			u2Record(t, write, map[string]any{"case": index, "kind": "without-assessment-row", "pattern": pattern, "assessment": without})
		}
		without := native.brain.AssessObservedPrediction(cue.Stimulus[0], nil, base.Forecast.Prediction)
		u2Record(t, write, map[string]any{"case": index, "kind": "without-assessment-credit", "assessment": without})
		for _, test := range []struct {
			name string
			ctrl a.CPSControl
		}{
			{"preview-no-support", a.CPSControl{EmptyRecurrent: true}},
			{"preview-no-modulation", a.CPSControl{SkipModulation: true}},
			{"preview-unchanged", a.CPSControl{}},
		} {
			d := a.NewDCTrace(id, false, nil)
			d.CPSControl = &test.ctrl
			native.activation.DCCT = d
			preview := native.activation.PreviewLearnedPopulation(cue, at.Add(time.Nanosecond))
			native.activation.DCCT = nil
			u2Record(t, write, map[string]any{"case": index, "kind": test.name, "credit": d.PreviewCredit, "assessment": preview})
		}
		t.Logf("case %d: %d pulses, %d recurrent rows, released %d", index, len(all), len(channels.Credit), actual.Choice)
	}
	s1Check(t, file.Close())
}

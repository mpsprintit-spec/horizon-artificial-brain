//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// Validate the existing single-pass DCCT from physical pulse cut to real
// dispatch. Previously learned ordered support stays present in both branches.
func TestUNCASensorPulseCuts(t *testing.T) {
	_, out, _, env, ports := sensorAuditSetup(t)
	education := os.Getenv("HORIZON_SENSOR_EDUCATION")
	if education == "" {
		t.Fatal("requires education checkpoints")
	}
	path := filepath.Join(education, "observed-action", "checkpoint.json")
	parent := l1Load(t, path)
	replay := newSensorAuditReplay(t, path, parent)
	var episodes []sensorEducationEpisode
	s1Read(t, filepath.Join(education, "factual-experience.json"), &episodes)
	at := episodes[len(episodes)-1].At.Add(2 * time.Second)
	var records []map[string]any
	for _, index := range []int{0, 1, 3} {
		ep := episodes[index]
		row := sensorAuditState{World: ep.Actual.World, Input: ep.Before}
		id := fmt.Sprintf("sensor-pulse-cut-%02d", index)
		factual := a.NewDCTrace(id, false, nil)
		base := sensorAuditRead(t, replay.load(t), env, ports, row, id, at, factual)
		if !factual.Complete {
			t.Fatal(factual.Issues)
		}
		if len(base.Assessment.Alternatives) == 0 {
			t.Fatal("no learned alternative on declared exposure")
		}
		var all, prediction []int
		var inputOrigin int
		for _, pulse := range factual.Events {
			if pulse.Signed.V == 0 && pulse.Confidence.V == 0 {
				continue
			}
			addr := pulse.Address
			all = append(all, addr.K)
			if addr.Phase == "prediction" {
				prediction = append(prediction, addr.K)
			}
			if inputOrigin == 0 && addr.Phase == "stimulus" && addr.Step < len(row.Input.Context)+len(row.Input.Data) &&
				addr.Step >= len(row.Input.Context) {
				inputOrigin = addr.K
			}
		}
		groups := []a.DCGroup{}
		names := []string{}
		register := func(name string, members []int) {
			if len(members) == 0 {
				return
			}
			for _, group := range groups {
				if slices.Equal(group.Members, members) {
					return
				}
			}
			names = append(names, name)
			groups = append(groups, a.DCGroup{Members: members, Mode: a.DCBoth})
		}
		if inputOrigin > 0 {
			register("first-sensor-pulse", []int{inputOrigin})
		}
		if len(prediction) > 0 {
			register("first-prediction-pulse", prediction[:1])
		}
		register("all-prediction-pulses", prediction)
		register("all-nonzero-pulses", all)
		trace := a.NewDCTrace(id, true, groups)
		estimated := sensorAuditRead(t, replay.load(t), env, ports, row, id, at, trace)
		if !trace.Complete || trace.Assessment == nil || !reflect.DeepEqual(base.Assessment, estimated.Assessment) {
			t.Fatal("DCCT observation changed the actual assessment", trace.Issues)
		}
		for n, group := range groups {
			cut := a.NewDCTrace(id, false, nil)
			cut.Cuts = map[a.DCAddress]a.DCMode{}
			addresses := []a.DCAddress{}
			for _, member := range group.Members {
				address := factual.Events[member-1].Address
				cut.Cuts[address] = a.DCBoth
				addresses = append(addresses, address)
			}
			oracle := sensorAuditRead(t, replay.load(t), env, ports, row, id, at, cut)
			for address := range cut.Cuts {
				if address.K > len(cut.Events) || cut.Events[address.K-1].Address != address ||
					cut.Events[address.K-1].Signed.V != 0 || cut.Events[address.K-1].Confidence.V != 0 {
					t.Fatal("cut did not address the native pulse", address)
				}
			}
			key := -n - 1
			expect := estimated.Assessment.Clone()
			for _, contrast := range trace.Assessment.Selections {
				if contrast.Key == key {
					expect.NodeIDs = contrast.Selected
					expect.Confidence = contrast.Confidence
				}
			}
			if !reflect.DeepEqual(base.Forecast.Patterns, oracle.Forecast.Patterns) {
				t.Fatal("pattern support changed during a physical pulse-only cut")
			}
			errorMax, deltaMax := 0., 0.
			for i, alternative := range base.Assessment.Alternatives {
				score := trace.Assessment.Scores[i]
				delta := score.V - k.PredictionPopulationScore(alternative.NodeIDs, func(id k.NodeID) float64 {
					return oracle.Forecast.Prediction[id]
				})
				errorMax = max(errorMax, math.Abs(delta-score.D[key]))
				deltaMax = max(deltaMax, math.Abs(delta))
			}
			if errorMax > 1e-10 || !slices.Equal(expect.NodeIDs, oracle.Assessment.NodeIDs) || u2Choice(ports, expect) != oracle.Actual.Choice {
				t.Fatal("DCCT did not reproduce physical cut", index, n, errorMax)
			}
			records = append(records, map[string]any{
				"case": index, "name": names[n], "key": key, "group": group, "addresses": addresses,
				"factual": base.Actual, "oracle": oracle.Actual, "estimated": expect, "score_delta": deltaMax,
				"score_error": errorMax, "decision_changed": !slices.Equal(base.Assessment.NodeIDs, oracle.Assessment.NodeIDs),
				"executed_action_changed": base.Actual.Executed != oracle.Actual.Executed,
			})
		}
	}
	s1Write(t, filepath.Join(out, "physical-pulse-cuts.json"), records)
	t.Logf("matched %d pulse cuts through real dispatch", len(records))
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

func TestHorizonEndToEndSensorDecision(t *testing.T) {
	base, out := os.Getenv("HORIZON_PHASE4_SENSOR_PARENT"), os.Getenv("HORIZON_PHASE4_DECISION_OUT")
	if base == "" || out == "" {
		t.Skip("requires the checkpoint shared with the comparison arm")
	}
	for _, variant := range []string{"raw", "edge"} {
		t.Run(variant, func(t *testing.T) {
			t.Parallel()
			dir := filepath.Join(out, variant)
			s1Check(t, os.MkdirAll(dir, 0700))
			parent := filepath.Join(base, variant, "revised-final.json")
			brain := uncaLoad(t, parent)
			at := brain.nowLocked()
			walPath := filepath.Join(dir, "decision.wal")
			wal := creditOpen(t, walPath, brain)
			type scene struct {
				family string
				fields []SensorField
			}
			spatial := scene{"spatial", []SensorField{
				{FieldID: "x0", GroupID: "array", Kind: "integration-decision-spatial", Coordinates: []float64{-.65}},
				{FieldID: "x1", GroupID: "array", Kind: "integration-decision-spatial", Coordinates: []float64{.65}},
			}}
			temporal := scene{"temporal", []SensorField{
				{FieldID: "t0", GroupID: "window", Kind: "integration-decision-temporal", TemporalOffsetNS: -30_000_000, TemporalScaleNS: 10_000_000},
				{FieldID: "t1", GroupID: "window", Kind: "integration-decision-temporal", TemporalOffsetNS: -10_000_000, TemporalScaleNS: 10_000_000},
			}}
			observe := func(id string, fields []SensorField) CognitiveInterpretation {
				at = at.Add(time.Second)
				brain.SetClock(NewFixedClock(at))
				sensor := idtSensor(id, at)
				sensor.Modality = "integration-decision"
				sensor.Fields = fields
				read, err := brain.ProcessSensorObservation(sensor)
				s1Check(t, err)
				return read
			}
			makeScene := func(c scene, first float64, noOrder, extra bool) []SensorField {
				fields := slices.Clone(c.fields)
				fields[0].Values, fields[1].Values = []float64{first}, []float64{-first}
				if noOrder {
					fields[0].Coordinates, fields[1].Coordinates = nil, nil
					fields[0].TemporalOffsetNS = fields[1].TemporalOffsetNS
				}
				if extra {
					fields = append(fields, idtField("aux", "integration-decision-auxiliary", .7))
				}
				return fields
			}
			var rows []map[string]any
			for _, c := range []scene{spatial, temporal} {
				target := map[float64][]k.NodeID{}
				read := func(id string, first float64, noOrder, extra bool) []k.NodeID {
					observe(id, makeScene(c, first, noOrder, extra))
					thought, err := brain.CognitiveThink(1)
					s1Check(t, err)
					answer, err := brain.InterpretCognitive(thought, Observation{})
					s1Check(t, err)
					return answer.Answer.NodeIDs
				}
				for _, first := range []float64{-.8, .8} {
					target[first] = idtPopulation(observe(fmt.Sprintf("%s-outcome-calibration-%.1f", c.family, first), []SensorField{
						idtField("consequence-meter", "integration-decision-outcome-"+c.family, first),
					}))
				}
				for _, first := range []float64{-.8, .8} {
					answer := read(fmt.Sprintf("%s-before-%.1f", c.family, first), first, false, false)
					rows = append(rows, map[string]any{"family": c.family, "case": "before-education", "first": first, "answer": answer, "expected": target[first], "selected_expected": slices.Equal(answer, target[first])})
				}
				for repetition := 0; repetition < 5; repetition++ {
					for _, first := range []float64{-.8, .8} {
						id := fmt.Sprintf("%s-education-%d-%.1f", c.family, repetition, first)
						observe(id+"-scene", makeScene(c, first, false, false))
						trace := brain.activation.SnapshotState().LastTrace
						outcome := observe(id+"-consequence", []SensorField{
							idtField("consequence-meter", "integration-decision-outcome-"+c.family, first),
						})
						at = at.Add(time.Second)
						_, err := brain.LearnExperience(learning.Experience{
							ExperienceID: id, Source: "instrumented-fixture", Weight: .9, Confidence: .9, LearningVersion: 2,
							NeuralSequence: [][]k.NodeID{trace.Stimulus[0], idtPopulation(outcome)},
							NeuralData:     trace.Data,
						}, at)
						s1Check(t, err)
					}
				}
				for _, probe := range []struct {
					name           string
					noOrder, extra bool
				}{
					{"repeat-new-sample", false, false}, {"irrelevant-addition", false, true}, {"order-ablated", true, false},
				} {
					for _, first := range []float64{-.8, .8} {
						answer := read(fmt.Sprintf("%s-%s-%.1f", c.family, probe.name, first), first, probe.noOrder, probe.extra)
						rows = append(rows, map[string]any{"family": c.family, "case": probe.name, "first": first, "answer": answer, "expected": target[first], "selected_expected": slices.Equal(answer, target[first])})
					}
				}
			}
			final := filepath.Join(dir, "decision-final.json")
			discoveryCheckpoint(t, brain, final, at)
			brain.SetEventLog(nil)
			s1Check(t, wal.Close())
			s1Write(t, filepath.Join(dir, "decision.json"), map[string]any{"measurements": rows, "lessons_per_family": 10})
			s1Write(t, filepath.Join(dir, "replay.json"), phase2Replay(t, parent, final, walPath))
		})
	}
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"maps"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

type integrationSensorRead struct {
	Cue        *k.ObservationTrace      `json:"cue"`
	Activation map[k.NodeID]float64     `json:"activation"`
	Confidence map[k.NodeID]float64     `json:"activation_confidence"`
	Answer     Answer                   `json:"answer"`
	Sensory    k.SensoryExperienceTrace `json:"stored_measurement"`
	Thought    *k.PredictionAssessment  `json:"thought"`
}

func integrationReadSensor(t *testing.T, checkpoint string, sensor SensorObservation) integrationSensorRead {
	t.Helper()
	brain := uncaLoad(t, checkpoint)
	brain.SetClock(NewFixedClock(sensor.Timestamp))
	result, err := brain.ProcessSensorObservation(sensor)
	s1Check(t, err)
	cue := brain.activation.SnapshotState().LastTrace
	trace, found := brain.brain.LastSensoryTrace(sensor.Source, sensor.Modality)
	if !found || trace.SampleID != sensor.SampleID {
		t.Fatal("adapter input did not reach the stored sensory trace")
	}
	thought, err := brain.CognitiveThink(2)
	s1Check(t, err)
	return integrationSensorRead{cue, result.State.Activations, result.State.Confidence, result.Answer, trace, thought.ThoughtAssessment}
}

func TestHorizonEndToEndSensorInformationAudit(t *testing.T) {
	parents, out := os.Getenv("HORIZON_PHASE4_SENSOR_PARENT"), os.Getenv("HORIZON_PHASE4_SENSOR_OUT")
	if parents == "" || out == "" {
		t.Skip("requires reproducible calibrated checkpoint inputs")
	}
	for _, variant := range []string{"raw", "edge"} {
		t.Run(variant, func(t *testing.T) {
			t.Parallel()
			dir := filepath.Join(out, variant)
			s1Check(t, os.MkdirAll(dir, 0700))
			brain := uncaLoad(t, filepath.Join(parents, variant, "revised-final.json"))
			at := brain.nowLocked()
			fields := []SensorField{
				{FieldID: "pixel-0", GroupID: "array", Kind: "integration-audit-amplitude", Values: []float64{.81}, Coordinates: []float64{-.75}, TemporalOffsetNS: -40_000_000, TemporalScaleNS: 10_000_000},
				{FieldID: "pixel-1", GroupID: "array", Kind: "integration-audit-amplitude", Values: []float64{-.81}, Coordinates: []float64{.75}, TemporalOffsetNS: -20_000_000, TemporalScaleNS: 10_000_000},
			}
			makeSensor := func(id string, at time.Time) SensorObservation {
				sensor := idtSensor(id, at)
				sensor.Modality = "integration-audit-array"
				sensor.Source = "array-1"
				sensor.Provenance.CalibrationID = "calibration-1"
				sensor.Fields = fields
				return sensor.Clone()
			}
			for index, field := range fields {
				at = at.Add(time.Second)
				sensor := makeSensor("calibration-"+field.FieldID, at)
				sensor.Fields = sensor.Fields[index : index+1]
				_, err := brain.ProcessSensorObservation(sensor)
				s1Check(t, err)
			}
			makeFlat := func(id string, at time.Time) SensorObservation {
				sensor := makeSensor(id, at)
				sensor.Fields = nil
				sensor.ChannelStates = []float64{.81, -.81}
				sensor.SpatialCoordinates = []float64{-.75, .75}
				return sensor
			}
			// Seed all compared flat prototypes on the same checkpoint. Fresh
			// copies could otherwise coincidentally assign the same new IDs
			// to distinct vectors, producing a false collision.
			for i, change := range []func(*SensorObservation){
				func(*SensorObservation) {},
				func(s *SensorObservation) { slices.Reverse(s.ChannelStates) },
				func(s *SensorObservation) { slices.Reverse(s.SpatialCoordinates) },
				func(s *SensorObservation) { s.Confidence = 0 },
			} {
				at = at.Add(time.Second)
				sensor := makeFlat(fmt.Sprintf("flat-calibration-%d", i), at)
				change(&sensor)
				_, err := brain.ProcessSensorObservation(sensor)
				s1Check(t, err)
			}
			checkpoint := filepath.Join(dir, "calibrated.json")
			discoveryCheckpoint(t, brain, checkpoint, at)
			at = at.Add(time.Second)
			base := makeSensor("measurement", at)
			flat := makeFlat("measurement", at)
			control := integrationReadSensor(t, checkpoint, base)
			flatControl := integrationReadSensor(t, checkpoint, flat)
			cases := []struct {
				name     string
				flat     bool
				relevant bool
				change   func(*SensorObservation)
			}{
				{"field-array-order", false, false, func(s *SensorObservation) { slices.Reverse(s.Fields) }},
				{"value-exchange", false, true, func(s *SensorObservation) {
					s.Fields[0].Values, s.Fields[1].Values = s.Fields[1].Values, s.Fields[0].Values
				}},
				{"position-exchange", false, true, func(s *SensorObservation) {
					s.Fields[0].Coordinates, s.Fields[1].Coordinates = s.Fields[1].Coordinates, s.Fields[0].Coordinates
				}},
				{"capture-time-exchange", false, true, func(s *SensorObservation) {
					s.Fields[0].TemporalOffsetNS, s.Fields[1].TemporalOffsetNS = s.Fields[1].TemporalOffsetNS, s.Fields[0].TemporalOffsetNS
				}},
				{"source-exchange", false, false, func(s *SensorObservation) { s.Source = "array-2" }},
				{"confidence-drop", false, false, func(s *SensorObservation) { s.Confidence = 0 }},
				{"calibration-exchange", false, false, func(s *SensorObservation) { s.Provenance.CalibrationID = "calibration-2" }},
				{"irrelevant-field", false, false, func(s *SensorObservation) {
					s.Fields = append(s.Fields, idtField("auxiliary", "integration-audit-aux", .63))
				}},
				{"flat-value-exchange", true, true, func(s *SensorObservation) { slices.Reverse(s.ChannelStates) }},
				{"flat-position-exchange", true, true, func(s *SensorObservation) { slices.Reverse(s.SpatialCoordinates) }},
				{"flat-confidence-drop", true, false, func(s *SensorObservation) { s.Confidence = 0 }},
			}
			rows := make([]map[string]any, 0, len(cases))
			for _, item := range cases {
				sensor, reference := base.Clone(), control
				if item.flat {
					sensor, reference = flat.Clone(), flatControl
				}
				item.change(&sensor)
				probe := integrationReadSensor(t, checkpoint, sensor)
				row := map[string]any{
					"case": item.name, "task_requires_distinction": item.relevant, "probe": probe,
					"same_cue":                reflect.DeepEqual(reference.Cue, probe.Cue),
					"same_activation":         maps.Equal(reference.Activation, probe.Activation),
					"same_confidence":         maps.Equal(reference.Confidence, probe.Confidence),
					"same_answer":             reflect.DeepEqual(reference.Answer, probe.Answer),
					"same_thought":            reflect.DeepEqual(reference.Thought, probe.Thought),
					"same_stored_measurement": reflect.DeepEqual(reference.Sensory, probe.Sensory),
				}
				if item.name == "value-exchange" {
					// Probe scoring only. The sign at x < 0 is never sent to Brain.
					leftValue := func(observation SensorObservation) float64 {
						for _, field := range observation.Fields {
							if field.Coordinates[0] < 0 {
								return field.Values[0]
							}
						}
						t.Fatal("fixture is missing the left sensor")
						return 0
					}
					row["expected_left_value_before"] = leftValue(base)
					row["expected_left_value_after"] = leftValue(sensor)
				}
				t.Logf("%s cue=%v activation=%v confidence=%v answer=%v thought=%v stored=%v", item.name, row["same_cue"], row["same_activation"], row["same_confidence"], row["same_answer"], row["same_thought"], row["same_stored_measurement"])
				rows = append(rows, row)
			}
			s1Write(t, filepath.Join(dir, "sensor-information.json"), map[string]any{"typed_control": control, "flat_control": flatControl, "pairs": rows})
		})
	}
}

package runtime

import (
	"fmt"
	"reflect"
	"testing"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestFlatSensorFeedbackUsesMeasurementIdentity(t *testing.T) {
	at := time.Date(2026, 10, 20, 4, 0, 0, 0, time.UTC)
	sample := func(id, episode, source string, axis int, at time.Time) SensorObservation {
		values := make([]float64, 8)
		values[axis] = 1
		return SensorObservation{
			Modality: "vision", Source: source, SampleID: id, SessionID: episode, Timestamp: at,
			ChannelStates: values, Confidence: .9, Provenance: SensorProvenance{Adapter: "numeric-sensor"},
		}
	}
	r := NewBrainRuntime(knowledge.NewBrain())
	var target []knowledge.NodeID
	for episode := 0; episode < 10; episode++ {
		session := fmt.Sprintf("flat-%d", episode)
		for axis := 0; axis < 2; axis++ {
			input := sample(fmt.Sprintf("%s-%d", session, axis), session, "meter", axis, at)
			output, err := r.ProcessSensorObservation(input)
			if err != nil {
				t.Fatal(err)
			}
			if axis == 1 {
				target = output.GroundedRepresentations[0].Population
			}
			at = at.Add(time.Second)
		}
	}
	path := orderedSave(t, r)
	for _, trial := range []struct {
		source string
		axis   int
	}{
		{"meter", 2},
		{"other-meter", 2},
		{"other-meter", 1},
	} {
		t.Run(fmt.Sprintf("%s-%d", trial.source, trial.axis), func(t *testing.T) {
			copy := orderedFixtureClone(t, path)
			if _, err := copy.ProcessSensorObservation(sample("probe", "probe", "meter", 0, at)); err != nil {
				t.Fatal(err)
			}
			out, err := copy.ProcessSensorObservation(sample("probe-actual", "probe", trial.source, trial.axis, at.Add(time.Second)))
			if err != nil {
				t.Fatal(err)
			}
			isSameProjection := reflect.DeepEqual(target, out.GroundedRepresentations[0].Population)
			if trial.axis == 1 && !isSameProjection {
				t.Fatal("fixture did not exercise the shared projection")
			}
			trace, ok := copy.brain.LastSensoryTrace(trial.source, "vision")
			if !ok || (trace.PredictionError > 0) != (trial.source == "meter") {
				t.Fatalf("unexpected measurement evidence: exists=%t E=%g", ok, trace.PredictionError)
			}
			t.Logf("E=%.10f same_projection=%t", trace.PredictionError, isSameProjection)
		})
	}
}

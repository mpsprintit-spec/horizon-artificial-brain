package knowledge

import "time"

// ObservedMeasurement carries the actual activity of one complete sensor field.
// A zero entry identifies a previously measured member absent from this sample.
type ObservedMeasurement struct {
	CapturedAt time.Time
	Actual     map[NodeID]float64
}

// MeasurementFeedback resolves targets by the identity and shape of the
// measurement that grounded them. A unit shared by different measurements
// cannot, on its own, identify which measurement a forecast refers to.
func (k *KnowledgeBase) MeasurementFeedback(current SensoryExperienceTrace) []ObservedMeasurement {
	type measurement struct {
		source, modality, adapter, calibration string
		field, group, kind                     string
		duration                               int64
		width, dimensions                      int
		coordinates                            [4]float64
	}
	identify := func(trace SensoryExperienceTrace, field SensoryFieldBinding) measurement {
		key := measurement{
			source: trace.Source, modality: trace.Modality, adapter: trace.Adapter, calibration: trace.CalibrationID,
			field: field.FieldID, group: field.GroupID, kind: field.Kind, duration: field.TemporalScaleNS,
			width: len(field.Values), dimensions: len(field.Coordinates),
		}
		copy(key.coordinates[:], field.Coordinates)
		return key
	}
	if current.Confidence <= 0 {
		return []ObservedMeasurement{}
	}
	keys := make(map[measurement]int, len(current.Fields))
	out := make([]ObservedMeasurement, len(current.Fields))
	for i, field := range current.Fields {
		keys[identify(current, field)] = i
		out[i] = ObservedMeasurement{
			CapturedAt: current.Timestamp.Add(time.Duration(field.TemporalOffsetNS)),
			Actual:     make(map[NodeID]float64, len(field.Population)),
		}
	}
	type attribution struct {
		field     int
		ambiguous bool
	}
	owners := make(map[NodeID]attribution)
	collect := func(trace SensoryExperienceTrace) {
		for _, field := range trace.Fields {
			index, present := keys[identify(trace, field)]
			if !present {
				index = -1
			}
			for _, id := range field.Population {
				owner, seen := owners[id]
				owners[id] = attribution{field: index, ambiguous: seen && (owner.ambiguous || owner.field != index)}
			}
		}
	}
	k.mu.RLock()
	for _, trace := range k.BrainState.SensoryTraces {
		if trace.Confidence > 0 && trace.Timestamp.Before(current.Timestamp) {
			collect(trace)
		}
	}
	k.mu.RUnlock()
	collect(current)
	for id, owner := range owners {
		if owner.field >= 0 && !owner.ambiguous {
			out[owner.field].Actual[id] = 0
		}
	}
	for i, field := range current.Fields {
		for _, id := range field.Population {
			if _, verifiable := out[i].Actual[id]; verifiable {
				out[i].Actual[id] = 1
			}
		}
	}
	return out
}

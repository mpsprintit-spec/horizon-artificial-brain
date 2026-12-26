package runtime

import (
	"cmp"
	"slices"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// orderedSensorBindings preserves relative measurement order on the existing
// neural data stream. Spatial positions and acquisition times are reduced
// separately. Fields at the same coordinate or offset share a frame. The
// simultaneous stimulus union remains the existing pattern cue.
func orderedSensorBindings(bindings []knowledge.SensoryFieldBinding) [][]knowledge.NodeID {
	var spatial, temporal []knowledge.SensoryFieldBinding
	for _, binding := range bindings {
		if len(binding.Coordinates) > 0 {
			spatial = append(spatial, binding)
		}
		if binding.TemporalScaleNS > 0 {
			temporal = append(temporal, binding)
		}
	}
	positions := sensorBindingFrames(spatial, func(a, b knowledge.SensoryFieldBinding) int {
		return slices.Compare(a.Coordinates, b.Coordinates)
	})
	times := sensorBindingFrames(temporal, func(a, b knowledge.SensoryFieldBinding) int {
		return cmp.Compare(a.TemporalOffsetNS, b.TemporalOffsetNS)
	})
	return append(positions, times...)
}

func sensorBindingFrames(bindings []knowledge.SensoryFieldBinding, compare func(a, b knowledge.SensoryFieldBinding) int) [][]knowledge.NodeID {
	if len(bindings) < 2 {
		return nil
	}
	slices.SortFunc(bindings, compare)
	if compare(bindings[0], bindings[len(bindings)-1]) == 0 {
		return nil
	}
	var frames [][]knowledge.NodeID
	for i, binding := range bindings {
		if i == 0 || compare(bindings[i-1], binding) != 0 {
			frames = append(frames, nil)
		}
		last := len(frames) - 1
		frames[last] = append(frames[last], binding.Population...)
	}
	return frames
}

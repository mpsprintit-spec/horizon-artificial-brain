//go:build horizon_direct_handoff

package knowledge

import (
	"slices"
	"sort"
)

// Detached structural decoder, separate from the original single-reader
// mechanism. It accepts exactly the forecast members already emitted by
// the native learner. It neither proposes nor ranks a continuation.
func (k *KnowledgeBase) HandoffGroupFromForecast(ids []NodeID) [][]NodeID {
	if len(ids) == 0 || len(ids) > 64 {
		return nil
	}
	k.RLock()
	defer k.RUnlock()
	if k.BrainState.NResolution == nil {
		return nil
	}
	remaining := map[NodeID]bool{}
	for _, id := range ids {
		if remaining[id] {
			return nil
		}
		remaining[id] = true
	}
	out := [][]NodeID{}
	for _, h := range k.BrainState.NResolution.Heads {
		fits := len(h.Query) > 0
		for _, id := range h.Query {
			fits = fits && remaining[id]
		}
		if !fits {
			continue
		}
		out = append(out, slices.Clone(h.Query))
		for _, id := range h.Query {
			delete(remaining, id)
		}
	}
	if len(remaining) > 0 {
		return nil
	}
	sort.Slice(out, func(i, j int) bool { return out[i][0] < out[j][0] })
	return out
}

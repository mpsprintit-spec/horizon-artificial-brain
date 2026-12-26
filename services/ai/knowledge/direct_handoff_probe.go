//go:build horizon_direct_handoff

package knowledge

import (
	"errors"
	"slices"
	"time"
)

// Research adapter: admit only a population actually matching an existing
// numeric query. There is no candidate ranking or decoding into surface text.
func (k *KnowledgeBase) DirectHandoffQuery(word []float64) []NodeID {
	k.RLock()
	defer k.RUnlock()
	ids, _ := k.compositionWordsLocked([][]float64{word})
	if len(ids) == 0 {
		return nil
	}
	return slices.Clone(ids[0])
}
func (k *KnowledgeBase) DirectHandoffRead(c CompositionConfig, ids []NodeID, input CompositionInput, at time.Time) (CompositionReadout, error) {
	out := CompositionReadout{Status: "unknown-query-population", SceneAt: input.Scene.ObservedAt}
	if len(input.Words) != 0 || len(ids) == 0 || len(ids) > 64 {
		return out, errors.New("requires one neural population and no written query")
	}
	if err := input.Validate(); err != nil {
		return out, err
	}
	if c.Version != NeuralCompositionMetricV6 || at.Before(input.Scene.ObservedAt) || at.Sub(input.Scene.ObservedAt) > time.Duration(c.MaxSceneAgeNS) {
		return out, errors.New("requires fresh numeric metric contract")
	}
	k.RLock()
	defer k.RUnlock()
	bank, err := k.compositionBankLocked()
	if err != nil {
		return out, err
	}
	if err = k.validateNContract(c); err != nil {
		return out, err
	}
	query, prototype := k.directHandoffAddress(ids)
	if len(query) == 0 {
		return out, nil
	}
	input.Words = [][]float64{prototype}
	if err := validateCompositionMode(c, input); err != nil {
		return out, err
	}
	return k.readNResolution(bank, query, input), nil
}

// DirectHandoffPrototype resolves the numeric address used by a native reader
// so later native education can target that same head from actual consumption.
func (k *KnowledgeBase) DirectHandoffPrototype(ids []NodeID) []float64 {
	k.RLock()
	defer k.RUnlock()
	_, prototype := k.directHandoffAddress(ids)
	return prototype
}

func (k *KnowledgeBase) directHandoffAddress(ids []NodeID) ([]NodeID, []float64) {
	k.projectionMu.RLock()
	defer k.projectionMu.RUnlock()
	var query []NodeID
	var prototype []float64
	key := slices.Clone(ids)
	slices.Sort(key)
	for _, group := range k.ProjectionPopulations {
		if group.Scope == nil || *group.Scope != writtenNumericScope || len(group.Units) != len(key) {
			continue
		}
		q := writtenPopulationIDs(group)
		compare := slices.Clone(q)
		slices.Sort(compare)
		if slices.Equal(compare, key) {
			query = q
			prototype = slices.Clone(group.Prototype)
			break
		}
	}
	return query, prototype
}

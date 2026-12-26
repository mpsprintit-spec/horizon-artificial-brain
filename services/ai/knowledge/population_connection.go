package knowledge

import (
	"cmp"
	"math"
	"slices"
	"time"
)

const maxExperienceSources = 8

// ConnectPopulationV2At keeps a bounded set of contributing sources and
// conserves the incoming weight budget per target. If a tied group would
// cross the bound, leave the group to the full population's temporal pattern.
func (k *KnowledgeBase) ConnectPopulationV2At(support map[NodeID]float64, targets []NodeID, weight, confidence float64, now time.Time) {
	type contributor struct {
		node *ConceptNode
		mass float64
	}
	k.RLock()
	native := k.NativeOwnershipLocked()
	k.RUnlock()
	ranked := make([]contributor, 0, len(support))
	for id, mass := range support {
		node := k.Registry.GetByID(id)
		if node != nil && !native.Has(id) && mass > 0 {
			ranked = append(ranked, contributor{node: node, mass: mass})
		}
	}
	slices.SortFunc(ranked, func(a, b contributor) int { return cmp.Compare(b.mass, a.mass) })
	if len(ranked) > maxExperienceSources {
		cut := maxExperienceSources
		for cut > 0 && ranked[cut-1].mass == ranked[maxExperienceSources].mass {
			cut--
		}
		ranked = ranked[:cut]
	}
	for _, id := range targets {
		target := k.Registry.GetByID(id)
		if target == nil || native.Has(id) {
			continue
		}
		total := 0.0
		for _, source := range ranked {
			if source.node.ID != id {
				total += source.mass
			}
		}
		for _, source := range ranked {
			if source.node.ID != id {
				k.ConnectAt(source.node, target, weight*source.mass/total, confidence, false, now)
			}
		}
	}
}

// Compute all shares before the structural budget. Sort by mass for replay.
func (k *KnowledgeBase) PopulationShares(support map[NodeID]float64, target NodeID) map[NodeID]float64 {
	k.RLock()
	native := k.NativeOwnershipLocked()
	k.RUnlock()
	out := map[NodeID]float64{}
	if native.Has(target) || k.Registry.GetByID(target) == nil {
		return out
	}
	var masses []float64
	for id, m := range support {
		if id != target && m > 0 && !math.IsInf(m, 0) && !native.Has(id) && k.Registry.GetByID(id) != nil {
			out[id] = m
			masses = append(masses, m)
		}
	}
	if len(masses) == 0 {
		return out
	}
	slices.Sort(masses)
	scale := masses[len(masses)-1]
	total := 0.
	for _, m := range masses {
		total += m / scale
	}
	for id, m := range out {
		out[id] = (m / scale) / total
	}
	return out
}
func (k *KnowledgeBase) ConnectPopulationAt(support map[NodeID]float64, targets []NodeID, weight, confidence float64, now time.Time) {
	k.ConnectSupportedPopulationAt(support, nil, targets, weight, confidence, now)
}

// Occupied slots count. Pulses break ties without changing the weight budget.
func (k *KnowledgeBase) ConnectSupportedPopulationAt(support, pulses map[NodeID]float64, targets []NodeID, weight, confidence float64, now time.Time) {
	k.connectSupportedPopulationAt(support, pulses, targets, weight, confidence, now, true)
}
func (k *KnowledgeBase) ConnectSupportedPopulationV3At(support, pulses map[NodeID]float64, targets []NodeID, weight, confidence float64, now time.Time) {
	k.connectSupportedPopulationAt(support, pulses, targets, weight, confidence, now, false)
}
func (k *KnowledgeBase) connectSupportedPopulationAt(support, pulses map[NodeID]float64, targets []NodeID, weight, confidence float64, now time.Time, reserve bool) {
	type part struct {
		id NodeID
		p  float64
	}
	seen := map[NodeID]bool{}
	for _, id := range targets {
		if seen[id] {
			continue
		}
		seen[id] = true
		target := k.Registry.GetByID(id)
		slots := maxExperienceSources
		var ranked []part
		for src, p := range k.PopulationShares(support, id) {
			if p <= 0 {
				continue
			}
			n := k.Registry.GetByID(src)
			if old := n.FindDynamicSynapse(id, false); old != nil {
				k.ConnectAt(n, target, max(old.Dynamic.Weight, weight*p), confidence, false, now)
				if reserve {
					slots--
					continue
				}
			}
			ranked = append(ranked, part{src, p})
		}
		compare := func(a, b part) int {
			if a.p == b.p {
				return cmp.Compare(pulses[b.id], pulses[a.id])
			}
			return cmp.Compare(b.p, a.p)
		}
		slices.SortFunc(ranked, compare)
		for i := 0; i < len(ranked) && i < slots; {
			j := i + 1
			for j < len(ranked) && compare(ranked[i], ranked[j]) == 0 {
				j++
			}
			if j > slots {
				break
			}
			for _, a := range ranked[i:j] {
				n := k.Registry.GetByID(a.id)
				if n.FindDynamicSynapse(id, false) == nil {
					k.ConnectAt(n, target, weight*a.p, confidence, false, now)
				}
			}
			i = j
		}
	}
}

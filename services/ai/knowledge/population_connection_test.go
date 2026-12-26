package knowledge

import (
	"fmt"
	"math"
	"reflect"
	"testing"
	"time"
)

func TestExperiencePopulationConnectionPermutesWithRegistry(t *testing.T) {
	at := time.Date(2026, 12, 18, 0, 0, 0, 0, time.UTC)
	project := func(order []int) map[int]float64 {
		brain := NewBrain()
		nodes := make(map[int]*ConceptNode)
		for _, role := range order {
			node, _, err := brain.Registry.GetOrCreateAt(fmt.Sprintf("cell-%d", role), at)
			if err != nil {
				t.Fatal(err)
			}
			nodes[role] = node
		}
		sources := map[NodeID]float64{}
		for role := 1; role <= 10; role++ {
			sources[nodes[role].ID] = 1
		}
		sources[nodes[2].ID], sources[nodes[7].ID] = 2, 3
		brain.ConnectPopulationAt(sources, []NodeID{nodes[0].ID}, .8, .75, at)
		weights := map[int]float64{}
		for role, node := range nodes {
			if link := node.Synapses[nodes[0].ID].FindDynamic(false); link != nil {
				weights[role] = link.Weight
			}
		}
		return weights
	}
	forward := project([]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})
	reversed := project([]int{10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0})
	if len(forward) != 2 || !reflect.DeepEqual(forward, reversed) || math.Abs(forward[2]+forward[7]-.8*5/13) > 1e-14 {
		t.Fatalf("unexpected mapped, normalized weights %v and %v", forward, reversed)
	}
}

func TestCollectiveBudget(t *testing.T) {
	at := time.Unix(1800000000, 0)
	b := NewBrain()
	dst := b.Store("dest")
	m := map[NodeID]float64{}
	pulse := map[NodeID]float64{}
	for i := 0; i < 12; i++ {
		id := b.Store(fmt.Sprint("u", i)).ID
		m[id] = 1
		if i%3 == 1 {
			pulse[id] = .4
		}
	}
	shares := b.PopulationShares(m, dst.ID)
	if len(shares) != 12 {
		t.Fatal(shares)
	}
	for _, v := range shares {
		if v != 1./12 {
			t.Fatal(v)
		}
	}
	for i := 0; i < 20; i++ {
		b.ConnectSupportedPopulationAt(m, pulse, []NodeID{dst.ID, dst.ID}, .9, .8, at)
	}
	for id := range m {
		s := b.Registry.GetByID(id).FindDynamicSynapse(dst.ID, false)
		if (s != nil) != (pulse[id] > 0) || s != nil && (s.Dynamic.Frequency != 20 || math.Abs(s.Weight-.075) > 1e-12) {
			t.Fatal(id, s)
		}
	}
	for id := range m {
		m[id] = 0
	}
	if len(b.PopulationShares(m, dst.ID)) != 0 {
		t.Fatal("invented support")
	}
}

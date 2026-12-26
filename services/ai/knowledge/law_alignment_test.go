package knowledge

import (
	"reflect"
	"slices"
	"testing"
)

func TestExternalAndInternalEligibility(t *testing.T) {
	for _, n := range []int{1, 2, 8} {
		for _, alts := range []int{1, 2} {
			p, c, z := assessmentFixture(4, n, alts)
			b := NewKnowledgeBase()
			b.Patterns = p
			for _, weak := range []bool{false, true} {
				if weak {
					for id := range c {
						c[id] = .15
					}
				}
				ext := b.AssessObservedPrediction([]NodeID{1}, c, z)
				in := p.AssessThoughtPrediction(c, z)
				if !reflect.DeepEqual(ext, in) || (len(ext.NodeIDs) > 0) != (n > 1 && alts == 1 && !weak) {
					t.Fatal(ext, in)
				}
			}
		}
	}
	for _, flip := range []bool{false, true} {
		p, c, z := assessmentFixture(1, 8, 2)
		b := NewKnowledgeBase()
		b.Patterns = p
		a, h := NodeID(2), NodeID(3)
		if flip {
			a, h = h, a
		}
		for _, pat := range p.All() {
			if pat.Result == h {
				pat.Weight = .1
			}
		}
		z[a], z[h] = .01, 1.99
		got := b.AssessObservedPrediction([]NodeID{1}, c, z)
		if !slices.Equal(got.NodeIDs, []NodeID{a}) || got.Confidence <= .5 {
			t.Fatal(got)
		}
		z[a] = 0
		if len(b.AssessObservedPrediction([]NodeID{1}, c, z).NodeIDs) > 0 {
			t.Fatal("inactive")
		}
	}
}

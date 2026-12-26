package knowledge

import "testing"

func TestActivationNotEvidence(t *testing.T) {
	v := map[NodeID]float64{1: 1.4, 2: 1.8}
	e := []populationEvidence{{[]NodeID{1}, 2, 1}, {[]NodeID{2}, 2, 1}}
	p := assessPopulationEvidence(e, v, false)
	if len(p.NodeIDs) != 1 || p.NodeIDs[0] != 2 || p.Confidence != .4 {
		t.Fatal(p)
	}
	if q := assessPopulationEvidence(e, v, true); len(q.NodeIDs) != 0 {
		t.Fatal(q)
	}
	e[0].mass = 4
	if q := assessPopulationEvidence(e, v, true); q.Confidence != 4./7 || q.NodeIDs[0] != 1 {
		t.Fatal(q)
	}
}

package activation

import (
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"testing"
	"time"
)

func TestCPSOnlyJoint(t *testing.T) {
	now := time.Unix(1, 0)
	d := NewConvergingTrace("x")
	d.Frames = []DCFrame{{Step: 1}, {Step: 2}}
	for i := 1; i <= 3; i++ {
		a := DCAddress{Episode: "x", At: now, K: i, Step: i - 1, Phase: "stimulus", Edge: k.ConductedEdge{Source: k.NodeID(i), Target: 3}}
		p := DCPulse{Address: a, Signed: DCValue{V: 1}}
		if i < 3 {
			d.joinReceiver(a)
		} else {
			p.Address.Phase = "prediction"
			p.Address.Edge.Target = 4
			p.Confidence = DCValue{V: .25, D: map[int]float64{-3: .25}}
		}
		d.Events = append(d.Events, p)
	}
	p, s := d.forwardCredit(Request{Now: now, ContributionID: "x"}, &k.ObservationTrace{Stimulus: [][]k.NodeID{{1, 2}}})
	if s.State != "pending" || len(p.Witness.Joint) != 1 || len(p.Group.Edges) != 2 {
		t.Fatal(s)
	}
	for _, o := range p.Witness.Origins {
		if len(o.Uses) > 0 {
			t.Fatal("invented singleton")
		}
	}
	duplicate := cloneCredit(p)
	duplicate.Witness.Joint = append(duplicate.Witness.Joint, duplicate.Witness.Joint[0])
	if duplicate.validateDC("x") == nil {
		t.Fatal("duplicate contrast accepted")
	}
	bad := cloneCredit(p)
	bad.Witness.Joint[0].Members[1] = 1
	if bad.validateDC("x") == nil || p.validateDC("x") != nil {
		t.Fatal("alias or invalid group")
	}
}

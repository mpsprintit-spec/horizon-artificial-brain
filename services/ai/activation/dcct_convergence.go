package activation

import k "github.com/project-horizon/horizon-core/services/ai/knowledge"

// NewConvergingTrace additionally groups all observed deliveries to a common
// receiver in each producer phase. Keys are allocated online, without a second
// pass through the neural dynamics. A receiver is a site of convergence, never
// a criterion for assigning individual credit.
type dcTarget struct {
	phase string
	id    k.NodeID
}

func NewConvergingTrace(episode string) *DCTrace {
	d := NewDCTrace(episode, true, nil)
	d.convergence = map[dcTarget][3]int{}
	return d
}
func (d *DCTrace) joinReceiver(a DCAddress) {
	target := dcTarget{a.Phase, a.Edge.Target}
	keys, found := d.convergence[target]
	if !found {
		for i := range keys {
			d.nextGroup--
			keys[i] = d.nextGroup
			d.Groups[d.nextGroup] = DCGroup{Mode: DCMode(i + 1)}
		}
		d.convergence[target] = keys
	}
	for _, key := range keys {
		g := d.Groups[key]
		g.Members = append(g.Members, a.K)
		d.Groups[key] = g
		d.keys[a.K] = append(d.keys[a.K], key)
	}
}

type DCJointUse struct {
	Key                  int
	Consumer             DCAddress
	Joint, Sum, Residual [2]float64
	Individual           [2]bool
}

// Return all joint and cancelling effects on actual prediction transmissions.
// No minimum effect or numerical evaluation tolerance is used here. Residual
// is a second difference only for groups of exactly two origins.
func (d *DCTrace) JointPrediction() ([]DCJointUse, bool) {
	if d == nil || !d.Complete || d.convergence == nil || len(d.Frames) < 2 {
		return nil, false
	}
	var uses []DCJointUse
	for _, p := range d.Events {
		if p.Address.Phase != "prediction" || p.Address.Step != d.Frames[0].Step+1 {
			continue
		}
		for key := -1; key >= d.nextGroup; key-- {
			g := d.Groups[key]
			if len(g.Members) < 2 || d.Events[g.Members[0]-1].Address.Phase != "stimulus" {
				continue
			}
			u := DCJointUse{Key: key, Consumer: p.Address, Joint: [2]float64{p.Signed.D[key], p.Confidence.D[key]}}
			for _, m := range g.Members {
				j := singleton(m, g.Mode)
				for c, x := range [2]float64{p.Signed.D[j], p.Confidence.D[j]} {
					u.Individual[c] = u.Individual[c] || x != 0
					u.Sum[c] += x
				}
			}
			for c := range u.Residual {
				u.Residual[c] = u.Joint[c] - u.Sum[c]
			}
			if u.Individual[0] || u.Individual[1] || u.Joint != [2]float64{} {
				uses = append(uses, u)
			}
		}
	}
	return uses, true
}

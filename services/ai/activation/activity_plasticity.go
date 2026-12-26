package activation

import (
	"math"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

const (
	activityPlasticityLearningRate = 0.08
	activityPlasticityDecayRate    = 0.015
	activityPlasticityMinWeight    = 0.02
	activityPlasticityMaxWeight    = 0.95
	activityPlasticityMinActive    = 0.05

	// Eligibility decays continuously with elapsed time. A one-second
	// half-life keeps recent co-activity relevant while allowing traces to
	// fade during longer idle periods without deleting the synapse.
	activityPlasticityEligibilityHalfLife = time.Second
)

func decayEligibility(eligibility float64, lastUpdate, now time.Time) float64 {
	eligibility = clamp01(eligibility)
	if eligibility <= 0 || lastUpdate.IsZero() || !now.After(lastUpdate) {
		return eligibility
	}
	elapsed := now.Sub(lastUpdate)
	factor := math.Exp(-math.Ln2 * elapsed.Seconds() / activityPlasticityEligibilityHalfLife.Seconds())
	return clamp01(eligibility * factor)
}

// ApplyActivityPlasticity preserves the historical call-based inactive decay
// for old journals and trusted legacy callers. Serving supplies its recorded
// dynamics explicitly through ApplyActivityPlasticityWithDynamics.
func (e *Engine) ApplyActivityPlasticity(preState, postState map[knowledge.NodeID]float64, now time.Time) {
	e.applyActivityPlasticity(preState, postState, now, false, false)
}

// ApplyActivityPlasticityWithDynamics separates passive retention from actual
// co-activity. An unrelated/empty experience supplies no evidence against an
// inactive connection. Prediction error and consequences still adapt eligible
// paths in either direction; this does not freeze previously learned weights.
func (e *Engine) ApplyActivityPlasticityWithDynamics(preState, postState map[knowledge.NodeID]float64, now time.Time, dynamics knowledge.DynamicsEncoding) {
	e.applyActivityPlasticity(preState, postState, now, dynamics.HasLocalActivity(), dynamics.HasMonotoneWeightUpdates())
}

func (e *Engine) applyActivityPlasticity(preState, postState map[knowledge.NodeID]float64, now time.Time, local, monotone bool) {
	if e == nil || e.Memory == nil {
		return
	}
	if now.IsZero() {
		now = time.Now().UTC()
	}
	e.Memory.Lock()
	defer e.Memory.Unlock()
	native := e.Memory.NativeOwnershipLocked()
	if local && len(preState) == 0 && len(postState) == 0 {
		e.applyEmptyLocalActivityLocked(now, native)
		return
	}

	e.Memory.Registry.VisitNodes(func(source *knowledge.ConceptNode) {
		if native.Enabled() && native.Has(source.ID) {
			return
		}
		pre := clamp01(preState[source.ID])
		for _, list := range source.Synapses {
			for _, synapse := range list {
				if synapse == nil || (native.Enabled() && native.Has(synapse.TargetID)) {
					continue
				}

				target := clamp01(postState[synapse.TargetID])
				coactivity := pre * target
				eligibility := decayEligibility(synapse.Dynamic.Eligibility, synapse.Dynamic.LastEligibilityUpdate, now)

				if local {
					// Only elapsed time forgets eligibility. Actual co-activity
					// adds bounded evidence; empty calls cannot multiply it away.
					eligibility = clamp01(eligibility + .15*coactivity*(1-eligibility))
				} else {
					eligibility = clamp01(eligibility*0.85 + coactivity*0.15)
				}
				synapse.Dynamic.Eligibility = eligibility
				if !local || synapse.Dynamic.LastEligibilityUpdate.IsZero() || now.After(synapse.Dynamic.LastEligibilityUpdate) {
					synapse.Dynamic.LastEligibilityUpdate = now
				}

				if synapse.Inhibitory {
					if coactivity >= activityPlasticityMinActive {
						delta := activityPlasticityLearningRate * coactivity * eligibility
						synapse.Dynamic.Weight = weightAfterPlasticity(synapse.Dynamic.Weight, delta, activityPlasticityMinWeight, activityPlasticityMaxWeight, monotone)
						synapse.Dynamic.LastModification = now
					}
					synapse.Weight = synapse.Dynamic.Weight
					continue
				}

				if coactivity >= activityPlasticityMinActive {
					delta := activityPlasticityLearningRate * coactivity * eligibility
					synapse.Dynamic.Weight = weightAfterPlasticity(synapse.Dynamic.Weight, delta, activityPlasticityMinWeight, activityPlasticityMaxWeight, monotone)
					synapse.Dynamic.Confidence = clamp01(synapse.Dynamic.Confidence + delta*0.5)
					synapse.Dynamic.Frequency++
					synapse.Dynamic.LastActivation = now
					synapse.Dynamic.LastModification = now
				} else if !local {
					decay := activityPlasticityDecayRate * (1 - eligibility)
					synapse.Dynamic.Weight = weightAfterPlasticity(synapse.Dynamic.Weight, -decay, activityPlasticityMinWeight, activityPlasticityMaxWeight, monotone)
					synapse.Dynamic.Confidence = clamp01(synapse.Dynamic.Confidence - decay*0.25)
				}

				synapse.Weight = synapse.Dynamic.Weight
				synapse.Confidence = synapse.Dynamic.Confidence
			}
		}
	})
}

// The empty observed-thought case still settles EVERY eligibility timestamp
// and legacy mirror in canonical N. Only known-zero coactivity work is removed;
// this is not lazy learning, skipped validation, or a different decay law.
func (e *Engine) applyEmptyLocalActivityLocked(now time.Time, native knowledge.NativeOwnership) {
	e.Memory.Registry.VisitNodes(func(source *knowledge.ConceptNode) {
		if native.Enabled() && native.Has(source.ID) {
			return
		}
		for _, list := range source.Synapses {
			for _, synapse := range list {
				if synapse == nil || (native.Enabled() && native.Has(synapse.TargetID)) {
					continue
				}
				d := &synapse.Dynamic
				eligibility := decayEligibility(d.Eligibility, d.LastEligibilityUpdate, now)
				// Retain the old +0 expression, including canonical negative-zero
				// behavior, rather than just assigning the decayed value.
				d.Eligibility = clamp01(eligibility + .15*0*(1-eligibility))
				if d.LastEligibilityUpdate.IsZero() || now.After(d.LastEligibilityUpdate) {
					d.LastEligibilityUpdate = now
				}
				synapse.Weight = d.Weight
				if !synapse.Inhibitory {
					synapse.Confidence = d.Confidence
				}
			}
		}
	})
}

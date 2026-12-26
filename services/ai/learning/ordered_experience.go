package learning

import (
	"slices"
	"time"

	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

const distributedExperience = true
const contextualExperience = true

// LearnExperienceWithDynamics is used by the versioned runtime. Historical
// dynamics retain their original member-set behavior; ordered dynamics learn
// conditional neural pattern channels, never grammatical rules or word roles.
func (l *LearningUnit) LearnExperienceWithDynamics(experience Experience, now time.Time, surface knowledge.SurfaceEncoding, dynamics knowledge.DynamicsEncoding) {
	l.LearnWithSupport(experience, now, surface, dynamics, nil)
}

// Pulse support is derived by the runtime and never appended to evidence.
func (l *LearningUnit) LearnWithSupport(experience Experience, now time.Time, surface knowledge.SurfaceEncoding, dynamics knowledge.DynamicsEncoding, prior map[knowledge.NodeID]float64) {
	if dynamics == knowledge.LegacyDynamics {
		l.LearnExperienceWithEncoding(experience, now, surface)
		return
	}
	if l == nil || l.Kb == nil || !dynamics.HasOrderedObservations() {
		return
	}
	if now.IsZero() {
		now = time.Now().UTC()
	}
	now = now.UTC()
	if dynamics.HasPhysicalMemory() {
		l.Kb.ApplyMemoryDynamicsWithEncoding(now, dynamics)
	}
	frames := func(words []string, populations [][]knowledge.NodeID) [][]knowledge.NodeID {
		if len(populations) > 0 {
			out := (&knowledge.ObservationTrace{Stimulus: populations}).Canonical().Stimulus
			for _, frame := range out {
				for _, id := range frame {
					if node := l.Kb.Registry.GetByID(id); node != nil {
						node.Frequency++
						node.LastActivation = now
					}
				}
			}
			return out
		}
		out := make([][]knowledge.NodeID, 0, len(words))
		for _, word := range words {
			if node := l.Kb.StoreSurfaceAt(word, now, surface); node != nil {
				out = append(out, []knowledge.NodeID{node.ID})
			}
		}
		return out
	}
	context := frames(experience.ContextSequence, experience.NeuralContext)
	data := frames(experience.DataSequence, experience.NeuralData)
	sequence := frames(experience.Sequence, experience.NeuralSequence)
	if len(sequence) == 0 {
		return
	}
	weight, confidence := clamp01(experience.Weight), clamp01(experience.Confidence)
	if weight == 0 {
		weight = .5
	}
	if confidence == 0 {
		confidence = .5
	}
	trace := &knowledge.ObservationTrace{Stimulus: sequence, Context: context, Data: data}
	evidence := experience.evidence(now)
	distributed := distributedExperience && experience.LearningVersion > 0
	scoped := contextualExperience && experience.LearningVersion > 0
	// Version 1 suppressed contextual pairwise reinforcement. Version 2
	// preserves positive pairwise updates and scopes the negative evidence.
	if !scoped || experience.LearningVersion >= 2 || len(context)+len(data) == 0 {
		for i := 1; i < len(sequence); i++ {
			if dynamics.HasObservedFeedback() && !scoped && i == 1 && len(context)+len(data) == 0 {
				l.Kb.ApplyObservedAssociationFeedback(sequence[i-1], sequence[i], confidence, now)
			}
			if distributed {
				support := map[knowledge.NodeID]float64{}
				if experience.LearningVersion >= 3 {
					for _, id := range sequence[i-1] {
						support[id] = 1
					}
					var pulses map[knowledge.NodeID]float64
					if i == len(sequence)-1 {
						pulses = prior
						for id, m := range prior {
							support[id] = max(support[id], m)
						}
					}
					if experience.LearningVersion == 3 {
						l.Kb.ConnectSupportedPopulationV3At(support, pulses, sequence[i], weight, confidence, now)
					} else {
						l.Kb.ConnectSupportedPopulationAt(support, pulses, sequence[i], weight, confidence, now)
					}
					continue
				}
				for offset, frame := range sequence[:i] {
					for _, id := range frame {
						support[id] += 1 / float64(i-offset)
					}
				}
				for id := range support {
					if !slices.Contains(sequence[i-1], id) {
						delete(support, id)
					}
				}
				l.Kb.ConnectPopulationV2At(support, sequence[i], weight, confidence, now)
				continue
			}
			previous := l.Kb.Registry.GetByID(sequence[i-1][0])
			targets := sequence[i][:1]
			if i == len(sequence)-1 {
				targets = sequence[i]
			}
			for _, id := range targets {
				l.Kb.ConnectAt(previous, l.Kb.Registry.GetByID(id), weight, confidence, false, now)
			}
		}
	}
	if dynamics.HasObservedFeedback() && len(sequence) > 1 {
		if scoped {
			l.Kb.Patterns.ApplyScopedExperienceFeedback(trace, evidence, confidence, now)
		} else {
			cue := &knowledge.ObservationTrace{Stimulus: sequence[:len(sequence)-1], Context: context, Data: data}
			channels := l.Kb.Patterns.PredictRecurrent(cue, nil, now)
			actual := map[knowledge.NodeID]float64{}
			for _, id := range sequence[len(sequence)-1] {
				actual[id] = 1
			}
			l.Kb.Patterns.ApplyObservedPatternFeedback(channels.Credit, actual, confidence)
		}
	}
	for _, pattern := range l.Kb.Patterns.LearnOrderedAssociation(trace, weight, confidence, evidence, experience.LearningVersion >= 3) {
		pattern.Confidence = knowledge.CalibratedConfidenceWithDynamics(confidence, pattern.Evidence, dynamics)
	}
}

func (e Experience) HasOrderedFields() bool {
	return len(e.ContextSequence)+len(e.DataSequence)+len(e.NeuralSequence)+len(e.NeuralContext)+len(e.NeuralData) > 0
}

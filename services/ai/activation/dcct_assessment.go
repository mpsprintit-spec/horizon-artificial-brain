package activation

import (
	"maps"
	"slices"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// DCAssessment records the ordered operand separately from causal pulse
// effects. Matching learned rows read the supplied population frames. Their
// support has no pulse origin merely because some members also propagated.
type DCAssessment struct {
	Read          *k.PredictionAssessment
	PatternCredit map[k.PatternID]float64
	Scores        []DCValue
	PreclipScores []float64
	Selections    []DCSelection
}

type DCSelection struct {
	Key        int
	Selected   []k.NodeID
	Confidence float64
}

func (d *DCTrace) assess(read *k.PredictionAssessment, credit map[k.PatternID]float64, predicted map[k.NodeID]float64, requireConfidence bool) {
	if d == nil || !d.Complete || read == nil {
		return
	}
	result := &DCAssessment{Read: read, PatternCredit: maps.Clone(credit)}
	d.Assessment = result
	keys := map[int]bool{}
	var indices []int
	for _, alternative := range read.Alternatives {
		population := alternative.NodeIDs
		score := dcConstant(k.PredictionPopulationScore(population, func(id k.NodeID) float64 {
			return predicted[id]
		}))
		preclip := 0.0
		for _, id := range population {
			preclip += predicted[id]
		}
		result.PreclipScores = append(result.PreclipScores, preclip/float64(len(population)))
		if d.Estimate {
			local := map[int]bool{}
			for _, id := range population {
				for key := range d.work.A[id].D {
					if d.Groups[key].Mode == DCBoth {
						local[key] = true
					}
				}
			}
			for key := range local {
				without := k.PredictionPopulationScore(population, func(id k.NodeID) float64 {
					return predicted[id] - d.work.A[id].D[key]
				})
				score.put(key, score.V-without)
			}
		}
		for key := range score.D {
			if !keys[key] {
				keys[key] = true
				indices = append(indices, key)
			}
		}
		result.Scores = append(result.Scores, score)
	}
	slices.Sort(indices)
	for _, key := range indices {
		selected, _ := read.SelectPopulation(func(i int) float64 {
			score := result.Scores[i]
			return score.V - score.D[key]
		}, requireConfidence)
		if selected < 0 && len(read.NodeIDs) == 0 || selected >= 0 && slices.Equal(read.NodeIDs, read.Alternatives[selected].NodeIDs) {
			continue
		}
		effect := DCSelection{Key: key}
		if selected >= 0 {
			effect.Selected = read.Alternatives[selected].NodeIDs
			effect.Confidence = read.Alternatives[selected].Probability
		}
		result.Selections = append(result.Selections, effect)
	}
}

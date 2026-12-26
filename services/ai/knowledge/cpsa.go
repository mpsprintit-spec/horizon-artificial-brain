package knowledge

import (
	"math"
	"sort"
)

// The retained native matcher is the ordered suffix law used in the verified
// integrated experiments (TEMPORAL=0). Alternate research modes are archived.
func dataQuality(w, h [][]NodeID) float64 {
	if orderedSuffixMatches(w, h) {
		return 1
	}
	return 0
}

type CPSRow struct {
	Result         NodeID
	ID             PatternID
	Base, Strength float64
	Specificity    int
	Expected       [][]NodeID
}
type CPSValue struct {
	Match, Quality, Score, Support float64
	Eligible                       bool
}
type CPSVector map[PatternID]CPSValue
type CPSCache []CPSRow

// Resolve uses the frozen row snapshot. Callers serialize learning while it lives.
func (rows CPSCache) Resolve(data [][]NodeID, v CPSVector) OrderedPatternPrediction {
	out := OrderedPatternPrediction{Support: map[NodeID]float64{}, Strength: map[NodeID]float64{}}
	best := 0.
	qs := make([]float64, len(rows))
	for i, r := range rows {
		m := dataQuality(r.Expected, data)
		q := m * r.Base
		qs[i] = q
		s := q * float64(r.Specificity)
		best = max(best, s)
		if v != nil {
			v[r.ID] = CPSValue{Match: m, Quality: q, Score: s}
		}
	}
	if best == 0 {
		return out
	}
	out.Credit = make(map[PatternID]float64)
	competitors := make(map[NodeID]bool)
	for i, c := range rows {
		q := qs[i]
		score := q * float64(c.Specificity)
		competitors[c.Result] = true
		if score == best && q > 0 {
			out.Credit[c.ID] = q
		}
		// Relative competition separates recent from older competing contexts;
		// absolute eligibility still decays with physical time and interference.
		support := q * math.Pow(score/best, 4)
		if v != nil {
			x := v[c.ID]
			x.Support = support
			x.Eligible = score == best && q > 0
			v[c.ID] = x
		}
		out.Support[c.Result] = max(out.Support[c.Result], support)
		out.Strength[c.Result] = max(out.Strength[c.Result], c.Strength*support)
	}
	for id := range competitors {
		out.Competitors = append(out.Competitors, id)
	}
	sort.Slice(out.Competitors, func(i, j int) bool { return out.Competitors[i] < out.Competitors[j] })
	return out
}

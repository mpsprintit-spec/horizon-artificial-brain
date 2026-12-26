package knowledge

import (
	"math"
	"slices"
	"sort"
)

// Experiment configuration fixed before workers start.
var Temporal bool
var Projection bool
var Completion bool

func dataQuality(w, h [][]NodeID) float64 {
	if Span {
		return spanQuality(w, h)
	}
	if !Temporal {
		if orderedSuffixMatches(w, h) {
			return 1
		}
		return 0
	}
	if len(w) == 0 {
		return 1
	}
	if len(w) > ContextMaxFrames || len(w) > len(h) {
		return 0
	}
	j := len(w) - 1
	q := 1.
	for i := len(h) - 1; i >= max(0, len(h)-ContextMaxFrames); i-- {
		if populationMatches(w[j], h[i]) {
			j--
			if j < 0 {
				return q
			}
		} else {
			q *= .9
		}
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
	return rows.resolve(data, v, false)
}

// ResolveWithoutData is a diagnostic intervention on the Data match only.
func (rows CPSCache) ResolveWithoutData(data [][]NodeID) OrderedPatternPrediction {
	return rows.resolve(data, nil, true)
}
func (rows CPSCache) resolve(data [][]NodeID, v CPSVector, ignoreData bool) OrderedPatternPrediction {
	if Completion {
		data = rows.completed(data)
	}
	if Projection {
		var kept [][]NodeID
		for _, f := range data[max(0, len(data)-ContextMaxFrames):] {
		candidate:
			for _, r := range rows {
				if r.Base == 0 {
					continue
				}
				for _, w := range r.Expected {
					if populationMatches(w, f) {
						kept = append(kept, f)
						break candidate
					}
				}
			}
		}
		data = kept
	}
	out := OrderedPatternPrediction{Support: map[NodeID]float64{}, Strength: map[NodeID]float64{}}
	best := 0.
	qs := make([]float64, len(rows))
	var transitions []float64
	if PrefixTransitions {
		transitions = rows.transitionQualities(data)
	}
	for i, r := range rows {
		m := dataQuality(r.Expected, data)
		if PrefixTransitions {
			m = transitions[i]
		}
		if ignoreData {
			m = 1
		}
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

// Retain the last completed ordered sequence. Only observed populations
// capable of completing a channel advance its terminal boundary.
func (rows CPSCache) completed(data [][]NodeID) [][]NodeID {
	h := data[max(0, len(data)-ContextMaxFrames):]
	for j := len(h) - 1; j >= 0; j-- {
		for _, r := range rows {
			w := r.Expected
			if r.Base > 0 && len(w) > 0 && orderedSuffixMatches(w, h[:j+1]) {
				return h[:j+1]
			}
		}
	}
	return nil
}

// The most recent occurrence of each required population fixes its position.
// Persistence lasts at most the number of observed transitions in the match.
var Span bool

func spanQuality(w, h [][]NodeID) float64 {
	if len(w) == 0 {
		return 1
	}
	h = h[max(0, len(h)-ContextMaxFrames):]
	end := -1
	next := len(h)
	for j := len(w) - 1; j >= 0; j-- {
		i := len(h) - 1
		for i >= 0 && !populationMatches(w[j], h[i]) {
			i--
		}
		if i < 0 {
			return 0
		}
		// A repeated population within the template consumes distinct occurrences.
		if i >= next {
			if !slices.Equal(w[j], w[j+1]) {
				return 0
			}
			i = next - 1
			for i >= 0 && !populationMatches(w[j], h[i]) {
				i--
			}
			if i < 0 {
				return 0
			}
		}
		if end < 0 {
			end = i
		}
		next = i
	}
	if len(h)-1-end > end-next {
		return 0
	}
	return math.Pow(.9, float64(end-next+1-len(w)))
}

package knowledge

import "math"

// nLearnSparseMarginResearch searches a bounded direction family, independent
// of query identity: signed unit axes and normalized pair sums/differences.
// Fit labels select the direction and threshold; the independent native Check
// and historical witness gates still decide admission. No expected formula,
// operand indices, or development data are used here.
func nLearnSparseMarginResearch(rows []NWitness) ([]float64, float64, float64, bool) {
	if len(rows) < 4 {
		return nil, 0, 0, false
	}
	low, high := rows[0].Outcome, rows[0].Outcome
	for _, r := range rows {
		if len(r.X) != nDimensions || !nFinite(r.Outcome) {
			return nil, 0, 0, false
		}
		low = math.Min(low, r.Outcome)
		high = math.Max(high, r.Outcome)
	}
	if low >= 0 || high <= 0 {
		return nil, 0, 0, false
	}
	for _, r := range rows {
		if r.Outcome != low && r.Outcome != high {
			return nil, 0, 0, false
		}
	}
	active := make([]int, 0, 24)
	for i := 0; i < nDimensions; i++ {
		for _, r := range rows[1:] {
			if r.X[i] != rows[0].X[i] {
				active = append(active, i)
				break
			}
		}
	}
	if len(active) == 0 || len(active) > 24 {
		return nil, 0, 0, false
	}
	bestGap, center := 0., 0.
	var axis []float64
	consider := func(i, j int, a, b float64) {
		hiLow, loHigh := math.Inf(-1), math.Inf(1)
		for _, r := range rows {
			v := a * r.X[i]
			if j >= 0 {
				v += b * r.X[j]
			}
			if r.Outcome == low {
				hiLow = math.Max(hiLow, v)
			} else {
				loHigh = math.Min(loHigh, v)
			}
		}
		gap := loHigh - hiLow
		if gap <= bestGap {
			return
		}
		bestGap = gap
		center = hiLow + (gap / 2)
		axis = make([]float64, nDimensions)
		axis[i] = a
		if j >= 0 {
			axis[j] = b
		}
	}
	for _, i := range active {
		for _, s := range []float64{-1, 1} {
			consider(i, -1, s, 0)
		}
	}
	for a, i := range active {
		for _, j := range active[a+1:] {
			for _, u := range []float64{-math.Sqrt(0.5), math.Sqrt(0.5)} {
				for _, v := range []float64{-math.Sqrt(0.5), math.Sqrt(0.5)} {
					consider(i, j, u, v)
				}
			}
		}
	}
	// tanh(20) rounds to one in binary64. Set the transition width so the
	// closest Fit point is past the requested class margin, not a guessed input gap.
	if axis == nil || bestGap < 128*nRoundoff(math.Abs(center)) {
		return nil, 0, 0, false
	}
	delta := bestGap / 40
	return axis, center, delta, delta > 0 && nFinite(delta)
}

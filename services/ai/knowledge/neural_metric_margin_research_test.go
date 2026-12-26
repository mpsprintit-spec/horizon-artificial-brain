package knowledge

import (
	"math"
	"testing"
)

func TestNMetricResearchRecoversNonLeadingDirections(t *testing.T) {
	rows := []NWitness{}
	for i := 0; i < 32; i++ {
		sign := 1.
		if i%2 == 0 {
			sign = -1
		}
		center := float64(i%8-4) / 8
		x := make([]float64, nDimensions)
		x[1] = float64(i%7) / 7
		x[5] = center - .08*sign
		x[17] = center + .08*sign
		rows = append(rows, NWitness{X: x, Outcome: .5 * sign})
	}
	a, c, d, ok := nLearnSparseMarginResearch(rows)
	if !ok || d <= 0 || math.Abs(nDot(a, a)-1) > 1e-7 {
		t.Fatal("could not learn direction")
	}
	for i := 0; i < 33; i++ {
		x := make([]float64, nDimensions)
		s := 1.
		if i%2 != 0 {
			s = -1
		}
		center := float64(i%11-5) / 9
		x[1] = float64(31-i) / 31
		x[5] = center - .11*s
		x[17] = center + .11*s
		if (nDot(a, x)-c)*s <= 0 {
			t.Fatal("sign regression", i)
		}
	}
	for i := range rows {
		rows[i].Outcome *= -1
	}
	opposite, cut, _, ok := nLearnSparseMarginResearch(rows)
	if !ok {
		t.Fatal("did not learn opposite labels")
	}
	for _, row := range rows {
		if (nDot(opposite, row.X)-cut)*row.Outcome <= 0 {
			t.Fatal("did not follow labels")
		}
	}
}

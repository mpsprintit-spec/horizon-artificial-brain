package knowledge

import (
	"math"
	"sort"
)

// Isolated, opt-in box-constrained least squares for regression. Normalized
// coordinate steps are projected onto the same physical coefficient box.
// This scratch workspace is discarded; only the standard admission path
// may write the winning signed weights into the Brain.
func nBoxFitCurriculum(m *nModel, hi int, rows []NWitness) bool {
	if hi < 0 || len(rows) < 4 {
		return false
	}
	n := len(m.Circuits) + 1
	cols := make([][]float64, n)
	for j := 0; j < n; j++ {
		cols[j] = make([]float64, len(rows))
	}
	y := make([]float64, len(rows))
	for i, r := range rows {
		e := nMetricEvaluate(*m, r.X, nil)
		if !e.Valid {
			return false
		}
		vals := e.Activation
		if m.Heads[hi].Metric {
			vals = e.Metric
		}
		for j, v := range vals {
			cols[j][i] = v
		}
		cols[n-1][i] = 1
		y[i] = r.Outcome
	}
	w := make([]float64, n)
	residual := append([]float64(nil), y...)
	denom := make([]float64, n)
	for j, x := range cols {
		denom[j] = nDot(x, x) + 1e-12
	}
	for iter := 0; iter < 384; iter++ {
		change := 0.
		for step := 0; step < n; step++ {
			j := (step + n - 1) % n // bias first
			x := cols[j]
			v := math.Max(-7.99, math.Min(7.99, w[j]+(nDot(x, residual)-1e-12*w[j])/denom[j]))
			if !nFinite(v) {
				return false
			}
			diff := v - w[j]
			w[j] = v
			change = math.Max(change, math.Abs(diff)*math.Sqrt(denom[j]))
			if diff != 0 {
				for i, a := range x {
					residual[i] -= a * diff
				}
			}
		}
		if change < 1e-11 {
			break
		}
	}
	h := m.Heads[hi]
	h.W = w[:n-1]
	h.B = w[n-1]
	h.Known = true
	m.Heads[hi] = h
	return nMetricValidHead(*m, hi)
}

// Select observable directions using only Fit residuals. A small generic
// univariate bank helps when a symmetric nonlinear relation has zero linear
// covariance. Original products, shared guards and Check admission remain.
func nCurriculumDirections(before nModel, fit []NWitness, q []NodeID) []nModel {
	if len(fit) == 0 {
		return nil
	}
	type rank struct {
		i int
		s float64
	}
	v := []rank{}
	rem := make([]float64, len(fit))
	for i, r := range fit {
		rem[i] = r.Outcome - nPredict(before, r.X, q)
	}
	for j := 0; j < nDimensions; j++ {
		lo, hi, mu, res := math.Inf(1), math.Inf(-1), 0., 0.
		for i, r := range fit {
			z := r.X[j]
			lo = math.Min(lo, z)
			hi = math.Max(hi, z)
			mu += z / float64(len(fit))
			res += rem[i] / float64(len(fit))
		}
		if hi-lo <= 1e-12 {
			continue
		}
		cs, cn, vs := 0., 0., 0.
		for i, r := range fit {
			z := r.X[j] - mu
			y := rem[i] - res
			cs += z * y
			cn += z * z * y
			vs += z * z
		}
		v = append(v, rank{j, math.Max(math.Abs(cs), math.Abs(cn)) / math.Sqrt(vs)})
	}
	sort.SliceStable(v, func(i, j int) bool { return v[i].s > v[j].s })
	out := []nModel{}
	for _, t := range v[:min(4, len(v))] {
		axis := make([]float64, nDimensions)
		axis[t.i] = 1
		center := nCenter(axis, fit)
		delta := nMetricAxisDelta(axis, fit)
		if !nFinite(delta) || delta <= 0 || math.Abs(center) > 7.99 {
			continue
		}
		m := nClone(before)
		m.Circuits = append(m.Circuits, nCircuit{Meta: NFeature{Kind: 1}, Axis: axis, Delta: delta, Center: center})
		for j := range m.Heads {
			m.Heads[j].W = append(m.Heads[j].W, 0)
		}
		out = append(out, m)
	}
	return out
}

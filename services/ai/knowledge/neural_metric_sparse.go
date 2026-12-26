package knowledge

import "math"

// NSparsePrecisionResearchV1 is an opt-in proposal for the existing V6
// admission path. It does not modify the basis or the runtime precision gate.
const NSparsePrecisionResearchV1 = "sparse-precision-research-v1"

// nSparsePrecisionFit penalizes the coefficient cost of precision. For
// centered feature j, the cost uses its RMS scale plus its largest propagated
// feature error on fit observations. Only fit observations enter the solve.
func nSparsePrecisionFit(m *nModel, hi int, rows []NWitness, precision float64) bool {
	if hi < 0 || len(rows) < 4 || precision <= 0 {
		return false
	}
	size := len(m.Circuits)
	count := float64(len(rows))
	columns := make([][]float64, size)
	means, errors := make([]float64, size), make([]float64, size)
	for j := range columns {
		columns[j] = make([]float64, len(rows))
	}
	var outcomeMean float64
	residual := make([]float64, len(rows))
	head := m.Heads[hi]
	for i, row := range rows {
		ev := nMetricEvaluate(*m, row.X, row.MeasurementError)
		if !ev.Valid {
			return false
		}
		values, uncertainty := ev.Activation, ev.ActivationError
		if head.Metric {
			values, uncertainty = ev.Metric, ev.MetricError
		}
		for j, value := range values {
			columns[j][i] = value
			means[j] += value / count
			errors[j] = math.Max(errors[j], uncertainty[j])
		}
		outcomeMean += row.Outcome / count
	}
	for i, row := range rows {
		residual[i] = row.Outcome - outcomeMean
	}
	variance, penalty := make([]float64, size), make([]float64, size)
	for j, col := range columns {
		for i := range col {
			col[i] -= means[j]
		}
		variance[j] = nDot(col, col) / count
		penalty[j] = precision / 32 * (math.Sqrt(variance[j]) + errors[j])
	}
	weights := make([]float64, size)
	for iteration := 0; iteration < 4096; iteration++ {
		change := 0.
		for j, col := range columns {
			den := variance[j]
			if den <= nRoundoff(1)*nRoundoff(1) {
				continue
			}
			score := nDot(col, residual)/count + weights[j]*den
			shrunk := math.Copysign(math.Max(0, math.Abs(score)-penalty[j]), score) / den
			next := math.Max(-7.99, math.Min(7.99, shrunk))
			difference := next - weights[j]
			if difference == 0 {
				continue
			}
			for i, v := range col {
				residual[i] -= v * difference
			}
			weights[j] = next
			change = math.Max(change, math.Abs(difference)*math.Sqrt(den))
		}
		if change <= 1e-10 {
			break
		}
	}
	head.W = weights
	head.B = outcomeMean - nDot(weights, means)
	head.Known = true
	m.Heads[hi] = head
	return nMetricValidHead(*m, hi)
}

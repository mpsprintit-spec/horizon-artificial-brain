package activation

// weightAfterPlasticity preserves the direction of a requested update even for
// a valid weight outside the operator's usual learning bounds. Old records can
// still replay their original saturation rule. Callers handle time decay.
func weightAfterPlasticity(weight, delta, lower, upper float64, monotone bool) float64 {
	proposed := weight + delta
	if !monotone {
		return clamp(proposed, lower, upper)
	}
	switch {
	case delta > 0:
		return max(weight, min(upper, proposed))
	case delta < 0:
		return min(weight, max(lower, proposed))
	default:
		return weight
	}
}

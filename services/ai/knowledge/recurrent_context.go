package knowledge

import (
	"math"

	"time"
)

// ContextSample is transient neural eligibility, never a separate knowledge
// store. Population membership and physical observation time are retained.
type ContextSample struct {
	Population []NodeID  `json:"population"`
	At         time.Time `json:"observed_at"`
	Ordinal    uint64    `json:"ordinal"`
}

const ContextMaxFrames = 64
const ContextMaxMembers = 4096
const ContextMaxAge = 2 * time.Minute
const ContextHalfLife = 30 * time.Second

// contextMatch selects only ordered evidence required by a learned pattern.
// It can skip intervening observations; it never injects the whole history as
// current input. Greedy backward matching chooses the most recent completion.
func contextMatch(expected [][]NodeID, history []ContextSample, now time.Time) float64 {
	if len(expected) == 0 {
		return 1
	}
	index := len(history) - 1
	first := -1
	for i := len(expected) - 1; i >= 0; i-- {
		for index >= 0 && !populationMatches(expected[i], history[index].Population) {
			index--
		}
		if index < 0 {
			return 0
		}
		first = index
		index--
	}
	age := now.Sub(history[first].At)
	if age < 0 || age > ContextMaxAge {
		return 0
	}
	skipped := len(history) - first - len(expected)
	return math.Exp2(-age.Seconds()/ContextHalfLife.Seconds()) * math.Pow(.9, float64(skipped))
}

// PredictRecurrent extends the ordered pattern substrate with bounded prior
// population eligibility. Current input order remains mandatory; history can
// supply a missing prefix/context, never repair a reversed current stimulus.
func (p *PatternIndex) PredictRecurrent(trace *ObservationTrace, history []ContextSample, now time.Time) OrderedPatternPrediction {
	return p.CPSPrepare(trace, history, now).Resolve(traceData(trace), nil)
}
func traceData(t *ObservationTrace) [][]NodeID {
	if t == nil {
		return nil
	}
	return t.Data
}

// CPSPrepare borrows immutable learned observation frames. The caller must
// serialize changes to Memory and must not mutate the returned Expected frames.
func (p *PatternIndex) CPSPrepare(trace *ObservationTrace, history []ContextSample, now time.Time) CPSCache {
	return p.PrepareFields(trace, history, now, nil)
}
func (p *PatternIndex) PrepareFields(trace *ObservationTrace, history []ContextSample, now time.Time, fields []SensoryFieldBinding) CPSCache {
	if p == nil || trace == nil || len(trace.Stimulus) == 0 {
		return nil
	}
	var rows CPSCache
	p.mu.RLock()
	defer p.mu.RUnlock()
	for _, pattern := range p.patterns {
		if pattern.Dynamics != OrderedDynamics || pattern.Observation == nil || len(pattern.Observation.Stimulus) < 2 {
			continue
		}
		observed := pattern.Observation
		stem := observed.Stimulus[:len(observed.Stimulus)-1]
		take := min(len(stem), len(trace.Stimulus))
		suffix := stem[len(stem)-take:]
		if !orderedSuffixBagMatches(suffix, trace.Stimulus) {
			continue
		}
		matched := orderedSuffixMatches(suffix, trace.Stimulus)
		missing := ClonePopulationFrames(stem[:len(stem)-take])
		if len(trace.Context) > 0 {
			matched = matched && orderedSuffixMatches(observed.Context, trace.Context)
		} else {
			missing = append(ClonePopulationFrames(observed.Context), missing...)
		}
		quality := 0.0
		if matched {
			quality = contextMatch(missing, history, now)
		}
		specificity := len(stem) + len(observed.Context) + len(observed.Data)

		frequency := min(float64(max(int64(0), pattern.Frequency)), 10)
		strength := clamp01(pattern.Weight) * clamp01(pattern.Confidence) * (.5 + .5*frequency/10)
		if strength > 0 {
			strength = max(.01, min(.35, strength))
		}
		if len(fields) > 0 {
			if strength <= 0 {
				continue
			}
			// Count complete distinct measured populations within the current frame.
			seen := map[NodeID]bool{}
			count := 0
			for _, f := range fields {
				if len(f.Population) == 0 || !populationMatches(f.Population, stem[len(stem)-1]) {
					continue
				}
				fresh := false
				for _, id := range f.Population {
					if !seen[id] {
						fresh = true
					}
					seen[id] = true
				}
				if fresh {
					count++
				}
			}
			specificity += max(0, count-1)
		}
		rows = append(rows, CPSRow{pattern.Result, pattern.ID, quality, strength, specificity, observed.Data})
	}
	return rows
}

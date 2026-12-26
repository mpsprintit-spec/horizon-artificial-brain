package knowledge

import (
	"fmt"
	"math"
	"testing"
	"time"
)

func TestBoundedCPS(t *testing.T) {
	defer func() {
		PrefixTransitions = false
		Span = false
		Completion = false
		Temporal = false
		Projection = false
	}()
	for i := 0; i < 6; i++ {
		Temporal = i == 1
		Projection = i == 2
		Completion = i == 3
		Span = i == 4
		PrefixTransitions = i == 5
		rows := CPSCache{{1, 1, 1, .35, 2, [][]NodeID{{1}, {2}}}, {2, 2, 1, .35, 2, [][]NodeID{{2}, {1}}}}
		h := [][]NodeID{{1}, {2}}
		for j := 0; j < 2048; j++ {
			y := rows.Resolve(h, nil)
			for _, v := range y.Support {
				if v < 0 || v > 1 || math.IsNaN(v) {
					t.Fatal(i, j)
				}
			}
			h = append(h, []NodeID{3})
		}
		if len(rows.Resolve(h, nil).Credit) != 0 {
			t.Fatal("stale")
		}
		h = append(h, []NodeID{2}, []NodeID{1})
		if rows.Resolve(h, nil).Credit[2] != 1 {
			t.Fatal("insensitive")
		}
	}
}
func BenchmarkCPS(b *testing.B) {
	defer func() {
		PrefixTransitions = false
		Span = false
		Completion = false
		Temporal = false
		Projection = false
	}()
	for i := 0; i < 6; i++ {
		Temporal = i == 1
		Projection = i == 2
		Completion = i == 3
		Span = i == 4
		PrefixTransitions = i == 5
		for _, n := range []int{16, 464} {
			rows := make(CPSCache, n)
			for j := range rows {
				rows[j] = CPSRow{NodeID(j + 1), PatternID(j + 1), 1, .35, 2, [][]NodeID{{1}, {NodeID(2 + j%2)}}}
			}
			for _, trace := range []bool{false, true} {
				b.Run(fmt.Sprint(i, "/", n, "/", trace), func(b *testing.B) {
					h := [][]NodeID{{1}, {2}, {4}}
					for j := 0; j < b.N; j++ {
						var v CPSVector
						if trace {
							v = CPSVector{}
						}
						rows.Resolve(h, v)
					}
				})
			}
		}
	}
}

func BenchmarkCPSPreparation(b *testing.B) {
	for _, n := range []int{16, 128, 512} {
		p := NewPatternIndex()
		for j := 0; j < n; j++ {
			id := NodeID(100 + j)
			p.LearnOrderedTraceWithEvidence(&ObservationTrace{Context: [][]NodeID{{2}}, Data: [][]NodeID{{3}, {4}}, Stimulus: [][]NodeID{{1}, {id}}}, id, .8, .9, ExperienceEvidence{})
		}
		cue := &ObservationTrace{Context: [][]NodeID{{2}}, Data: [][]NodeID{{3}, {4}}, Stimulus: [][]NodeID{{1}}}
		now := time.Unix(1720000000, 0).UTC()
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			b.ReportAllocs()
			for j := 0; j < b.N; j++ {
				p.PredictRecurrent(cue, nil, now)
			}
		})
	}
}

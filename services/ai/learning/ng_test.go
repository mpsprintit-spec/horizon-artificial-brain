package learning

import (
	"encoding/json"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"os"
	"testing"
	"time"
)

func TestGrowthScopedPattern(t *testing.T) {
	var rows []any
	for _, ver := range []int{2, 3} {
		b := k.NewBrain()
		l := NewLearningUnit(b)
		at := time.Unix(1800000000, 0).UTC()
		node := func(s string) k.NodeID { return b.StoreSurfaceAt(s, at, k.WrittenTextEncoding).ID }
		a, z, y, c, d := node("a"), node("z"), node("y"), node("c"), node("d")
		prev := 0.
		lesson := func(id string, ctx, dst k.NodeID, w float64) {
			l.LearnExperienceWithDynamics(Experience{LearningVersion: ver, NeuralSequence: [][]k.NodeID{{a}, {dst}}, NeuralContext: [][]k.NodeID{{ctx}}, ExperienceID: id, ContradictionSet: "shared", Reliability: 1, Weight: w, Confidence: .8}, at, k.WrittenTextEncoding, k.CurrentDynamics)
			for _, p := range b.Patterns.All() {
				if p.Result == z {
					rows = append(rows, map[string]any{"version": ver, "case": id, "before": prev, "after": p.Weight, "delta": p.Weight - prev, "confidence": p.Confidence, "frequency": p.Frequency})
					prev = p.Weight
				}
			}
		}
		lesson("initial", c, z, .9)
		lesson("other-context", d, y, .9)
		if prev != .9 {
			t.Fatal(prev)
		}
		lesson("contradiction", c, y, .9)
		if prev >= .9 {
			t.Fatal(prev)
		}
		saved := prev
		lesson("lower-strength", c, z, .25)
		if ver == 3 && prev != saved {
			t.Fatal(prev, saved)
		}
	}
	if path := os.Getenv("NG_PATTERN"); path != "" {
		buf, _ := json.MarshalIndent(rows, "", "  ")
		if err := os.WriteFile(path, buf, 0600); err != nil {
			t.Fatal(err)
		}
	}
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"os"
	"slices"
	"testing"
	"time"
)

func TestUnifiedAblate(t *testing.T) {
	root := os.Getenv("UC_ROOT")
	if root == "" {
		t.Skip()
	}
	for _, v := range []string{"raw", "edge"} {
		d := root + "/" + v
		var pop map[string][]k.NodeID
		s1Read(t, d+"/pop.json", &pop)
		names := []string{"straina", "strainb", "fluxa", "fluxb"}
		var rows []any
		for _, stage := range []string{"educated", "day"} {
			for _, cut := range []bool{false, true} {
				r := uncaLoad(t, d+"/"+stage+".json")
				at := r.nowLocked()
				count := 0
				if cut {
					for _, n := range names {
						for _, a := range pop[n+"H"] {
							for _, b := range pop[n+"T"] {
								if s := r.brain.Registry.GetByID(a).FindDynamicSynapse(b, false); s != nil {
									s.Weight = 0
									s.Dynamic.Weight = 0
									count++
								}
							}
						}
					}
					if count != 64 {
						t.Fatal(count)
					}
				}
				for j, n := range names {
					target := n + "T"
					if stage == "day" {
						target = names[j^1] + "T"
					}
					for _, role := range []string{"YQ", "YQZ"} {
						query := append(slices.Clone(pop[n+"Y"]), pop[n+"Q"]...)
						if role == "YQZ" {
							query = append(query, pop[n+"Z"]...)
						}
						at = at.Add(time.Millisecond)
						r.SetClock(NewFixedClock(at))
						id := fmt.Sprint("post-", stage, n, role)
						p, err := r.CognitiveProcess(Event{ID: id, EpisodeID: id, ResetContext: true, Timestamp: at, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{query}}})
						s1Check(t, err)
						th, err := r.CognitiveThink(1)
						s1Check(t, err)
						rows = append(rows, map[string]any{"stage": stage, "cut": count, "n": n, "role": role, "target": target, "process": p.PredictionAssessment, "thought": th.ThoughtAssessment, "p": slices.Equal(p.PredictionAssessment.NodeIDs, pop[target]), "t": slices.Equal(th.ThoughtAssessment.NodeIDs, pop[target])})
					}
				}
				s1Write(t, d+"/post.json", rows)
			}
		}
	}
}

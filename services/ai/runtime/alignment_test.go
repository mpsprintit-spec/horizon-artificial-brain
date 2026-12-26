//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	l "github.com/project-horizon/horizon-core/services/ai/learning"
	"os"
	"slices"
	"testing"
	"time"
)

// Both interventions start from the same factual checkpoint. No compound query is taught.
func TestAlignment(t *testing.T) {
	d := os.Getenv("ALIGN")
	if d == "" {
		t.Skip()
	}
	var p map[string][]k.NodeID
	s1Read(t, d+"/pop.json", &p)
	names := []string{"straina", "strainb", "fluxa", "fluxb"}
	for _, mode := range []string{"chain", "carry"} {
		arms := []string{"intact", "pulse", "irrelevant", "pattern", "swap", "noextra"}
		if mode == "carry" {
			arms = []string{"intact", "pulse", "irrelevant", "reset", "no-thought"}
		}
		for _, arm := range arms {
			r := uncaLoad(t, d+"/revised-final.json")
			at := r.nowLocked()
			tick := func() { at = at.Add(time.Millisecond); r.SetClock(NewFixedClock(at)) }
			var rows []any
			for i, n := range names {
				teach := func(a, b string, total int) {
					for j := 0; j < total; j++ {
						tick()
						_, e := r.LearnExperience(l.Experience{ExperienceID: fmt.Sprintf("law-%s-%s-%d", a, b, j), NeuralSequence: [][]k.NodeID{p[a], p[b]}, Weight: .95, Confidence: .95, Source: "instrument"}, at)
						s1Check(t, e)
					}
				}
				if mode == "chain" {
					teach(n+"Q", n+"X", 8)
					target := n + "T"
					if arm == "swap" {
						target = names[i^1] + "T"
					}
					if arm != "noextra" {
						teach(n+"X", target, 14)
					}
				} else {
					teach(n+"Q", n+"H", 8)
				}
			}
			for i, n := range names {
				count := 0
				cut := func() {
					if arm == "pulse" || arm == "irrelevant" {
						a, b := "H", "T"
						if arm == "irrelevant" {
							a, b = "Z", "Q"
						}
						for _, src := range p[n+a] {
							for _, dst := range p[n+b] {
								if s := r.brain.Registry.GetByID(src).FindDynamicSynapse(dst, false); s != nil {
									s.Weight = 0
									s.Dynamic.Weight = 0
									count++
								}
							}
						}
						if count != 16 {
							t.Fatal(count)
						}
					}
					if arm == "pattern" {
						for _, pat := range r.brain.Patterns.All() {
							if pat.Observation != nil {
								f := pat.Observation.Stimulus
								if len(f) == 2 && slices.Equal(f[0], p[n+"X"]) && slices.Equal(f[1], p[n+"T"]) {
									pat.Weight = 0
									count++
								}
							}
						}
						if count != 4 {
							t.Fatal(count)
						}
					}
				}
				tick()
				id := mode + "-" + n
				if mode == "chain" {
					cut()
					q := append(slices.Clone(p[n+"Q"]), p[n+"Y"]...)
					o, e := r.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: at, ResetContext: true, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{q}}})
					s1Check(t, e)
					tick()
					th, e := r.CognitiveThink(2)
					s1Check(t, e)
					rows = append(rows, map[string]any{"name": n, "cut": count, "first": o.PredictionAssessment, "cursor": r.activation.SnapshotState().ThoughtContinuation, "thought": th.ThoughtAssessment, "steps": th.ThoughtSteps, "x": slices.Equal(o.PredictionAssessment.NodeIDs, p[n+"X"]), "hit": slices.Equal(th.ThoughtAssessment.NodeIDs, p[n+"T"]), "swap": slices.Equal(th.ThoughtAssessment.NodeIDs, p[names[i^1]+"T"]), "state": th.Prediction.State})
					continue
				}
				sense := func(role, ep string) CognitiveInterpretation {
					tick()
					s := idtSensor(id+role, at)
					s.Source = "lab"
					s.SessionID = ep
					s.Fields = []SensorField{idtField("sample", "uc-"+n[:len(n)-1]+"-"+role, []float64{-.8, .8}[i%2])}
					got := idtObservation(t, r, s)
					if !slices.Equal(idtPopulation(got), p[n+role]) {
						t.Fatal("grounding")
					}
					return got
				}
				first := sense("Q", id)
				tick()
				var th CognitiveOutput
				if arm != "no-thought" {
					var e error
					th, e = r.CognitiveThink(1)
					s1Check(t, e)
					if !slices.Equal(th.ThoughtAssessment.NodeIDs, p[n+"H"]) {
						t.Fatal(th.ThoughtAssessment)
					}
				}
				cut()
				ep := id
				if arm == "reset" {
					ep += "-new"
				}
				second := sense("T", ep)
				mean := func(role string) float64 {
					var total float64
					for _, node := range p[n+role] {
						total += second.State.Activations[node]
					}
					return total / float64(len(p[n+role]))
				}
				snap := r.activation.SnapshotState()
				if len(snap.ObservationPrediction.Source) != 4 {
					t.Fatal("source")
				}
				rows = append(rows, map[string]any{"n": n, "cut": count, "first": first.Answer, "internal": th.ThoughtAssessment, "second": second.Answer, "H": mean("H"), "T": mean("T"), "source": snap.ObservationPrediction.Source, "prior": snap.ObservationPrediction.Prior})
			}
			s1Write(t, d+"/"+mode+"-"+arm+".json", rows)
		}
	}
}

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

func TestUnifiedFollow(t *testing.T) {
	d := os.Getenv("UC_DIR")
	if d == "" {
		t.Skip()
	}
	var pop map[string][]k.NodeID
	s1Read(t, d+"/pop.json", &pop)
	parent := d + "/revised-final.json"
	r := uncaLoad(t, parent)
	at := r.nowLocked()
	wal := creditOpen(t, d+"/extended.wal", r)
	names := []string{"straina", "strainb", "fluxa", "fluxb"}
	tick := func() { at = at.Add(time.Millisecond); r.SetClock(NewFixedClock(at)) }
	var rows []any
	probe := func(id string, query []k.NodeID, target string, advance bool) {
		tick()
		start := time.Now()
		obs, err := r.CognitiveProcess(Event{ID: id, EpisodeID: id, ResetContext: true, Timestamp: at, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{query}}})
		s1Check(t, err)
		if advance {
			tick()
		}
		th, err := r.CognitiveThink(1)
		s1Check(t, err)
		rows = append(rows, map[string]any{"id": id, "cue": query, "target": target, "process": obs.PredictionAssessment, "thought": th.ThoughtAssessment, "p": slices.Equal(obs.PredictionAssessment.NodeIDs, pop[target]), "t": slices.Equal(th.ThoughtAssessment.NodeIDs, pop[target]), "ns": time.Since(start).Nanoseconds()})
	}
	for i, stage := range []string{"switch", "educated", "reversed", "day"} {
		if i == 3 {
			at = at.Add(24 * time.Hour)
		}
		tick()
		_, err := r.CognitiveProcess(Event{ID: "uc-switch-" + stage, EpisodeID: "uc-switch-" + stage, ResetContext: true, Timestamp: at, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{pop["strainbQ"]}}})
		s1Check(t, err)
		for j, n := range names {
			cue := append(slices.Clone(pop[n+"Y"]), pop[n+"Q"]...)
			target := n + "T"
			if i >= 2 {
				target = names[j^1] + "T"
			}
			for a := 0; a < []int{0, 8, 24, 0}[i]; a++ {
				tick()
				_, err := r.LearnExperience(l.Experience{ExperienceID: fmt.Sprintf("uc-%s-%s-%d", stage, n, a), NeuralSequence: [][]k.NodeID{cue, pop[target]}, Weight: .95, Confidence: .95, Source: "instrument"}, at)
				s1Check(t, err)
			}
			for _, role := range []string{"YQZ", "YQ", "X", "H"} {
				query := pop[n+role]
				if role == "YQ" {
					query = cue
				}
				if role == "YQZ" {
					query = append(slices.Clone(cue), pop[n+"Z"]...)
				}
				probe("uc-ext-"+stage+n+role, query, target, true)
			}
		}
		discoveryCheckpoint(t, r, d+"/"+stage+".json", at)
	}
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	s1Write(t, d+"/extended-replay.json", phase2Replay(t, parent, d+"/day.json", d+"/extended.wal"))
	for _, mode := range []string{"missing", "measured"} {
		r = uncaLoad(t, d+"/day.json")
		at = r.nowLocked()
		wal = creditOpen(t, d+"/"+mode+".wal", r)
		for j, n := range names {
			sense := func(key string, confidence float64) CognitiveInterpretation {
				tick()
				s := idtSensor("uc-fix-"+n+key, at)
				s.SessionID = "uc-fix-" + n
				s.Source = "lab"
				s.Confidence = confidence
				sign := map[byte]float64{'a': -.8, 'b': .8}[key[len(key)-2]]
				s.Fields = []SensorField{idtField("sample", "uc-"+key[:len(key)-2]+"-"+key[len(key)-1:], sign)}
				return idtObservation(t, r, s)
			}
			weights := func() map[string]float64 {
				out := map[string]float64{}
				for _, role := range []string{"H", "X", "Y"} {
					for _, a := range pop[n+role] {
						for _, b := range pop[n+"T"] {
							if s := r.brain.Registry.GetByID(a).FindDynamicSynapse(b, false); s != nil {
								out[role] += s.Weight
							}
						}
					}
				}
				return out
			}
			sense(n+"H", 1)
			before := weights()
			target := names[j^1] + "T"
			o := sense(target, map[string]float64{"measured": 1}[mode])
			after := weights()
			rows = append(rows, map[string]any{"mode": mode, "name": n, "before": before, "after": after, "error": o.State.PredictionError})
			probe("uc-fix-check-"+n, append(slices.Clone(pop[n+"Y"]), pop[n+"Q"]...), target, false)
		}
		r.SetEventLog(nil)
		s1Check(t, wal.Close())
		discoveryCheckpoint(t, r, d+"/"+mode+".json", at)
		s1Write(t, d+"/"+mode+"-replay.json", phase2Replay(t, d+"/day.json", d+"/"+mode+".json", d+"/"+mode+".wal"))
	}
	s1Write(t, d+"/follow.json", rows)
}

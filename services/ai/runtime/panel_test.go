//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	l "github.com/project-horizon/horizon-core/services/ai/learning"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestUnified(t *testing.T) {
	root := os.Getenv("NG")
	if root == "" {
		t.Skip()
	}
	v := os.Getenv("V")
	d := filepath.Join(root, v)
	s1Check(t, os.MkdirAll(d, 0700))
	r := NewBrainRuntime(nil)
	at := time.Unix(1800000000, 0).UTC()
	cp := filepath.Join(d, "start.json")
	arms := os.Getenv("ARMS")
	families := []string{"strain", "flux"}
	var wal *EventLog
	if v != "small" {
		parent := filepath.Join(os.Getenv("INPUT"), "life", v, "after-day.json")
		r = uncaLoad(t, parent)
		at = r.nowLocked()
		if arms == "D" {
			cp = parent
			wal = creditOpen(t, filepath.Join(d, "growth.wal"), r)

		}
	}
	tick := func() { at = at.Add(time.Millisecond); r.SetClock(NewFixedClock(at)) }
	pop := map[string][]k.NodeID{}
	w, err := strconv.ParseFloat(os.Getenv("W"), 64)
	s1Check(t, err)
	apply := func(a, b string, i int) {
		tick()
		weight := .95
		if strings.HasSuffix(a, "Y") {
			weight = w
			if w == .3500000001 && a[:len(a)-1] != b[:len(b)-1] {
				weight = .35
			}
			if strings.HasSuffix(b, "H") {
				weight = .175
				if os.Getenv("VARIABLE") == "1" {
					weight = w / 2
					if w == .95 {
						weight = w
						if w == .3500000001 && a[:len(a)-1] != b[:len(b)-1] {
							weight = .35
						}
					}
				}
			}
		}
		_, err := r.LearnExperience(l.Experience{ExperienceID: fmt.Sprintf("uc-%s-%s-%d", a, b, i), NeuralSequence: [][]k.NodeID{pop[a], pop[b]}, Weight: weight, Confidence: .95, Source: "instrument"}, at)
		s1Check(t, err)
	}
	var names []string
	for _, fam := range families {
		for _, sign := range []string{"a", "b"} {
			name := fam + sign
			names = append(names, name)
			for _, role := range []string{"T", "X", "P", "H", "Y", "Z", "Q"} {
				key := name + role
				tick()
				s := idtSensor("uc-"+key, at)
				s.Source = "lab"
				s.Fields = []SensorField{idtField("sample", "uc-"+fam+"-"+role, map[string]float64{"a": -.8, "b": .8}[sign])}
				pop[key] = idtPopulation(idtObservation(t, r, s))
			}
		}
	}
	seed, _ := strconv.ParseInt(os.Getenv("SEED"), 10, 64)
	rng := rand.New(rand.NewSource(seed))
	for i, n := range names {
		var batch []func()
		learn := func(a, b string, j int) { batch = append(batch, func() { apply(a, b, j) }) }
		for j := 0; j < 8; j++ {
			learn(n+"X", n+"P", j)
		}
		learn(n+"X", n+"H", 0)
		learn(n+"H", n+"P", 0)
		learn(n+"Z", n+"Q", 0)
		learn(n+"Y", n+"H", 0)
		for j := 0; j < 4; j++ {
			a, b := n+"T", names[i^1]+"T"
			if os.Getenv("REVERSE") == "1" {
				a, b = b, a
			}
			learn(n+"Y", a, j)
			learn(n+"Y", b, j)
		}
		rng.Shuffle(len(batch), func(i, j int) { batch[i], batch[j] = batch[j], batch[i] })
		for _, f := range batch {
			f()
		}
	}
	start := at
	if wal == nil {
		discoveryCheckpoint(t, r, cp, start)
	}
	s1Write(t, filepath.Join(d, "pop.json"), pop)
	for _, arm := range arms {
		if wal == nil {
			r = uncaLoad(t, cp)
			at = start
		}
		rows := []any{}
		probe := func(id, key string) CognitiveOutput {
			tick()
			o, err := r.CognitiveProcess(Event{ID: id, EpisodeID: id, ResetContext: true, Timestamp: at, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{pop[key]}}})
			s1Check(t, err)
			return o
		}
		edges := func(n string) map[string]float64 {
			m := map[string]float64{}
			for _, h := range []string{"X", "H", "P", "Z", "Q", "Y"} {
				for _, a := range pop[n+h] {
					for _, z := range names {
						for _, b := range pop[z+"T"] {
							if s := r.brain.Registry.GetByID(a).FindDynamicSynapse(b, false); s != nil {
								m[fmt.Sprint(h, "/", a, "/", b)] = s.Weight
							}
						}
					}
				}
			}
			return m
		}
		for i, n := range names {
			if arm == 'A' {
				continue
			}
			cut := map[*k.Synapse]k.Synapse{}
			if arm == 'E' || arm == 'F' {
				a, b := "H", "P"
				if arm == 'F' {
					a, b = "Z", "Q"
				}
				for _, src := range pop[n+a] {
					for _, dst := range pop[n+b] {
						if s := r.brain.Registry.GetByID(src).FindDynamicSynapse(dst, false); s != nil {
							cut[s] = *s
							s.Dynamic.Weight = 0
							s.Weight = 0
						}
					}
				}
			}
			id := "uc-learn-" + n
			sense := func(key string) {
				tick()
				sensor := idtSensor(id+"-"+key, at)
				sensor.Source = "lab"
				sensor.SessionID = id
				sensor.Fields = []SensorField{idtField("sample", "uc-"+key[:len(key)-2]+"-"+key[len(key)-1:], map[byte]float64{'a': -.8, 'b': .8}[key[len(key)-2]])}
				got := idtPopulation(idtObservation(t, r, sensor))
				if !slices.Equal(got, pop[key]) {
					t.Fatal(key, got, pop[key])
				}
			}
			sense(n + "X")
			tick()
			thought, err := r.CognitiveThink(1)
			s1Check(t, err)
			snap := r.activation.SnapshotState()
			before := edges(n)
			p0 := len(r.brain.Patterns.All())
			target := n + "T"
			if arm == 'G' {
				target = names[i^1] + "T"
			}
			sense(target)
			afterSensor := edges(n)
			if arm != 'B' {
				tick()
				_, err = r.LearnExperience(l.Experience{ExperienceID: id, EpisodeID: id, NeuralSequence: [][]k.NodeID{pop[n+"X"], pop[target]}, Weight: .95, Confidence: .95, Source: "instrument"}, at)
				s1Check(t, err)
			}
			for s, old := range cut {
				*s = old
			}
			rows = append(rows, map[string]any{"name": n, "cut_restored": len(cut), "before": before, "after_sensor": afterSensor, "credit": snap.ObservationPrediction, "after": edges(n), "delta_patterns": len(r.brain.Patterns.All()) - p0, "thought": thought.ThoughtAssessment, "active": thought.Activations, "cursor": snap.ThoughtContinuation, "cue": snap.LastTrace, "target": pop[target]})
		}
		s1Write(t, filepath.Join(d, string(arm)+"-train.json"), rows)
		if wal != nil {
			r.SetEventLog(nil)
			s1Check(t, wal.Close())
			final := filepath.Join(d, "revised-final.json")
			discoveryCheckpoint(t, r, final, at)
			s1Write(t, filepath.Join(d, "replay.json"), phase2Replay(t, cp, final, filepath.Join(d, "growth.wal")))
			r = uncaLoad(t, final)
		}
		if arm == 'B' {
			r = uncaLoad(t, cp)
		}
		if arm == 'K' {
			for _, h := range names {
				for _, a := range pop[h+"H"] {
					for _, n := range names {
						for _, b := range pop[n+"T"] {
							if s := r.brain.Registry.GetByID(a).FindDynamicSynapse(b, false); s != nil {
								s.Weight = 0
								s.Dynamic.Weight = 0
							}
						}
					}
				}
			}
		}
		var tests []any
		for i, n := range names {
			for _, role := range []string{"Y", "X"} {
				orig := pop[n+role]
				if role == "Y" {
					pop[n+role] = append(slices.Clone(orig), pop[n+"Q"]...)
				}
				o := probe("held-"+n+role, n+role)
				pop[n+role] = orig
				tick()
				th, err := r.CognitiveThink(1)
				s1Check(t, err)
				tests = append(tests, map[string]any{"name": n, "role": role, "hit": slices.Equal(o.PredictionAssessment.NodeIDs, pop[n+"T"]), "reverse": slices.Equal(o.PredictionAssessment.NodeIDs, pop[names[i^1]+"T"]), "assessment": o.PredictionAssessment, "thought": th.ThoughtAssessment, "prediction": th.Prediction.State, "sensor": o.Prediction.State})
			}
		}
		s1Write(t, filepath.Join(d, string(arm)+"-read.json"), tests)
	}
}

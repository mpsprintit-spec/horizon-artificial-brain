//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	l "github.com/project-horizon/horizon-core/services/ai/learning"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestNGScale(t *testing.T) {
	root := os.Getenv("NG")
	if root == "" {
		t.Skip()
	}
	var rows []any
	for _, n := range []int{1, 2, 4, 8, 9, 12, 16, 32, 64} {
		for _, mode := range []string{"equal", "reverse", "rename", "unequal", "epsilon", "zero", "one", "duplicate", "permuted"} {
			r := NewBrainRuntime(nil)
			at := time.Unix(1800000000, 0).UTC()
			r.SetClock(NewFixedClock(at))
			ids := []k.NodeID{}
			for i := 0; i < n; i++ {
				ids = append(ids, r.brain.StoreSurfaceAt(fmt.Sprint("s", i), at, r.surfaceEncoding).ID)
			}
			if mode == "rename" || mode == "permuted" {
				slices.Reverse(ids)
			}
			target := r.brain.StoreSurfaceAt("target", at, r.surfaceEncoding).ID
			support := map[k.NodeID]float64{}
			for i, id := range ids {
				m := 1.
				switch mode {
				case "unequal", "permuted":
					m = float64(i + 1)
				case "epsilon":
					m += float64(i) * 1e-10
				case "zero":
					m = 0
				case "one":
					if i > 0 {
						m = 0
					}
				}
				support[id] = m
			}
			frame := slices.Clone(ids)
			if mode == "reverse" {
				slices.Reverse(frame)
			}
			if mode == "duplicate" {
				frame = append(frame, ids...)
			}
			full := mode == "equal" || mode == "reverse" || mode == "rename" || mode == "duplicate"
			start := time.Now()
			for j := 0; j < 16; j++ {
				if full {
					_, err := r.LearnExperience(l.Experience{ExperienceID: fmt.Sprint("m", j), Weight: .9, Confidence: .9, NeuralSequence: [][]k.NodeID{frame, {target}}}, at)
					s1Check(t, err)
				} else {
					r.brain.ConnectPopulationAt(support, []k.NodeID{target}, .9, .9, at)
				}
			}
			elapsed := time.Since(start)
			weights := make([]float64, n)
			edges := 0
			for i, id := range ids {
				if s := r.brain.Registry.GetByID(id).FindDynamicSynapse(target, false); s != nil {
					weights[i] = s.Weight
					edges++
				}
			}
			start = time.Now()
			o, err := r.CognitiveProcess(Event{ID: "read", Timestamp: at, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{ids}}})
			s1Check(t, err)
			read := time.Since(start)
			unused := 0
			for _, id := range ids {
				if s := r.brain.Registry.GetByID(id).FindDynamicSynapse(target, false); s != nil && s.Activation == 0 {
					unused++
				}
			}
			data, _ := json.Marshal(r.brain.Registry.Nodes())
			rows = append(rows, map[string]any{"n": n, "mode": mode, "full": full, "units": len(r.brain.Registry.Nodes()), "weights": weights, "edges": edges, "density": float64(edges) / float64(n*(n+1)), "unused_last": unused, "patterns": len(r.brain.Patterns.All()), "registry_bytes": len(data), "learn16_ns": elapsed.Nanoseconds(), "read_ns": read.Nanoseconds(), "selected": slices.Contains(o.PredictionAssessment.NodeIDs, target)})
		}
	}
	s1Write(t, filepath.Join(root, "scale.json"), rows)
}
func TestNGReplay(t *testing.T) {
	root := os.Getenv("NG")
	if root == "" {
		t.Skip()
	}
	for _, v := range []string{"raw", "edge"} {
		d := filepath.Join(os.Getenv("INPUT"), "f", "decision", v)
		s1Write(t, filepath.Join(root, v+"-replay.json"), phase2Replay(t, filepath.Join(os.Getenv("INPUT"), "b", "revision", v, "revised-final.json"), filepath.Join(d, "decision-final.json"), filepath.Join(d, "decision.wal")))
	}
}
func TestNG(t *testing.T) {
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
	families := []string{"load", "light"}
	var wal *EventLog
	if v != "small" {
		parent := filepath.Join(os.Getenv("INPUT"), "f", "decision", v, "decision-final.json")
		r = uncaLoad(t, parent)
		at = r.nowLocked()
		if arms == "D" {
			cp = parent
			wal = creditOpen(t, filepath.Join(d, "growth.wal"), r)
			families = families[:1]
		}
	}
	tick := func() { at = at.Add(time.Millisecond); r.SetClock(NewFixedClock(at)) }
	pop := map[string][]k.NodeID{}
	w, err := strconv.ParseFloat(os.Getenv("W"), 64)
	s1Check(t, err)
	learn := func(a, b string, i int) {
		tick()
		weight := .95
		if strings.HasSuffix(a, "Y") {
			weight = w
			if strings.HasSuffix(b, "H") {
				weight = .175
				if os.Getenv("VARIABLE") == "1" {
					weight = w / 2
					if w == .95 {
						weight = w
					}
				}
			}
		}
		_, err := r.LearnExperience(l.Experience{ExperienceID: fmt.Sprintf("ng-%s-%s-%d", a, b, i), NeuralSequence: [][]k.NodeID{pop[a], pop[b]}, Weight: weight, Confidence: .95, Source: "instrument"}, at)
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
				s := idtSensor("ng-"+key, at)
				s.Source = "lab"
				s.Fields = []SensorField{idtField("sample", "ng-"+fam+"-"+role, map[string]float64{"a": -.8, "b": .8}[sign])}
				pop[key] = idtPopulation(idtObservation(t, r, s))
			}
		}
	}
	for i, n := range names {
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
			id := "learn-" + n
			probe(id, n+"X")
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
			if arm != 'B' {
				tick()
				_, err = r.LearnExperience(l.Experience{ExperienceID: id, EpisodeID: id, NeuralSequence: [][]k.NodeID{pop[n+"X"], pop[target]}, Weight: .95, Confidence: .95, Source: "instrument"}, at)
				s1Check(t, err)
			}
			for s, old := range cut {
				*s = old
			}
			rows = append(rows, map[string]any{"name": n, "cut_restored": len(cut), "before": before, "after": edges(n), "delta_patterns": len(r.brain.Patterns.All()) - p0, "thought": thought.ThoughtAssessment, "active": thought.Activations, "cursor": snap.ThoughtContinuation, "cue": snap.LastTrace, "target": pop[target]})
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
				if role == "Y" && wal == nil {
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

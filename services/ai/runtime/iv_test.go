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

func TestCollaborative(t *testing.T) {
	d := os.Getenv("IV")
	if d == "" {
		t.Skip()
	}
	arm := os.Getenv("ARM")
	full := arm == "main"
	from := d + "/measured.json"
	if arm != "pilot" && arm != "reverse" && !full && arm != "learncut" {
		from = d + "/prior.json"
	}
	r := uncaLoad(t, from)
	at := r.nowLocked()
	tick := func() { at = at.Add(time.Millisecond); r.SetClock(NewFixedClock(at)) }
	var wal *EventLog
	if full {
		wal = creditOpen(t, d+"/iv.wal", r)
	}
	save := func(s string) {
		if full {
			discoveryCheckpoint(t, r, d+"/"+s+".json", at)
		}
	}
	rows := []any{}
	p := map[string][]k.NodeID{}
	if from == d+"/prior.json" {
		s1Read(t, d+"/ivpop.json", &p)
	}
	N := 8
	if arm == "pilot" {
		N = 1
	}
	each := func(stage string, fn func(int)) {
		for i := 0; i < N; i++ {
			j := i
			if arm == "reverse" {
				j = N - 1 - i
			}
			fn(j)
		}
		save(stage)
		s1Write(t, d+"/"+arm+".json", rows)
	}
	for _, stage := range []string{"prior", "corrected", "later"} {
		if stage == "prior" && from == d+"/prior.json" {
			continue
		}
		if stage == "later" {
			if !full && arm != "reverse" {
				break
			}
			at = at.Add(24 * time.Hour)
		}
		each(stage, func(i int) {
			n := fmt.Sprintf("iv%02d", i)
			key := func(a string) string { return n + a }
			ids := func(a string) []k.NodeID { return p[key(a)] }
			log := func(label string, v any) {
				rows = append(rows, map[string]any{"case": i, "stage": stage, "op": label, "seq": r.LastSequence(), "data": v})
			}
			sense := func(a, ep string, conf float64) CognitiveInterpretation {
				tick()
				s := idtSensor(fmt.Sprintf("%s-%d", n, r.LastSequence()), at)
				s.Source = "lab"
				s.SessionID = ep
				s.Confidence = conf
				kind := a
				v := .8
				if a == "B" {
					kind = "T"
					v = -.8
				}
				if i%2 == 1 {
					v = -v
				}
				s.Fields = []SensorField{idtField("sample", key(kind), v)}
				o := idtObservation(t, r, s)
				if conf > 0 {
					got := idtPopulation(o)
					if len(got) != 4 || ids(a) != nil && !slices.Equal(got, ids(a)) {
						t.Fatal(a, got)
					}
					p[key(a)] = got
				}
				return o
			}
			teach := func(a, b, ep string, num int) {
				start := time.Now()
				for j := 0; j < num; j++ {
					tick()
					_, e := r.LearnExperience(l.Experience{ExperienceID: fmt.Sprintf("%s-%d", n, r.LastSequence()), EpisodeID: ep, NeuralSequence: [][]k.NodeID{ids(a), ids(b)}, Weight: .95, Confidence: .95, Source: "instrument"}, at)
					s1Check(t, e)
				}
				log("teach"+a+b, []int64{int64(num), time.Since(start).Nanoseconds()})
			}
			links := func(a, b string, cut bool) float64 {
				w := 0.
				for _, x := range ids(a) {
					for _, y := range ids(b) {
						if s := r.brain.Registry.GetByID(x).FindDynamicSynapse(y, false); s != nil {
							w += s.Weight
							if cut {
								s.Weight = 0
								s.Dynamic.Weight = 0
							}
						}
					}
				}
				return w
			}
			pats := func(b string, cut bool) []float64 {
				z := []float64{}
				for _, pat := range r.brain.Patterns.All() {
					if pat.Observation != nil {
						f := pat.Observation.Stimulus
						if len(f) == 2 && slices.Equal(f[0], ids("X")) && slices.Equal(f[1], ids(b)) {
							z = append(z, pat.Weight, pat.Confidence, float64(pat.Frequency))
							if cut {
								pat.Weight = 0
							}
						}
					}
				}
				return z
			}
			snap := func() any {
				return map[string]any{"T": pats("T", false), "B": pats("B", false), "P": pats("P", false), "HT": links("H", "T", false), "XT": links("X", "T", false), "XB": links("X", "B", false), "ZQ": links("Z", "Q", false)}
			}
			think := func(k int) CognitiveOutput { tick(); th, e := r.CognitiveThink(k); s1Check(t, e); return th }
			read := func(label string) {
				start := time.Now()
				tick()
				id := n + stage + label
				o, e := r.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: at, ResetContext: true, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{append(slices.Clone(ids("Q")), ids("Y")...)}}})
				s1Check(t, e)
				th := think(2)
				log(label, map[string]any{"first": o.PredictionAssessment, "last": th.ThoughtAssessment, "steps": th.ThoughtSteps, "ns": time.Since(start).Nanoseconds(), "T": slices.Equal(th.ThoughtAssessment.NodeIDs, ids("T")), "B": slices.Equal(th.ThoughtAssessment.NodeIDs, ids("B"))})
			}
			if stage == "prior" {
				for _, a := range []string{"X", "H", "P", "T", "B", "Q", "Y", "Z", "R"} {
					sense(a, key(a), 1)
				}
				teach("X", "P", "", 3)
				teach("X", "H", "", 1)
				teach("H", "P", "", 1)
				teach("Z", "Q", "", 3)
				if arm == "learncut" {
					links("H", "P", true)
				}
				ep := n + "grow"
				sense("X", ep, 1)
				th := think(1)
				log("thought", th.ThoughtAssessment)
				log("before", snap())
				sense("T", ep, 1)
				log("sensor", snap())
				teach("X", "T", ep, 1)
				log("growth", snap())
				teach("Q", "X", "", 8+i%4)
				teach("R", "H", "", 8)
				if arm == "reverse" {
					teach("X", "B", "", 9+i%2)
					teach("X", "T", "", 15+i%3+i%2)
				} else {
					teach("X", "T", "", 15+i%3+i%2)
					teach("X", "B", "", 9+i%2)
				}
				log("initial", snap())
				read("wrong")
				return
			}
			if stage == "later" {
				read("day")
				return
			}
			if arm == "cut" || arm == "both" {
				links("H", "T", true)
			}
			if arm == "pat" || arm == "both" {
				pats("T", true)
			}
			if arm == "unrelated" {
				links("Z", "Q", true)
			}
			read("pre")
			ep := n + "carry"
			sense("R", ep, 1)
			th := think(1)
			if arm == "reset" {
				ep += "new"
			}
			o := sense("T", ep, 1)
			mean := func(a string) float64 {
				z := 0.
				for _, x := range ids(a) {
					z += o.State.Activations[x]
				}
				return z / 4
			}
			log("carry", map[string]any{"H": mean("H"), "T": mean("T"), "internal": th.ThoughtAssessment, "source": r.activation.SnapshotState().ObservationPrediction.Source})
			if arm == "pat" || arm == "both" || arm == "reset" || arm == "unrelated" || arm == "learncut" {
				return
			}
			for j := 0; j < 20; j++ {
				ep := fmt.Sprintf("%s-fix-%d", n, j)
				x := sense("X", ep, 1)
				before := snap()
				a := "B"
				c := 1.
				if arm == "none" {
					c = 0
				}
				if arm == "swap" {
					a = "T"
				}
				if arm == "other" {
					a = "Y"
				}
				y := sense(a, ep, c)
				log("feedback", map[string]any{"prior": x.Answer, "before": before, "after": snap(), "error": y.State.PredictionError})
			}
			read("after")
			log("end", snap())
			tick()
			id := n + "direct"
			oo, e := r.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: at, ResetContext: true, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{ids("X")}}})
			s1Check(t, e)
			hh := think(1)
			log("alignment", []any{oo.PredictionAssessment, hh.ThoughtAssessment})
			teach("Z", "Q", "", 2)
			read("switch")
		})
		if full && stage == "prior" {
			s1Write(t, d+"/ivpop.json", p)
		}
	}
	if full {
		r.SetEventLog(nil)
		s1Check(t, wal.Close())
		s1Write(t, d+"/iv-replay.json", phase2Replay(t, from, d+"/later.json", d+"/iv.wal"))
	}
}

// Intervention copies never become checkpoints for continued education.
func TestIVRecall(t *testing.T) {
	d := os.Getenv("IV")
	if d == "" {
		t.Skip()
	}
	p := map[string][]k.NodeID{}
	s1Read(t, d+"/ivpop.json", &p)
	rows := []any{}
	for _, mode := range []string{"replay", "restore", "oldpattern", "noB", "noedges", "measuredH", "shamH"} {
		r := uncaLoad(t, d+"/later.json")
		if mode == "replay" {
			prev := uncaLoad(t, d+"/measured.json")
			ev, e := readEventSegment(d+"/iv.wal", prev.LastSequence()+1)
			s1Check(t, e)
			s1Check(t, replayEventLogFromSequence(prev, ev, prev.LastSequence()+1))
			if u2Snapshot(t, r) != u2Snapshot(t, prev) {
				t.Fatal("replay")
			}
			r = prev
		}
		at := uncaLoad(t, d+"/later.json").nowLocked()
		tick := func() { at = at.Add(time.Millisecond); r.SetClock(NewFixedClock(at)) }
		for i := 0; i < 8; i++ {
			n := fmt.Sprintf("iv%02d", i)
			ids := func(a string) []k.NodeID { return p[n+a] }
			count := 0
			if mode == "oldpattern" || mode == "noB" {
				b := "T"
				if mode == "noB" {
					b = "B"
				}
				for _, pat := range r.brain.Patterns.All() {
					if pat.Observation != nil {
						f := pat.Observation.Stimulus
						if len(f) == 2 && slices.Equal(f[0], ids("X")) && slices.Equal(f[1], ids(b)) {
							count++
							if b == "T" {
								pat.Weight = .95
								pat.Confidence = .95
							} else {
								pat.Weight = 0
							}
						}
					}
				}
				if count != 4 {
					t.Fatal(count)
				}
			}
			sum := func(a, b string, cut bool) float64 {
				w := 0.
				for _, x := range ids(a) {
					for _, y := range ids(b) {
						if s := r.brain.Registry.GetByID(x).FindDynamicSynapse(y, false); s != nil {
							w += s.Weight
							if cut {
								s.Weight = 0
								s.Dynamic.Weight = 0
								count++
							}
						}
					}
				}
				return w
			}
			if mode == "noedges" {
				sum("X", "B", true)
				sum("X", "T", true)
				if count != 32 {
					t.Fatal(count)
				}
			}
			before, after, activity := 0., 0., 0.
			if mode == "measuredH" || mode == "shamH" {
				sense := func(a, ep string, c float64) CognitiveInterpretation {
					tick()
					s := idtSensor(n+ep+a, at)
					s.Source = "lab"
					s.SessionID = n + ep
					s.Confidence = c
					kind := a
					v := .8
					if a == "B" {
						kind = "T"
						v = -.8
					}
					if i%2 == 1 {
						v = -v
					}
					s.Fields = []SensorField{idtField("sample", n+kind, v)}
					o := idtObservation(t, r, s)
					if c > 0 && !slices.Equal(idtPopulation(o), ids(a)) {
						t.Fatal("ground")
					}
					return o
				}
				sense("H", "fix", 1)
				before = sum("H", "T", false)
				c := 1.
				if mode == "shamH" {
					c = 0
				}
				sense("B", "fix", c)
				after = sum("H", "T", false)
				sense("R", "read", 1)
				tick()
				h, e := r.CognitiveThink(1)
				s1Check(t, e)
				if !slices.Equal(h.ThoughtAssessment.NodeIDs, ids("H")) {
					t.Fatal("H")
				}
				o := sense("T", "read", 1)
				for _, x := range ids("T") {
					activity += o.State.Activations[x] / 4
				}
			}
			tick()
			id := n + "held"
			o, e := r.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: at, ResetContext: true, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{append(slices.Clone(ids("Q")), ids("Y")...)}}})
			s1Check(t, e)
			tick()
			th, e := r.CognitiveThink(2)
			s1Check(t, e)
			rows = append(rows, map[string]any{"mode": mode, "case": i, "count": count, "first": o.PredictionAssessment, "last": th.ThoughtAssessment, "T": slices.Equal(th.ThoughtAssessment.NodeIDs, ids("T")), "B": slices.Equal(th.ThoughtAssessment.NodeIDs, ids("B")), "before": before, "after": after, "activity": activity})
		}
		s1Write(t, d+"/recheck.json", rows)
	}
}

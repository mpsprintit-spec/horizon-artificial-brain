//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"
)

func TestHorizonFundamental(t *testing.T) {
	root := os.Getenv("F_ROOT")
	if root == "" {
		t.Skip()
	}
	for _, v := range []string{"raw", "edge"} {
		t.Run(v, func(t *testing.T) {
			t.Parallel()
			dir := filepath.Join(root, v)
			cp := filepath.Join(dir, os.Getenv("F_CP"))
			b := uncaLoad(t, cp)
			ctGoalPanel(t, b, filepath.Join(dir, "goals.json"))
			b = uncaLoad(t, cp)
			at := b.nowLocked()
			var rows []any
			for i, kind := range []string{"reflectance/sample-1", "volume/sample-1"} {
				for _, x := range []float64{-.72, .72} {
					at = at.Add(time.Second)
					s := idtSensor(fmt.Sprint("relay", i, x), at)
					s.Fields = []SensorField{idtField("single", kind, x)}
					o := idtObservation(t, b, s)
					rows = append(rows, map[string]any{"kind": kind, "v": x, "answer": o.Answer.NodeIDs, "assessment": o.Answer.PredictionAssessment})
				}
			}
			s1Write(t, filepath.Join(dir, "relay.json"), rows)
			if os.Getenv("F_NO_SCENE") != "" {
				return
			}
			rows = nil
			var ref struct {
				Measurements []struct {
					Family   string
					First    float64
					Expected []k.NodeID
				}
			}
			s1Read(t, filepath.Join(os.Getenv("F_REF"), v, "decision.json"), &ref)
			b = uncaLoad(t, cp)
			at = b.nowLocked()
			for _, mode := range []string{"repeat", "delivery", "near", "far", "shift", "source", "confidence", "duplicate", "calibration"} {
				for i, r := range ref.Measurements {
					if i%8 > 1 {
						continue
					}
					x := r.First
					if mode == "near" {
						x *= .79 / .8
					}
					if mode == "far" {
						x *= .31 / .8
					}
					at = at.Add(time.Second)
					s := idtSensor(fmt.Sprint("probe", i, mode), at)
					s.Modality = "integration-decision"
					s.Source = "meter"
					if mode == "source" {
						s.Source = "other"
					}
					if mode == "confidence" {
						s.Confidence = .65
					}
					if mode == "calibration" {
						s.Provenance.CalibrationID = "second"
					}
					for j, y := range []float64{x, -x} {
						f := idtField(fmt.Sprint("x", j), "integration-decision-"+r.Family, y)
						f.GroupID = "array"
						f.Coordinates = []float64{float64(2*j-1) * .65}
						if mode == "shift" {
							f.Coordinates[0] += .1
						}
						if r.Family == "temporal" {
							f.GroupID = "window"
							f.Coordinates = nil
							f.FieldID = fmt.Sprint("t", j)
							f.TemporalOffsetNS = int64(-30+20*j) * 1000000
							f.TemporalScaleNS = 10000000
							if mode == "shift" {
								f.TemporalOffsetNS -= 1000000
							}
						}
						s.Fields = append(s.Fields, f)
					}
					if mode == "delivery" {
						slices.Reverse(s.Fields)
					}
					if mode == "duplicate" {
						f := s.Fields[0]
						f.FieldID = "extra"
						s.Fields = append(s.Fields, f)
					}
					b.SetClock(NewFixedClock(at))
					start := time.Now()
					micro := b.activation.Microsteps()
					var m, n runtime.MemStats
					runtime.ReadMemStats(&m)
					o, err := b.ProcessSensorObservation(s)
					s1Check(t, err)
					elapsed := time.Since(start)
					runtime.ReadMemStats(&n)
					snap := b.activation.SnapshotState()
					thought, err := b.CognitiveThink(1)
					s1Check(t, err)
					ans, err := b.InterpretCognitive(thought, Observation{})
					s1Check(t, err)
					rows = append(rows, map[string]any{"mode": mode, "case": i, "cue": snap.LastTrace, "answer": ans.Answer.NodeIDs, "ok": slices.Equal(ans.Answer.NodeIDs, r.Expected), "ns": elapsed.Nanoseconds(), "alloc": n.TotalAlloc - m.TotalAlloc, "steps": b.activation.Microsteps() - micro, "error_status": o.Interpretation.ErrorStatus, "active": len(o.State.Activations)})
				}
			}
			s1Write(t, filepath.Join(dir, "probe.json"), rows)
		})
	}
}

// Compare both sensor contracts from the identical learned state. The
// output dictionary is used only after the observation is complete.
func TestHorizonContractControl(t *testing.T) {
	root := os.Getenv("F_ROOT")
	if root == "" {
		t.Skip()
	}
	for _, v := range []string{"raw", "edge"} {
		dir := filepath.Join(root, v)
		cp := filepath.Join(dir, "decision-final.json")
		var results []any
		for _, version := range []int{2, 3} {
			b := uncaLoad(t, cp)
			at := b.nowLocked()
			decoder := idtReadout(b, idtContextOutput, false)
			correct := 0
			var relay [][]k.NodeID
			read := func(s SensorObservation) []k.NodeID {
				b.SetClock(NewFixedClock(s.Timestamp))
				o, err := NewCognitiveOrchestrator(b).processSensorObservation(s, version)
				s1Check(t, err)
				return o.Answer.NodeIDs
			}
			for _, kind := range []string{"reflectance/sample-1", "volume/sample-1"} {
				for _, x := range []float64{-.72, .72} {
					at = at.Add(time.Second)
					s := idtSensor(fmt.Sprint("solo", kind, x), at)
					s.Fields = []SensorField{idtField("single", kind, x)}
					relay = append(relay, read(s))
				}
			}
			for i := 0; i < 32; i++ {
				x := (.61 + .002*float64(i)) * float64(2*(i%2)-1)
				n := 0
				for _, goal := range []int{-1, 1} {
					at = at.Add(time.Second)
					ans := read(idtContextFrame(fmt.Sprint("match", i, goal), at, goal, x, -x, false))
					if decoder[discoveryKey(ans)]*(-float64(goal)*x) > 0 {
						n++
					}
				}
				if n == 2 {
					correct++
				}
			}
			results = append(results, map[string]any{"version": version, "pairs": correct, "relay": relay})
		}
		s1Write(t, filepath.Join(dir, "matched.json"), results)
	}
}

func TestHorizonGrowth(t *testing.T) {
	root := os.Getenv("F_ROOT")
	if root == "" {
		t.Skip()
	}
	b := NewBrainRuntime(nil)
	var records []any
	at := time.Unix(1800000000, 0).UTC()
	var total, learn int64
	for i := 0; i < 200; i++ {
		at = at.Add(time.Second)
		s := idtSensor(fmt.Sprint("growth", i), at)
		s.Source = "instrument"
		s.SessionID = "series"
		for j := 0; j < 3; j++ {
			f := idtField(fmt.Sprint("axis", j), fmt.Sprint("band", i%4), float64((i/4+j)%5-2)/2)
			f.Coordinates = []float64{float64(j - 1)}
			s.Fields = append(s.Fields, f)
		}
		b.SetClock(NewFixedClock(at))
		start := time.Now()
		o := idtObservation(t, b, s)
		total += time.Since(start).Nanoseconds()
		trace := b.activation.SnapshotState().LastTrace
		at = at.Add(time.Millisecond)
		b.SetClock(NewFixedClock(at))
		m := idtSensor(fmt.Sprint("consequence", i), at)
		m.Fields = []SensorField{idtField("read", "meter", float64(i%3-1))}
		outcome := idtObservation(t, b, m)
		start = time.Now()
		_, err := b.LearnExperience(learning.Experience{ExperienceID: fmt.Sprint("experience", i), Source: "bench", Weight: .9, Confidence: .9, LearningVersion: 2, NeuralSequence: [][]k.NodeID{idtPopulation(o), idtPopulation(outcome)}, NeuralData: trace.Data}, at)
		s1Check(t, err)
		learn += time.Since(start).Nanoseconds()
		if i == 0 || (i+1)%50 == 0 {
			path := filepath.Join(root, "growth-check.json")
			discoveryCheckpoint(t, b, path, at)
			stat, err := os.Stat(path)
			s1Check(t, err)
			nodes := b.brain.Registry.Nodes()
			syn, active := 0, 0
			for _, node := range nodes {
				for _, edge := range node.OutboundAll() {
					syn++
					if edge.Activation != 0 {
						active++
					}
				}
			}
			var mem runtime.MemStats
			runtime.ReadMemStats(&mem)
			records = append(records, map[string]any{"experiences": i + 1, "units": len(nodes), "populations": len(b.brain.ProjectionPopulations), "synapses": syn, "last_nonzero": active, "patterns": len(b.brain.Patterns.All()), "steps": b.activation.Microsteps(), "sensor_ns_sum": total, "learn_ns_sum": learn, "heap": mem.HeapAlloc, "bytes": stat.Size()})
		}
	}
	s1Write(t, filepath.Join(root, "growth.json"), records)
}

// Replay both pre-reconstruction and current sensor intents on the final build.
func TestHorizonCrossReplay(t *testing.T) {
	root := os.Getenv("F_ALL")
	if root == "" {
		t.Skip()
	}
	for _, v := range []string{"raw", "edge"} {
		parent := filepath.Join(root, "b", "revision", v, "revised-final.json")
		for _, arm := range []string{"b", "repo", "f"} {
			d := filepath.Join(root, arm, "decision", v)
			s1Write(t, filepath.Join(d, "final-replay.json"), phase2Replay(t, parent, filepath.Join(d, "decision-final.json"), filepath.Join(d, "decision.wal")))
		}
	}
}

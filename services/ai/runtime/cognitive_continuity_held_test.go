//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

type continuityHeldCase struct {
	Family      string
	Fields      map[string]SensorField
	Populations map[string][]k.NodeID
}

func continuityHeldSensor(id string, at time.Time, fields ...SensorField) SensorObservation {
	s := idtSensor(id, at)
	s.Source, s.Modality = "native-continuity-"+id, "continuity-measurement"
	s.Fields = fields
	return s
}

func continuityHeldLesson(t *testing.T, r *BrainRuntime, c continuityHeldCase, id, from, to, context string, at time.Time) {
	x := learning.Experience{
		ExperienceID: id, Source: "continuity-simulation", Weight: .9, Confidence: .9, LearningVersion: 2,
		NeuralSequence: [][]k.NodeID{c.Populations[from], c.Populations[to]},
	}
	if context != "" {
		x.NeuralContext = [][]k.NodeID{c.Populations[context]}
	}
	_, err := r.LearnExperience(x, at)
	s1Check(t, err)
}

func TestHorizonCognitiveContinuityHeld(t *testing.T) {
	root, out := os.Getenv("HORIZON_CONTINUITY_PACKAGE"), os.Getenv("HORIZON_CONTINUITY_HELD_OUT")
	if root == "" || out == "" {
		t.Skip("requires verified c645322 and the basic continuity gate")
	}
	for _, variant := range []string{"raw", "edge"} {
		t.Run(variant, func(t *testing.T) {
			t.Parallel()
			dir := filepath.Join(out, variant)
			s1Check(t, os.MkdirAll(dir, 0700))
			parent := filepath.Join(root, "evidence/scoped", variant, "repeated-final.json")
			r := uncaLoad(t, parent)
			at := r.nowLocked()
			wal := creditOpen(t, filepath.Join(dir, "curriculum.wal"), r)
			families := []string{"object-material", "measurement", "instrument", "spatial", "sequence", "causal"}
			cases := make([]continuityHeldCase, 64)
			for i := range cases {
				c := continuityHeldCase{Family: families[i%len(families)], Fields: map[string]SensorField{}, Populations: map[string][]k.NodeID{}}
				for n, role := range []string{"A", "D", "B", "C", "E", "F", "G"} {
					// Each scope identifies one simulated measurement channel.
					// Values and scope project through the usual sensor entry point.
					f := idtField(role, fmt.Sprintf("%s/%02d/channel-%d", c.Family, i, n), float64(3*n+1)/23)
					c.Fields[role] = f
					at = at.Add(time.Millisecond)
					c.Populations[role] = idtPopulation(idtObservation(t, r, continuityHeldSensor(fmt.Sprintf("calibration-%02d-%s", i, role), at, f)))
					if len(c.Populations[role]) != 4 {
						t.Fatal("unexpected sensor population size")
					}
				}
				for j := 0; j < 4; j++ {
					for _, link := range [][3]string{{"A", "B", ""}, {"D", "B", ""}, {"B", "C", "A"}, {"B", "E", "D"}, {"C", "F", "A"}, {"E", "G", "D"}} {
						at = at.Add(time.Millisecond)
						continuityHeldLesson(t, r, c, fmt.Sprintf("experience-%02d-%d-%s-%s", i, j, link[0], link[1]), link[0], link[1], link[2], at)
					}
				}
				cases[i] = c
				if i%16 == 15 {
					t.Logf("education %d/64", i+1)
				}
			}
			discoveryCheckpoint(t, r, filepath.Join(dir, "educated.json"), at)
			r.SetEventLog(nil)
			s1Check(t, wal.Close())
			scores := map[string]int{}
			var rows []map[string]any
			for i, c := range cases {
				cue, context, next, last := "A", "D", "C", "F"
				if i%2 == 1 {
					cue, context, next, last = "D", "A", "E", "G"
				}
				for _, test := range []struct {
					mode   string
					depth  int
					answer string
				}{
					{"context", 2, next}, {"composition", 3, last}, {"rejection", 2, ""}, {"irrelevant_context", 2, next},
				} {
					at = at.Add(time.Millisecond)
					id := fmt.Sprintf("held-%02d-%s", i, test.mode)
					field := c.Fields[cue]
					if test.mode == "rejection" && i%2 == 1 {
						actualContext := append(slices.Clone(c.Populations[cue]), c.Populations[context]...)
						_, err := r.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: at, Cycles: 1, ResetContext: true,
							NeuralTrace: &k.ObservationTrace{Context: [][]k.NodeID{actualContext}, Stimulus: [][]k.NodeID{c.Populations["B"]}}})
						s1Check(t, err)
					} else {
						if test.mode == "rejection" {
							field = c.Fields["B"]
						}
						fields := []SensorField{field}
						if test.mode == "irrelevant_context" {
							fields = append(fields, idtField("extra", fmt.Sprintf("held/aux-%02d", i), float64(i%8)/8))
						}
						idtObservation(t, r, continuityHeldSensor(id, at, fields...))
					}
					r.SetClock(NewFixedClock(at))
					before := r.activation.Microsteps()
					got, err := r.CognitiveThink(test.depth)
					s1Check(t, err)
					read, err := r.InterpretCognitive(got, Observation{})
					s1Check(t, err)
					var expected []k.NodeID
					if test.answer != "" {
						expected = c.Populations[test.answer]
					}
					pass := slices.Equal(expected, read.Answer.NodeIDs)
					if pass {
						scores[test.mode]++
					}
					rows = append(rows, map[string]any{"case": i, "family": c.Family, "test": test.mode, "expected": expected,
						"assessment": got.ThoughtAssessment, "answer": read.Answer.NodeIDs, "pass": pass,
						"microsteps": r.activation.Microsteps() - before, "knowledge_steps": got.ThoughtSteps})
				}
				if i%16 == 15 {
					t.Logf("held %d/64 scores %v", i+1, scores)
				}
			}
			s1Write(t, filepath.Join(dir, "curriculum-fields.json"), cases)
			s1Write(t, filepath.Join(dir, "held.json"), map[string]any{"scores": scores, "cases_per_score": 64, "traces": rows})
			if scores["context"] < 61 || scores["composition"] < 58 || scores["rejection"] < 61 {
				t.Errorf("held-out gate failed: %v", scores)
			}
		})
	}
}

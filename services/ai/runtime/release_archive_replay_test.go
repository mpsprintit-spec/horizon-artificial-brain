package runtime

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// Uses authenticated external fixtures; never commits trained Brain data to Git.
// HORIZON_RELEASE_FIXTURES points to the archive's new/ directory.
func TestReleaseArchivedReplay(t *testing.T) {
	root := os.Getenv("HORIZON_RELEASE_FIXTURES")
	if root == "" {
		t.Skip("verified external checkpoint and WAL required")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			dir := filepath.Join(root, brain)
			load := func(name string) (*BrainRuntime, time.Time, []byte) {
				t.Helper()
				path := filepath.Join(dir, name+".json")
				data, err := os.ReadFile(path)
				if err != nil {
					t.Fatal(err)
				}
				var env struct{ Timestamp time.Time }
				if err = json.Unmarshal(data, &env); err != nil || env.Timestamp.IsZero() {
					t.Fatalf("invalid checkpoint time: %v", err)
				}
				r := NewBrainRuntime(k.NewBrain())
				if err = r.RestoreCheckpoint(path); err != nil {
					t.Fatal(err)
				}
				r.SetClock(NewFixedClock(env.Timestamp))
				return r, env.Timestamp, data
			}
			from, _, _ := load("measured")
			later, at, expected := load("later")
			events, err := readEventSegment(filepath.Join(dir, "iv.wal"), from.LastSequence()+1)
			if err != nil || len(events) != 971 {
				t.Fatalf("expected 971 transactions, got %d: %v", len(events), err)
			}
			if err = replayEventLogFromSequence(from, events, from.LastSequence()+1); err != nil {
				t.Fatal(err)
			}
			from.SetClock(NewFixedClock(at))
			if from.LastSequence() != later.LastSequence() {
				t.Fatal("replay sequence differs")
			}
			gotPath := filepath.Join(t.TempDir(), "after.json")
			if err = from.Checkpoint(gotPath); err != nil {
				t.Fatal(err)
			}
			got, err := os.ReadFile(gotPath)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got, expected) {
				var a, b map[string]json.RawMessage
				if json.Unmarshal(expected, &a) != nil || json.Unmarshal(got, &b) != nil {
					t.Fatal("invalid comparison")
				}
				for key, value := range a {
					if !bytes.Equal(value, b[key]) {
						t.Logf("different checkpoint field: %s", key)
					}
				}
				t.Fatal("clean replay differs from authenticated final checkpoint")
			}
			t.Logf("replay %d: exact checkpoint bytes", len(events))
			raw, err := os.ReadFile(filepath.Join(dir, "ivpop.json"))
			if err != nil {
				t.Fatal(err)
			}
			var p map[string][]k.NodeID
			if err = json.Unmarshal(raw, &p); err != nil {
				t.Fatal(err)
			}
			for _, r := range []*BrainRuntime{from, later} {
				now := at
				for i := 0; i < 8; i++ {
					n := fmt.Sprintf("iv%02d", i)
					now = now.Add(time.Millisecond)
					seed := append(slices.Clone(p[n+"Q"]), p[n+"Y"]...)
					id := n + "held"
					r.SetClock(NewFixedClock(now))
					_, err := r.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: now, ResetContext: true, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{seed}}})
					if err != nil {
						t.Fatal(err)
					}
					now = now.Add(time.Millisecond)
					r.SetClock(NewFixedClock(now))
					out, err := r.CognitiveThink(2)
					if err != nil || out.ThoughtAssessment == nil || !slices.Equal(out.ThoughtAssessment.NodeIDs, p[n+"B"]) {
						t.Fatalf("corrected recall %s failed: %v", n, err)
					}
				}
			}
			t.Log("corrected recall: 8/8 after restore and 8/8 after replay")
		})
	}
}

// Audit actual V6 input/reader pairs rather than reusing the historical answers.
// This is a readout-retention panel, not a new proof of routing or selection.
func TestReleaseArchivedNumericalReads(t *testing.T) {
	root := os.Getenv("HORIZON_RELEASE_FIXTURES")
	if root == "" {
		t.Skip("verified external checkpoint and native trace panel required")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			r := NewBrainRuntime(k.NewBrain())
			if err := r.RestoreCheckpoint(filepath.Join(root, brain, "later.json")); err != nil {
				t.Fatal(err)
			}
			for _, name := range []string{"historical-composition", "structural-native", "use-historical", "use-single-educated"} {
				path := filepath.Join(root, "..", "ret", "later", brain, "retention", "baseline", "numeric", name+".jsonl")
				f, err := os.Open(path)
				if err != nil {
					t.Fatal(err)
				}
				dec := json.NewDecoder(f)
				count, rows := 0, 0
				for {
					var row struct {
						Execution *NumericalExecution `json:"execution"`
						Run       *NumericalExecution `json:"run"`
					}
					if err = dec.Decode(&row); err == io.EOF {
						break
					} else if err != nil {
						t.Fatal(err)
					}
					rows++
					run := row.Execution
					if run == nil {
						run = row.Run
					}
					if run == nil {
						t.Fatal("missing archived execution")
					}
					for _, inv := range run.Invocations {
						if inv.Input == nil || inv.Read == nil || inv.Fact == nil {
							continue
						}
						got, err := r.brain.DirectHandoffRead(r.composition.Config, inv.Reader, *inv.Input, inv.Fact.ProducedAt)
						if err != nil || got.Status != inv.Read.Status || got.Accepted != inv.Read.Accepted || !reflect.DeepEqual(got.NResolution, inv.Read.NResolution) {
							t.Fatalf("%s row %d reader %v differs: got=%+v want=%+v err=%v", name, rows, inv.Reader, got.NResolution, inv.Read.NResolution, err)
						}
						count++
					}
				}
				f.Close()
				if count == 0 {
					t.Fatalf("empty readout panel %s", name)
				}
				t.Logf("%s: %d/%d recorded numerical invocations match (%d rows)", name, count, count, rows)
			}
		})
	}
}

// Repeat the archived causal controls on detached diagnostic copies using
// the native runtime. No intervention is committed to the Brain or journal.
func TestReleaseArchivedCausalControls(t *testing.T) {
	root := os.Getenv("HORIZON_RELEASE_FIXTURES")
	if root == "" {
		t.Skip("verified external checkpoint and causal references required")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			dir := filepath.Join(root, brain)
			read := func(name string, into any) {
				t.Helper()
				data, err := os.ReadFile(filepath.Join(dir, name))
				if err != nil {
					t.Fatal(err)
				}
				if err = json.Unmarshal(data, into); err != nil {
					t.Fatal(err)
				}
			}
			var p map[string][]k.NodeID
			read("ivpop.json", &p)
			var refs []struct {
				Mode        string
				Case        int
				First, Last *k.PredictionAssessment
				B, T        bool
			}
			read("recheck.json", &refs)
			for _, mode := range []string{"oldpattern", "noB", "noedges"} {
				r := NewBrainRuntime(k.NewBrain())
				if err := r.RestoreCheckpoint(filepath.Join(dir, "later.json")); err != nil {
					t.Fatal(err)
				}
				now := r.nowLocked()
				corrected, old := 0, 0
				for i := 0; i < 8; i++ {
					n := fmt.Sprintf("iv%02d", i)
					ids := func(a string) []k.NodeID { return p[n+a] }
					count := 0
					if mode == "noedges" {
						for _, target := range []string{"B", "T"} {
							for _, x := range ids("X") {
								for _, y := range ids(target) {
									if s := r.brain.Registry.GetByID(x).FindDynamicSynapse(y, false); s != nil {
										s.Weight, s.Dynamic.Weight = 0, 0
										count++
									}
								}
							}
						}
						if count != 32 {
							t.Fatal("unexpected edge count", count)
						}
					} else {
						target := "T"
						if mode == "noB" {
							target = "B"
						}
						for _, pat := range r.brain.Patterns.All() {
							if pat.Observation == nil {
								continue
							}
							f := pat.Observation.Stimulus
							if len(f) != 2 || !slices.Equal(f[0], ids("X")) || !slices.Equal(f[1], ids(target)) {
								continue
							}
							count++
							if target == "T" {
								pat.Weight, pat.Confidence = .95, .95
							} else {
								pat.Weight = 0
							}
						}
						if count != 4 {
							t.Fatal("unexpected pattern count", count)
						}
					}
					now = now.Add(time.Millisecond)
					r.SetClock(NewFixedClock(now))
					id := n + "held"
					first, err := r.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: now, ResetContext: true, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{append(slices.Clone(ids("Q")), ids("Y")...)}}})
					if err != nil {
						t.Fatal(err)
					}
					now = now.Add(time.Millisecond)
					r.SetClock(NewFixedClock(now))
					last, err := r.CognitiveThink(2)
					if err != nil || last.ThoughtAssessment == nil {
						t.Fatalf("missing thought: %v", err)
					}
					b, o := slices.Equal(last.ThoughtAssessment.NodeIDs, ids("B")), slices.Equal(last.ThoughtAssessment.NodeIDs, ids("T"))
					matched := false
					for _, ref := range refs {
						if ref.Mode != mode || ref.Case != i {
							continue
						}
						if ref.B != b || ref.T != o || !reflect.DeepEqual(first.PredictionAssessment, ref.First) || !reflect.DeepEqual(last.ThoughtAssessment, ref.Last) {
							t.Fatalf("causal assessment changed: %s/%d B=%v T=%v", mode, i, b, o)
						}
						matched = true
					}
					if !matched {
						t.Fatal("missing archived causal reference")
					}
					if b {
						corrected++
					}
					if o {
						old++
					}
				}
				t.Logf("%s: 8/8 exact assessments, corrected=%d old=%d", mode, corrected, old)
			}
		})
	}
}

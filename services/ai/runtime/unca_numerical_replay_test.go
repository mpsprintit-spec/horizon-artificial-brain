//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func uncaFinalStage(t *testing.T, u uncaNumericalStudy, arm string, n int) (string, string) {
	t.Helper()
	dir := filepath.Join(u.output, "learn", arm)
	wal := filepath.Join(dir, "education.wal")
	if n == 0 {
		return u.base, wal
	}
	path := filepath.Join(t.TempDir(), "checkpoint.json")
	uncaRestore(t, filepath.Join(dir, fmt.Sprintf("stage-%03d.json.zst", n)), path)
	t.Cleanup(func() { _ = os.Remove(path) })
	return path, wal
}

func uncaReplayEpisodes(t *testing.T, u uncaNumericalStudy, state, wal string) map[string]any {
	t.Helper()
	record := phase2Replay(t, u.base, state, wal)
	live, restored := uncaLoad(t, state), uncaLoad(t, u.base)
	events, err := readEventSegment(wal, restored.LastSequence()+1)
	s1Check(t, err)
	var committed []LoggedEvent
	for _, event := range events {
		if event.Sequence <= live.LastSequence() {
			committed = append(committed, event)
		}
	}
	s1Check(t, replayEventLogFromSequence(restored, committed, restored.LastSequence()+1))
	s, x := u.fixture(t, live)
	at := live.nowLocked().Add(time.Second)
	var traces []string
	for _, row := range u.rows(t, "held") {
		a, err := live.ExecuteLearnedNumerical(uncaNumericalPacket(s, x, live, phase3CalRow(row), "replay-reservoir", at))
		s1Check(t, err)
		b, err := restored.ExecuteLearnedNumerical(uncaNumericalPacket(s, x, restored, phase3CalRow(row), "replay-reservoir", at))
		s1Check(t, err)
		for _, result := range []*NumericalExecution{&a, &b} {
			result.SelectionCostNS, result.InvocationCostNS, result.TransferCostNS, result.ElapsedNS = 0, 0, 0, 0
		}
		digest := k.NativeDigest(a)
		if digest != k.NativeDigest(b) {
			t.Fatal("restored one-cycle consumption trace differs at", row.ID)
		}
		traces = append(traces, digest)
		at = at.Add(time.Millisecond)
	}
	record["trace_digests"] = traces
	return record
}

func TestUNCANumericalReplay(t *testing.T) {
	u := uncaNumericalSetup(t)
	var learning uncaNumericalResults
	phase2Read(t, filepath.Join(u.output, "learn", "learning.json"), &learning)
	report := map[string]any{}
	for _, arm := range uncaArms {
		path, wal := uncaFinalStage(t, u, arm, learning.End)
		if arm == "D" {
			report[arm] = uncaReplayEpisodes(t, u, path, wal)
		} else {
			report[arm] = phase2Replay(t, u.base, path, wal)
		}
		s1Check(t, os.Remove(path))
	}
	var base, last []string
	for _, arm := range []string{"B", "D", "G", "H"} {
		path, _ := uncaFinalStage(t, u, arm, learning.End)
		r := uncaLoad(t, path)
		base = append(base, arm)
		last = append(last, k.NativeDigest(r.brain.BrainState.NResolution))
		s1Check(t, os.Remove(path))
	}
	report["resolution_snapshot_digests"] = map[string]any{"arms": base, "digests": last}
	s1Write(t, filepath.Join(u.study.p.out, "replay.json"), report)
}

func uncaRetentionAt(t *testing.T, u uncaNumericalStudy, path, name string, at time.Time) map[string]any {
	t.Helper()
	r := uncaLoad(t, path)
	s, _ := u.fixture(t, r)
	s.p.out = filepath.Join(u.study.p.out, name)
	s1Check(t, os.MkdirAll(s.p.out, 0700))
	var selection, oldSelection []phase2SelectionRow
	var newCalor, oldCalor []phase2CoupledRow
	phase2Read(t, filepath.Join(s.protocol, "selection-held.json"), &selection)
	phase2Read(t, filepath.Join(os.Getenv("HORIZON_PHASE2_SELECTION_PROTOCOL"), "selection-held.json"), &oldSelection)
	phase2Read(t, filepath.Join(s.protocol, "composition-held.json"), &newCalor)
	phase2Read(t, filepath.Join(s.p.protocol, "coupled-held.json"), &oldCalor)
	trace := phase3Trace(t, filepath.Join(s.p.out, "historical-composition.jsonl"))
	result := map[string]any{"numeric_and_meter": s.historicalCalibration(t, r),
		"phase3_single_selection":   phase3SelectionPanel(t, s, path, "single-educated", NumericalSingleCycle, selection, at),
		"phase3_single_composition": uncaNumericalScoreAt(t, u, path, newCalor, "phase3", "retention-phase3", at, trace),
		"historical_composition":    uncaNumericalScoreAt(t, u, path, oldCalor, "phase2", "retention-phase2", at, trace),
		"structural":                phase3StructuralPanel(t, s, path, at), "size": phase3StateSize(t, path)}
	var original phase3Study = u.study
	original.p.out = s.p.out
	result["historical_selection"] = phase3SelectionPanel(t, original, path, "historical", NumericalContinuation, oldSelection, at)
	return result
}

func TestUNCANumericalRetention(t *testing.T) {
	u := uncaNumericalSetup(t)
	var learning uncaNumericalResults
	phase2Read(t, filepath.Join(u.output, "learn", "learning.json"), &learning)
	report := map[string]any{"stage": learning.End, "parent_size": phase3StateSize(t, u.base)}
	for _, arm := range []string{"B", "D"} {
		path, _ := uncaFinalStage(t, u, arm, learning.End)
		r := uncaLoad(t, path)
		at := r.nowLocked()
		p := u
		p.study.p.out = filepath.Join(u.study.p.out, arm)
		s1Check(t, os.MkdirAll(p.study.p.out, 0700))
		result := map[string]any{"immediate": uncaRetentionAt(t, p, path, "immediate", at.Add(time.Second))}
		delayedAt := at.Add(24 * time.Hour)
		delayed := filepath.Join(p.study.p.out, "final-delayed.json")
		wal, err := OpenEventLog(filepath.Join(p.study.p.out, "delay.wal"))
		s1Check(t, err)
		r.SetEventLog(wal)
		phase2Advance(t, r, p.study.p.ports, "unca-resumption-24h-other-context", delayedAt)
		r.SetEventLog(nil)
		s1Check(t, wal.Close())
		heatCheckpoint(t, r, delayed, delayedAt)
		result["delayed"] = uncaRetentionAt(t, p, delayed, "delayed", delayedAt.Add(time.Second))
		result["delay_elapsed_hours"] = delayedAt.Sub(at).Hours()
		result["delayed_replay"] = phase2Replay(t, path, delayed, filepath.Join(p.study.p.out, "delay.wal"))
		report[arm] = result
		uncaCompress(t, delayed)
	}
	if learning.Best != 0 && learning.Best != learning.End {
		best, _ := uncaFinalStage(t, u, "D", learning.Best)
		report["development_choice"] = uncaRetentionAt(t, u, best, "best", uncaLoad(t, best).nowLocked().Add(time.Second))
	}
	s1Write(t, filepath.Join(u.study.p.out, "retention.json"), report)
}

func TestUNCANumericalLearnedParameterIntervention(t *testing.T) {
	u := uncaNumericalSetup(t)
	var learning uncaNumericalResults
	phase2Read(t, filepath.Join(u.output, "learn", "learning.json"), &learning)
	ancestor := uncaLoad(t, u.base)
	report := map[string]any{}
	for _, arm := range []string{"B", "D"} {
		path, _ := uncaFinalStage(t, u, arm, learning.End)
		copy := uncaLoad(t, path)
		s, x := u.fixture(t, copy)
		var changed []map[string]any
		for _, feature := range copy.brain.BrainState.NResolution.Features {
			source := copy.brain.Registry.GetByID(feature.Node)
			original := ancestor.brain.Registry.GetByID(feature.Node)
			for _, target := range x.Readers[2] {
				for _, inhibitory := range []bool{true, false} {
					syn := source.FindDynamicSynapse(target, inhibitory)
					var old float64
					if original != nil {
						if prior := original.FindDynamicSynapse(target, inhibitory); prior != nil {
							old = prior.Dynamic.Weight
						}
					}
					if syn == nil || syn.Dynamic.Weight == old {
						continue
					}
					changed = append(changed, map[string]any{"source": feature.Node, "receiver": target,
						"inhibitory": inhibitory, "previous": old, "learned": syn.Dynamic.Weight})
					syn.Dynamic.Weight, syn.Weight = old, old
				}
			}
		}
		trace := phase3Trace(t, filepath.Join(u.study.p.out, "learned-parameter-cut-"+arm+".jsonl"))
		score := uncaNumericalReadPanel(t, u, copy, s, x, u.rows(t, "held"), "restored-prior-terminal-weights",
			"reservoir-held", copy.nowLocked().Add(time.Second), trace)
		report[arm] = map[string]any{"changes": changed, "score": score}
	}
	s1Write(t, filepath.Join(u.study.p.out, "learned-parameter-cut.json"), report)
}

func BenchmarkUNCANumerical(b *testing.B) {
	u := uncaNumericalSetup(b)
	row := u.rows(b, "development")[0]
	for _, mode := range []string{"native", "bound", "two-execution-counterfactual"} {
		b.Run(mode, func(b *testing.B) {
			r := uncaLoad(b, u.base)
			s, x := u.fixture(b, r)
			at := r.nowLocked().Add(time.Second)
			var altered *BrainRuntime
			if mode == "two-execution-counterfactual" {
				altered = uncaLoad(b, u.base)
				// Keep the diagnostic copies isolated from the measured runtime.
				terminal := altered.brain.DirectHandoffQuery(numericalTransitionQuery(phase2CoupledDomain(s.d, false), 0))
				cuts := phase3Cut(altered, phase3Next, func(trace *k.ObservationTrace) bool {
					return handIDS(trace.Stimulus[len(trace.Stimulus)-1], terminal)
				})
				if cuts == 0 {
					b.Fatal("diagnostic intervention found no recipient")
				}
			}
			var bindingNS, selectionNS, invocationNS, transferNS, cpuBound int64
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				caseRow := row
				caseRow.ID = fmt.Sprintf("bench-%06d", i)
				stamp := at.Add(time.Duration(i) * time.Millisecond)
				req := uncaNumericalPacket(s, x, r, phase3CalRow(caseRow), "benchmark", stamp)
				var run NumericalExecution
				if mode == "bound" {
					start := time.Now()
					session := ucNewNumerical(r)
					var cmd *ucNumericalCommand
					var err error
					run, cmd, err = session.execute(req)
					if err != nil || cmd == nil {
						b.Fatalf("bound execution: %v", err)
					}
					bindingNS += time.Since(start).Nanoseconds() - run.ElapsedNS
					_, observed, _ := uncaAction(caseRow, run, cmd, stamp, time.Duration(s.d.StepMS)*time.Millisecond)
					start = time.Now()
					if err := session.acknowledge(observed.Action); err != nil {
						b.Fatal(err)
					}
					if _, err := session.observe(observed); err != nil {
						b.Fatal(err)
					}
					cpuBound += time.Since(start).Nanoseconds()
				} else {
					var err error
					run, err = r.ExecuteLearnedNumerical(req)
					if err != nil || len(run.Conclusions) != 1 {
						b.Fatalf("native execution: %v", err)
					}
					if altered != nil {
						req.Revision = altered.LastSequence()
						if _, err := altered.ExecuteLearnedNumerical(req); err != nil {
							b.Fatal(err)
						}
					}
				}
				selectionNS += run.SelectionCostNS
				invocationNS += run.InvocationCostNS
				transferNS += run.TransferCostNS
			}
			b.StopTimer()
			b.ReportMetric(float64(selectionNS)/float64(b.N), "selection-ns/op")
			b.ReportMetric(float64(invocationNS)/float64(b.N), "invocation-ns/op")
			b.ReportMetric(float64(transferNS)/float64(b.N), "transfer-ns/op")
			if mode == "bound" {
				b.ReportMetric(float64(bindingNS)/float64(b.N), "ticket-ns/op")
				b.ReportMetric(float64(cpuBound)/float64(b.N), "ack-and-observe-ns/op")
			}
		})
	}
}

// Confirm the archive's recorded successful delivery can be checked separately
// from the learner. All scalar comparisons use an absolute numeric tolerance.
func TestUNCANumericalReceiptEvidenceMatchesWAL(t *testing.T) {
	u := uncaNumericalSetup(t)
	episodes, err := os.Open(filepath.Join(u.output, "learn", "D", "episodes.jsonl"))
	s1Check(t, err)
	defer episodes.Close()
	decoder := json.NewDecoder(episodes)
	var feeds []k.CompositionExposure
	var digests []string
	type record struct {
		Receipt        *ucNumericalReceipt    `json:"receipt"`
		NativeExposure *k.CompositionExposure `json:"native_exposure"`
		ReceiptDigests []string               `json:"receipt_digests"`
	}
	byID := map[string]ucNumericalReceipt{}
	for {
		var entry record
		err := decoder.Decode(&entry)
		if err == io.EOF {
			break
		}
		s1Check(t, err)
		if entry.Receipt != nil {
			o := entry.Receipt
			byID[o.Outcome.Action.Command.Episode] = *o
		}
		if entry.NativeExposure != nil {
			e := entry.NativeExposure
			if e.CausalGroup != "consumed:"+k.NativeDigest(entry.ReceiptDigests) {
				t.Fatal("native exposure has no matching set of receipt digests")
			}
			for _, set := range [][]k.NObservation{e.Resolution.Fit, e.Resolution.Check} {
				for _, sample := range set {
					o, ok := byID[sample.EpisodeID]
					if !ok || !sample.ObservedAt.Equal(o.Outcome.At) ||
						math.Abs(sample.Outcome-o.Outcome.Residual-o.Outcome.Action.Applied) > u.design.Epsilon ||
						k.NativeDigest(sample.Input.Sequence) != k.NativeDigest(o.Evidence.Input.Sequence) ||
						k.NativeDigest(sample.Input.MeasurementError) != k.NativeDigest(o.Evidence.Input.MeasurementError) {
						t.Fatal("native V6 lesson does not reconstruct the recorded consumption", sample.EpisodeID)
					}
				}
			}
			feeds = append(feeds, *e)
			digests = append(digests, entry.ReceiptDigests...)
		}
	}
	if len(feeds) == 0 {
		t.Fatal("no native exposures used authentic receipts")
	}
	base := uncaLoad(t, u.base)
	wal := filepath.Join(u.output, "learn", "D", "education.wal")
	events, err := readEventSegment(wal, base.LastSequence()+1)
	s1Check(t, err)
	var actual []k.CompositionExposure
	for _, event := range events {
		if event.CompositionExposure != nil {
			actual = append(actual, *event.CompositionExposure)
		}
	}
	if k.NativeDigest(actual) != k.NativeDigest(feeds) {
		t.Fatal("archive contains a different numerical lesson from the durable WAL")
	}
	s1Write(t, filepath.Join(u.study.p.out, "receipt-wal.json"), map[string]any{"verified_receipts": len(digests),
		"native_exposures": len(feeds), "journal_events": len(events), "exposures_digest": k.NativeDigest(feeds)})
}

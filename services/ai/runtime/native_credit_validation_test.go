//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestNativeCreditRetention(t *testing.T) {
	u := uncaNumericalSetup(t)
	base, out := creditPath(t, u)
	var d creditProtocol
	var held []creditCase
	creditInputs(t, "protocol", &d)
	creditInputs(t, "held", &held)
	final := filepath.Join(out, "D", fmt.Sprintf("stage-%03d.json", d.Stages[len(d.Stages)-1]))
	r := uncaLoad(t, final)
	at := r.nowLocked().Add(24 * time.Hour)
	delayed := filepath.Join(out, "delayed.json")
	wal := creditOpen(t, filepath.Join(out, "delay.wal"), r)
	phase2Advance(t, r, u.study.p.ports, "credit-24h-observation-different-context", at)
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	heatCheckpoint(t, r, delayed, at)
	report := map[string]any{"delay_hours": 24, "delay_recovery": phase2Replay(t, final, delayed, filepath.Join(out, "delay.wal"))}
	for _, x := range []struct{ label, path string }{{"parent", base}, {"immediate", final}, {"delayed", delayed}} {
		t.Run(x.label, func(t *testing.T) {
			original := uncaLoad(t, x.path)
			stamp := original.nowLocked().Add(time.Second)
			dir := filepath.Join(u.study.p.out, x.label)
			s1Check(t, os.MkdirAll(dir, 0700))
			dcHistoricalLoaded(t, original, u.study.historical, dir)
			p := s1Pop(t, u.study.historical)
			ae := map[string]any{"ad": e1Retention(t, x.path, p), "e1": e1Measure(t, x.path, p)}
			s1Write(t, filepath.Join(dir, "ae.json"), ae)
			capabilities := uncaRetentionAt(t, u, x.path, x.label, stamp)
			retention := map[string]any{"capability": capabilities, "ae": ae,
				"heat_compensation": uncaNumericalScoreAt(t, u, x.path, u.rows(t, "held"), "compensation-retention", "retention-compensator", stamp, nil)}
			if x.label != "parent" {
				retention["credit_selection"] = creditEval(t, u, uncaLoad(t, x.path), held, d.Tolerance, true, false, nil, d.Tie)
			}
			s1Write(t, filepath.Join(dir, "retention.json"), retention)
			report[x.label] = retention
		})
	}
	s1Write(t, filepath.Join(u.study.p.out, "retention.json"), report)
}

func TestNativeCreditReplay(t *testing.T) {
	u := uncaNumericalSetup(t)
	base, out := creditPath(t, u)
	var d creditProtocol
	var held []creditCase
	creditInputs(t, "protocol", &d)
	creditInputs(t, "held", &held)
	last := d.Stages[len(d.Stages)-1]
	start := filepath.Join(out, "start.json")
	report := map[string]any{"start": phase2Replay(t, base, start, filepath.Join(out, "affordances.wal"))}
	learned := map[string]map[string]*k.CompositionExposure{}
	for _, name := range creditArms {
		dir := filepath.Join(out, name)
		final := filepath.Join(dir, fmt.Sprintf("stage-%03d.json", last))
		wal := filepath.Join(dir, "education.wal")
		report[name] = phase2Replay(t, start, final, wal)
		fromLog, incumbent := uncaLoad(t, start), uncaLoad(t, final)
		events, err := readEventSegment(wal, fromLog.LastSequence()+1)
		s1Check(t, err)
		events = slices.DeleteFunc(events, func(e LoggedEvent) bool { return e.Sequence > incumbent.LastSequence() })
		learned[name] = map[string]*k.CompositionExposure{}
		for _, e := range events {
			if e.CompositionExposure != nil {
				if !e.CompositionExposure.TrainingOnly {
					t.Fatal("educational fit entered WAL without its scene boundary")
				}
				key := e.CompositionExposure.ID[len("transition:choice-X"):]
				learned[name][key] = e.CompositionExposure
			}
		}
		if name != "D" {
			continue
		}
		s1Check(t, replayEventLogFromSequence(fromLog, events, fromLog.LastSequence()+1))
		f := creditSetupFixture(t, incumbent, u, false, time.Time{})
		at := incumbent.nowLocked().Add(2 * time.Second)
		fromLog.SetClock(NewFixedClock(incumbent.nowLocked()))
		var hashes []string
		for i, row := range held {
			stamp := at.Add(time.Duration(i) * time.Millisecond)
			a, err := incumbent.ExecuteLearnedNumerical(creditRequest(incumbent, f, row, stamp, d.Tolerance, false, true, false))
			s1Check(t, err)
			b, err := fromLog.ExecuteLearnedNumerical(creditRequest(fromLog, f, row, stamp, d.Tolerance, false, true, false))
			s1Check(t, err)
			for _, run := range []*NumericalExecution{&a, &b} {
				run.ElapsedNS, run.SelectionCostNS, run.InvocationCostNS, run.TransferCostNS = 0, 0, 0, 0
				if run.Choice != nil {
					run.Choice.EstimateNS = 0
				}
			}
			hash := k.NativeDigest(a)
			if hash != k.NativeDigest(b) {
				t.Fatal("one-cycle trace changed after replay", row.ID)
			}
			hashes = append(hashes, hash)
		}
		report["one_cycle_digests"] = hashes
	}
	if len(learned["C"]) != len(learned["D"]) {
		t.Fatal("compared complete and bound inputs in unequal numbers")
	}
	same := 0
	for key, e := range learned["C"] {
		b := learned["D"][key]
		if b == nil || k.NativeDigest(e.Resolution) != k.NativeDigest(b.Resolution) {
			t.Fatal("C and D did not receive identical numerical inputs and observed outcomes", key)
		}
		same++
	}
	report["matching_complete_and_bound_lessons"] = same
	s1Write(t, filepath.Join(u.study.p.out, "replay.json"), report)
}

type creditAuditPattern struct {
	Result             k.NodeID
	Weight, Confidence float64
	Frequency          int64
}

func creditPatterns(r *BrainRuntime) map[k.PatternID]creditAuditPattern {
	out := map[k.PatternID]creditAuditPattern{}
	for _, p := range r.brain.Patterns.All() {
		out[p.ID] = creditAuditPattern{p.Result, p.Weight, p.Confidence, p.Frequency}
	}
	return out
}

func creditObservedProbe(t *testing.T, u uncaNumericalStudy, base string, row creditCase, useFeedback bool) map[string]any {
	r := uncaLoad(t, base)
	s, x := u.fixture(t, r)
	at := r.nowLocked().Add(time.Second)
	req := uncaNumericalPacket(s, x, r, row.phase2SelectionRow, "credit-observed-probe", at)
	req.SelectedReadsOnly = true
	run, err := r.ExecuteLearnedNumerical(req)
	s1Check(t, err)
	before := creditPatterns(r)
	frozen := r.activation.SnapshotState().ObservationPrediction
	physical := creditMeasure(creditFixture{study: s, ports: x}, row, run, false)
	meterPolarity := 0
	if physical.Residual[0] >= 0 {
		meterPolarity = 1
	}
	episode := row.ID
	if !useFeedback {
		episode += "-unrelated"
	}
	outcome := Event{ID: row.ID + "-observed-meter", EpisodeID: episode, ResetContext: !useFeedback, Cycles: 1,
		Timestamp: at.Add(choiceMeterStep), NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{s.p2.Sensor[0][meterPolarity]}}}
	_, err = r.CognitiveProcess(outcome)
	s1Check(t, err)
	changed := make(map[k.PatternID][2]creditAuditPattern)
	for id, after := range creditPatterns(r) {
		if b := before[id]; b != after {
			changed[id] = [2]creditAuditPattern{b, after}
		}
	}
	post := r.activation.PreviewLearnedPopulation(req.Seed, at.Add(2*choiceMeterStep))
	return map[string]any{"run": run, "observed_residual": physical.Residual[0], "observation": outcome, "changed_patterns": changed,
		"frozen_prior": frozen, "next_population": post}
}

func TestNativeCreditAudit(t *testing.T) {
	u := uncaNumericalSetup(t)
	base, _ := creditPath(t, u)
	var development []creditCase
	creditInputs(t, "development", &development)
	traces := phase3Trace(t, filepath.Join(u.study.p.out, "observed-feedback.jsonl"))
	for _, row := range development[:8] {
		s1Check(t, traces.Encode(map[string]any{"case": row, "factual": creditObservedProbe(t, u, base, row, true),
			"disjoint": creditObservedProbe(t, u, base, row, false)}))
	}
	// Check the previously colliding pairs on the authenticated final Brain.
	u.base = base
	var selection []phase2SelectionRow
	phase2Read(t, filepath.Join(u.study.protocol, "selection-held.json"), &selection)
	s1Write(t, filepath.Join(u.study.p.out, "collision.json"), uncaSelectionCollisions(t, u, selection))
}

func BenchmarkNativeCredit(b *testing.B) {
	u := uncaNumericalSetup(b)
	var d creditProtocol
	var rows []creditCase
	root := os.Getenv("HORIZON_CREDIT_PROTOCOL")
	phase2Read(b, filepath.Join(root, "protocol.json"), &d)
	phase2Read(b, filepath.Join(root, "development.json"), &rows)
	for _, mode := range []string{"parent", "integrated", "binding"} {
		b.Run(mode, func(b *testing.B) {
			path := os.Getenv("HORIZON_CREDIT_BASE")
			if mode != "parent" {
				path = filepath.Join(u.output, "credit", "D", fmt.Sprintf("stage-%03d.json", d.Stages[len(d.Stages)-1]))
			}
			r := uncaLoad(b, path)
			at := r.nowLocked().Add(2 * time.Second)
			s, x := u.fixture(b, r)
			f := creditFixture{study: s, ports: x}
			if mode != "parent" {
				f = creditSetupFixture(b, r, u, false, time.Time{})
			}
			var selection, execution, receipt int64
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				row, stamp := rows[i%len(rows)], at.Add(time.Duration(i)*time.Millisecond)
				row.ID = fmt.Sprintf("credit-benchmark-%06d", i)
				req := creditRequest(r, f, row, stamp, d.Tolerance, mode == "binding", mode == "integrated", false)
				var run NumericalExecution
				var err error
				if mode == "binding" {
					session := ucChoiceSession{r: r}
					start := time.Now()
					var ticket *ucChoiceTicket
					run, ticket, err = session.execute(req)
					if err != nil || ticket == nil {
						b.Fatal("benchmark could not issue receipt ticket", err)
					}
					receipt += time.Since(start).Nanoseconds() - run.ElapsedNS
					result := creditMeasure(f, row, run, false)
					start = time.Now()
					a := ucChoiceAction{Ticket: *ticket, ID: row.ID + "-actuation", Device: "reservoir", At: stamp.Add(choiceMeterStep / 2)}
					if err = session.acknowledge(a); err != nil {
						b.Fatal(err)
					}
					if _, err = session.observe(ucChoiceObservation{Action: a, SampleID: row.ID + "-meter", At: stamp.Add(choiceMeterStep), NetReturn: result.Utility}); err != nil {
						b.Fatal(err)
					}
					receipt += time.Since(start).Nanoseconds()
				} else {
					if mode == "parent" {
						req.Choice = nil
					}
					run, err = r.ExecuteLearnedNumerical(req)
					if err != nil || run.CognitiveCycles != 1 {
						b.Fatal("benchmark failed to run one cycle", err)
					}
				}
				selection += run.SelectionCostNS
				execution += run.InvocationCostNS + run.TransferCostNS
			}
			b.StopTimer()
			b.ReportMetric(float64(selection)/float64(b.N), "selection-ns/op")
			b.ReportMetric(float64(execution)/float64(b.N), "execution-ns/op")
			if receipt != 0 {
				b.ReportMetric(float64(receipt)/float64(b.N), "binding-ns/op")
			}
		})
	}
}

func TestNativeCreditControls(t *testing.T) {
	u := uncaNumericalSetup(t)
	base, out := creditPath(t, u)
	var d creditProtocol
	var held, development []creditCase
	creditInputs(t, "protocol", &d)
	creditInputs(t, "held", &held)
	creditInputs(t, "development", &development)
	last := d.Stages[len(d.Stages)-1]
	stage := func(arm string) string { return filepath.Join(out, arm, fmt.Sprintf("stage-%03d.json", last)) }
	control := map[string]any{}
	for _, mode := range []string{"complete-unbound", "bound", "coefficients-ablated", "uneducated"} {
		path := stage("D")
		if mode == "complete-unbound" {
			path = stage("C")
		}
		if mode == "uneducated" {
			path = filepath.Join(out, "start.json")
		}
		r := uncaLoad(t, path)
		removed := 0
		if mode == "coefficients-ablated" {
			for i := 0; i < 4; i++ {
				removed += phase2Ablate(t, r, numericalTransitionQuery(creditDomain(i), 0))
			}
		}
		trace := phase3Trace(t, filepath.Join(u.study.p.out, mode+".jsonl"))
		control[mode] = map[string]any{"weights_removed": removed,
			"score": creditEval(t, u, r, held, d.Tolerance, true, false, trace, d.Tie)}
	}
	// A genuine fresh numerical read is present at this endpoint. Verify
	// whether the pulse-level boundary additionally acknowledged it.
	control["legacy_consumption"] = uncaLegacyBindingProbe(t, u, u.rows(t, "development"))
	control["before_shape"] = phase3StateSize(t, base)
	control["after_shape"] = phase3StateSize(t, stage("D"))
	s1Write(t, filepath.Join(u.study.p.out, "causal-controls.json"), control)

	var missing []creditCase
	creditInputs(t, "missing", &missing)
	var assessment map[string]map[string]creditScore
	phase2Read(t, filepath.Join(out, "assessment.json"), &assessment)
	for _, name := range creditEvalArms {
		path := stage(name)
		if name == "E" || name == "F" {
			path = stage("D")
		}
		trace := phase3Trace(t, filepath.Join(u.study.p.out, "missing-released-"+name+".jsonl"))
		assessment["missing"][name] = creditEval(t, u, uncaLoad(t, path), missing, d.Tolerance, name == "E" || name == "G", true, trace, d.Tie)
	}
	s1Write(t, filepath.Join(out, "assessment.json"), assessment)

	t.Run("ordering-distance", func(t *testing.T) {
		trace := phase3Trace(t, filepath.Join(u.study.p.out, "ordering-distance.jsonl"))
		stamps := []struct{ name, path string }{{"8d83d45", base}, {"educated", stage("D")}}
		for _, step := range stamps {
			r := uncaLoad(t, step.path)
			s := dcHistoricalSpec(t, r, u.study.historical)
			e := thoughtEnv{s: s, z: longZeroMask(t, s, r)}
			at := r.nowLocked().Add(time.Second)
			measurements := odMeasureRead(t, e, r, odStates(77061011, 4))
			uses := NumericalExecution{}
			for _, index := range []int{6, 4} {
				r.numericalRelationLocked(numericalInvocationLandmark, s.Q[index], at, &uses)
			}
			for _, measure := range measurements {
				for goal := 0; goal < 4; goal++ {
					effects := make([]odResult, 0, 4)
					for operation := 0; operation < 4; operation++ {
						effects = append(effects, odWorld(measure, goal, operation))
					}
					s1Check(t, trace.Encode(map[string]any{"checkpoint": step.name, "measured_readers": measure,
						"goal": goal, "effects": effects, "phase3_invocation_bindings": uses.Relationships}))
				}
			}
		}
	})

	t.Run("misbound-outcome", func(t *testing.T) {
		r := uncaLoad(t, stage("D"))
		f := creditSetupFixture(t, r, u, false, time.Time{})
		at := r.nowLocked().Add(time.Second)
		var prior ucChoiceObservation
		for i, row := range development {
			stamp := at.Add(time.Duration(i) * time.Second)
			session := ucChoiceSession{r: r}
			req := creditRequest(r, f, row, stamp, d.Tolerance, true, false, false)
			run, ticket, err := session.execute(req)
			s1Check(t, err)
			if ticket == nil {
				t.Fatal("expected a valid choice ticket", row.ID)
			}
			a := ucChoiceAction{Ticket: *ticket, ID: row.ID + "-control", Device: "reservoir", At: stamp.Add(choiceMeterStep / 2)}
			s1Check(t, session.acknowledge(a))
			if i > 0 {
				if _, err := session.observe(prior); err == nil {
					t.Fatal("accepted a real consequence from another episode")
				}
			}
			prior = ucChoiceObservation{Action: a, SampleID: row.ID + "-meter", At: stamp.Add(choiceMeterStep), NetReturn: creditMeasure(f, row, run, false).Utility}
			_, err = session.observe(prior)
			s1Check(t, err)
		}
		s1Write(t, filepath.Join(u.study.p.out, "donor-control.json"), map[string]int{"valid_accepted": len(development), "wrong_episode_rejected": len(development) - 1})
	})
}

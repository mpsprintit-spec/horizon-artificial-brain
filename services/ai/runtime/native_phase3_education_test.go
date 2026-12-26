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
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

var phase3At = phase2MeterAt.Add(4 * time.Minute)

const (
	phase3Invoke    = "phase3-invocation"
	phase3Next      = "phase3-recipient"
	phase3Lane      = "phase3-lane"
	phase3Selection = "phase3-structural-selection"
)

// Study settings stay in the research adapter. No learner labels or
// simulator outputs enter ExecuteLearnedNumerical.
type phase3Study struct {
	p                          phase2Paths
	d                          phase2Design
	h                          heatDesign
	p2                         phase2SelectionPorts
	base, protocol, historical string
}

func phase3StudyAt(t testing.TB) phase3Study {
	t.Helper()
	p, d := phase2Setup(t)
	x := phase3Study{p: p, d: d, base: phase2Capability(t),
		protocol: os.Getenv("HORIZON_PHASE3_PROTOCOL"), historical: os.Getenv("DC_FIX")}
	if x.protocol == "" || x.historical == "" {
		t.Skip("requires frozen Phase III panel and authenticated historical fixtures")
	}
	phase2Read(t, filepath.Join(p.thermal, "design.json"), &x.h)
	phase2Read(t, os.Getenv("HORIZON_PHASE2_SELECTION_PORTS"), &x.p2)
	return x
}

func phase3FixtureVector(index int) k.NeuralVector {
	v := make([]float64, 128)
	v[96+index] = 1
	return k.NewNeuralVector(v)
}

type phase3Fixture struct {
	Readers   [5][]k.NodeID
	Sensors   [5][]k.NodeID
	StructCue []k.NodeID
}

func phase3SetupFixture(t testing.TB, r *BrainRuntime, s phase3Study, ground bool) phase3Fixture {
	t.Helper()
	var metadata struct{ Numbers [][]k.NodeID }
	phase2Read(t, filepath.Join(s.historical, "metadata.json"), &metadata)
	x := phase3Fixture{
		Readers: [5][]k.NodeID{s.p2.Query[0], s.p2.Query[1],
			r.brain.DirectHandoffQuery(numericalTransitionQuery(phase2CoupledDomain(s.d, false), 0)),
			metadata.Numbers[7], metadata.Numbers[3]},
	}
	landmarks := []int{numericalInvocationLandmark, numericalSuccessorLandmark, numericalSuccessorIndex(2),
		numericalLaneIndex(NumericalLane{3, 0}), numericalLaneIndex(NumericalLane{3, 1}),
		numericalLaneIndex(NumericalLane{0, 0})}
	if ground {
		for _, index := range landmarks {
			_, err := r.GroundVectorAt(numericalRelationLandmark(index), phase3At)
			if err != nil {
				t.Fatal(err)
			}
		}
	}
	for i := 0; i <= len(x.Sensors); i++ {
		code := phase3FixtureVector(i)
		if ground {
			_, err := r.GroundVectorAt(code, phase3At)
			if err != nil {
				t.Fatal(err)
			}
		}
		address := r.brain.GroundedNumericalRelation(code)
		if i == len(x.Sensors) {
			x.StructCue = address
		} else {
			x.Sensors[i] = address
		}
	}
	return x
}

type phase3Demo struct {
	From, To, Context []k.NodeID
	Group             string
	Role              int
}

func phase3Demos(r *BrainRuntime, x phase3Fixture, stop []k.NodeID) []phase3Demo {
	var out []phase3Demo
	add := func(group string, role int, from, to []k.NodeID) {
		a := r.brain.GroundedNumericalRelation(numericalRelationLandmark(role))
		out = append(out, phase3Demo{From: a, Context: numericalPopulationUnion(from), To: to, Group: group, Role: role})
	}
	for i := 0; i < 3; i++ {
		add(phase3Invoke, numericalInvocationLandmark, x.Readers[i], x.Sensors[i])
	}
	add(phase3Next, numericalSuccessorLandmark, x.Readers[0], stop)
	add(phase3Next, numericalSuccessorLandmark, x.Readers[1], stop)
	add(phase3Next, numericalSuccessorIndex(2), numericalPopulationUnion(x.Readers[0], x.Readers[1]), x.Readers[2])
	add(phase3Lane, numericalLaneIndex(NumericalLane{3, 0}), x.Readers[2], x.Readers[0])
	add(phase3Lane, numericalLaneIndex(NumericalLane{3, 1}), x.Readers[2], x.Readers[1])
	add(phase3Next, numericalSuccessorLandmark, x.Readers[2], stop)
	out = append(out, phase3Demo{From: x.StructCue, To: x.Readers[3], Group: phase3Selection, Role: -1})
	add(phase3Invoke, numericalInvocationLandmark, x.Readers[3], x.Sensors[3])
	add(phase3Invoke, numericalInvocationLandmark, x.Readers[4], x.Sensors[4])
	add(phase3Next, numericalSuccessorLandmark, x.Readers[3], x.Readers[4])
	add(phase3Lane, numericalLaneIndex(NumericalLane{0, 0}), x.Readers[4], x.Readers[3])
	add(phase3Next, numericalSuccessorLandmark, x.Readers[4], stop)
	return out
}

func phase3Context(demo phase3Demo) [][]k.NodeID {
	if len(demo.Context) == 0 {
		return nil
	}
	return [][]k.NodeID{demo.Context}
}

func phase3Teach(t *testing.T, r *BrainRuntime, demo phase3Demo, index int, label string, at time.Time) {
	t.Helper()
	id := fmt.Sprintf("phase3-%s-%03d", label, index)
	if label == "exposure" {
		_, _, err := r.Process(Event{ID: id, EpisodeID: id, ResetContext: true, Cycles: 1, Timestamp: at,
			NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{demo.From}, Context: phase3Context(demo)}})
		s1Check(t, err)
		return
	}
	_, err := r.LearnExperience(learning.Experience{NeuralSequence: [][]k.NodeID{demo.From, demo.To}, NeuralContext: phase3Context(demo),
		Weight: .9, Confidence: .95, Reliability: 1, Timestamp: at, ExperienceID: id,
		EpisodeID: id, IndependenceGroup: id, Source: "numeric-instrument-demonstration", CausalGroup: demo.Group}, at)
	s1Check(t, err)
}

func (s phase3Study) historicalCalibration(t *testing.T, r *BrainRuntime) map[string]any {
	t.Helper()
	at := r.nowLocked().Add(time.Second)
	var fluids []phase2FluidRow
	var old, fresh []heatCase
	phase2Read(t, filepath.Join(os.Getenv("HORIZON_PHASE2_FLUID_PROTOCOL"), "fluid-held.json"), &fluids)
	phase2Read(t, filepath.Join(s.p.thermal, "held.json"), &old)
	phase2Read(t, filepath.Join(s.p.protocol, "meter-held.json"), &fresh)
	result := map[string]any{}
	result["thermal"] = phase2HeatPanel(t, s.p, "retention", r, at)
	for steps := 1; steps <= 2; steps++ {
		rows, n := phase2FluidPanel(t, r, s.d, fluids, at, steps)
		s1Write(t, filepath.Join(s.p.out, fmt.Sprintf("retention-fluid-%d.json", steps)), rows)
		result[fmt.Sprintf("fluid-%d", steps)] = n
	}
	oldRows, n := phase2MeterHeat(t, r, s.h, old, false, at)
	freshRows, m := phase2MeterHeat(t, r, s.h, fresh, true, at)
	s1Write(t, filepath.Join(s.p.out, "retention-meter-thermal-old.json"), oldRows)
	s1Write(t, filepath.Join(s.p.out, "retention-meter-thermal-new.json"), freshRows)
	var hydraulic []map[string]any
	good := 0
	for _, row := range fluids {
		a, b := row, row
		a.Meter, b.Meter = s.d.MeterPair[0], s.d.MeterPair[1]
		x, y := phase2FluidProbe(t, r, s.d, a, at, 1), phase2FluidProbe(t, r, s.d, b, at, 1)
		ok := x.Correct && y.Correct && heatMaxDistance(x.Predicted[0], y.Predicted[0]) <= s.d.MeterShift
		if ok {
			good++
		}
		hydraulic = append(hydraulic, map[string]any{"minus": x, "plus": y, "correct": ok})
	}
	s1Write(t, filepath.Join(s.p.out, "retention-meter-fluid.json"), hydraulic)
	result["meter"] = []int{n, m, good}
	return result
}

func TestHorizonPhase3Baseline(t *testing.T) {
	s := phase3StudyAt(t)
	r := l1Load(t, s.base)
	out := s.historicalCalibration(t, r)
	out["revision"] = r.LastSequence()
	if s.d.Tolerance != .025 {
		t.Fatal("initial hydraulic precision gate changed")
	}
	if snap, wal := os.Getenv("PHASE3_FLUID_SNAPSHOT"), os.Getenv("PHASE3_FLUID_WAL"); snap != "" && wal != "" {
		out["proposal_replay"] = phase2Replay(t, s.p.parent, snap, wal)
		events, err := readEventSegment(wal, l1Load(t, s.p.parent).LastSequence()+1)
		s1Check(t, err)
		optional := 0
		for _, e := range events {
			if e.CompositionExposure != nil && e.CompositionExposure.Resolution != nil {
				proposal := e.CompositionExposure.Resolution.Proposal
				if proposal != nil && proposal.Strategy == k.NSparsePrecisionResearchV1 {
					if e.CompositionExposure.Input.RequiredPrecision == nil || *e.CompositionExposure.Input.RequiredPrecision != .025 {
						t.Fatal("optional proposal does not preserve release gate")
					}
					optional++
				}
			}
		}
		if optional == 0 {
			t.Fatal("optional proposal absent from authenticated WAL")
		}
		out["sparse_precision_events"] = optional
	}
	t.Logf("restored cumulative native checkpoint: %v", out)
	s1Write(t, filepath.Join(s.p.out, "baseline.json"), out)
}

func phase3Packet(s phase3Study, x phase3Fixture, r *BrainRuntime, row phase2SelectionRow, at time.Time) NumericalExecutionRequest {
	sense := phase2Sense(row, s.p2)
	req := NumericalExecutionRequest{ObservationID: row.ID, ContextID: "reservoir-observation", Revision: r.LastSequence(),
		ObservedAt: at, At: at, Steps: 3, Seed: &k.ObservationTrace{
			Stimulus: [][]k.NodeID{s.p2.Cue}, Context: [][]k.NodeID{phase2Join(sense[:]...)}}}
	raw := func(index int, input k.CompositionInput, open ...NumericalLane) NumericalSensorFrame {
		return NumericalSensorFrame{Address: x.Sensors[index], SampleID: fmt.Sprintf("%s-sample-%d", row.ID, index),
			ObservationID: req.ObservationID, ContextID: req.ContextID, Revision: req.Revision, Input: input, Open: open}
	}
	temp := NumericalFrame{Values: row.Heat[:], At: at}
	vol := NumericalFrame{Values: row.Fluid[:], At: at}
	empty := NumericalFrame{Values: []float64{0, 0}, At: at}
	meter := []float64{row.Meter}
	req.Frames = []NumericalSensorFrame{
		raw(0, numericalTransitionObservation(s.h.domain(), temp, nil, meter, &s.h.Tolerance)),
		raw(1, numericalTransitionObservation(s.d.fluid(), vol, []float64{row.Stroke, 0, row.Dwell}, meter, &s.d.Tolerance)),
		raw(2, numericalTransitionObservation(phase2CoupledDomain(s.d, false), empty, nil, meter, &s.d.CoupledRead),
			NumericalLane{3, 0}, NumericalLane{3, 1}),
	}
	if row.Group == "order" {
		slices.Reverse(req.Frames)
	}
	return req
}

func phase3CalRow(row phase2CoupledRow) phase2SelectionRow {
	goal := [2]float64{.78, .78}
	if row.Heat[0] >= 0 {
		goal[0] = -.78
	}
	if row.Fluid.Start[0] >= 0 {
		goal[1] = -.78
	}
	return phase2SelectionRow{ID: row.ID, Group: row.Group, Heat: row.Heat, Fluid: row.Fluid.Start,
		Goal: goal, Meter: row.Fluid.Meter, Stroke: row.Fluid.Stroke, Dwell: row.Fluid.Dwell, History: 1}
}

func phase3Conclusion(run NumericalExecution, reader []k.NodeID) *k.CompositionReadout {
	if run.Status != "complete" {
		return nil
	}
	for _, idx := range run.Conclusions {
		if handIDS(run.Invocations[idx].Reader, reader) {
			return run.Invocations[idx].Read
		}
	}
	return nil
}

func TestHorizonPhase3Education(t *testing.T) {
	s := phase3StudyAt(t)
	var development []phase2CoupledRow
	phase2Read(t, filepath.Join(s.p.protocol, "coupled-development.json"), &development)
	arms := []string{"parent", "factual", "exposure", "swapped"}
	models := make(map[string]*BrainRuntime)
	fixtures := make(map[string]phase3Fixture)
	demos := make(map[string][]phase3Demo)
	logs := make(map[string]*EventLog)
	for _, arm := range arms {
		r := l1Load(t, s.base)
		models[arm] = r
		if arm != "parent" {
			wal, err := OpenEventLog(filepath.Join(s.p.out, "education-"+arm+".wal"))
			s1Check(t, err)
			t.Cleanup(func() { s1Check(t, wal.Close()) })
			r.SetEventLog(wal)
			logs[arm] = wal
		}
		x := phase3SetupFixture(t, r, s, arm != "parent")
		fixtures[arm] = x
		demos[arm] = phase3Demos(r, x, s.p2.Stop)
		if arm == "swapped" {
			// Counterfactual education swaps the received roles, not values.
			lesson := demos[arm]
			lesson[6].To, lesson[7].To = lesson[7].To, lesson[6].To
		}
	}
	s1Write(t, filepath.Join(s.p.out, "curriculum.json"), demos["factual"])
	s1Write(t, filepath.Join(s.p.out, "instrument-projections.json"), fixtures["factual"])
	type stage struct {
		Experiences int
		Development map[string]int
		NativeCalls map[string]int
		Statuses    map[string]map[string]int
		Structural  bool
	}
	var stages []stage
	seen, best, bestStage := 0, -1, 0
	selectionCheckpoint := false
	for _, count := range []int{0, 8, 16, 25, 50} {
		at := phase3At.Add(time.Duration(count+1) * time.Second)
		result := stage{count, map[string]int{}, map[string]int{}, map[string]map[string]int{}, false}
		for _, arm := range arms {
			r, x := models[arm], fixtures[arm]
			if arm != "parent" {
				for i := seen; i < count; i++ {
					phase3Teach(t, r, demos[arm][i%len(demos[arm])], i, arm, phase3At.Add(time.Duration(i+1)*time.Second))
				}
			}
			if arm == "parent" {
				x.Sensors = fixtures["factual"].Sensors
			}
			result.Statuses[arm] = map[string]int{}
			var traces []NumericalExecution
			for _, row := range development {
				run, err := r.ExecuteLearnedNumerical(phase3Packet(s, x, r, phase3CalRow(row), at))
				s1Check(t, err)
				result.Statuses[arm][run.Status]++
				if run.NumericalReads >= 2 {
					result.NativeCalls[arm]++
				}
				if got := phase3Conclusion(run, x.Readers[2]); got != nil && phase2ScalarCorrect(*got, phase2Calorimeter(row).Reported, s.d.CoupledScore) {
					result.Development[arm]++
				}
				if len(traces) < 3 {
					traces = append(traces, run)
				}
			}
			s1Write(t, filepath.Join(s.p.out, fmt.Sprintf("dev-%02d-%s.json", count, arm)), traces)
		}
		r := models["factual"]
		x := fixtures["factual"]
		// A detached copy keeps the structural CognitiveProcess development
		// observation out of the learned checkpoint and its receipt.
		r.SetEventLog(nil)
		checkpoint := filepath.Join(s.p.out, fmt.Sprintf("factual-%03d.json", count))
		heatCheckpoint(t, r, checkpoint, at)
		r.SetEventLog(logs["factual"])
		if !selectionCheckpoint && result.NativeCalls["factual"] == len(development) {
			selectionCheckpoint = true
			s1Write(t, filepath.Join(s.p.out, "first-execution.json"), map[string]any{"stage": count, "checkpoint": filepath.Base(checkpoint)})
		}
		if count >= 15 && result.Development["factual"] >= 22 {
			copy := l1Load(t, checkpoint)
			run, err := copy.ExecuteLearnedNumerical(phase3StructuralPacket(x, copy, handFrame{.31, .42, .15, .8},
				"structural-development", at))
			s1Check(t, err)
			read := phase3Conclusion(run, x.Readers[4])
			result.Structural = read != nil && run.ConsumedFacts == 1
			s1Write(t, filepath.Join(s.p.out, fmt.Sprintf("structural-dev-%02d.json", count)), run)
		}
		t.Logf("experiences=%d numeric dispatch=%v composition=%v fact status=%v structural=%v",
			count, result.NativeCalls, result.Development, result.Statuses["factual"], result.Structural)
		stages = append(stages, result)
		seen = count
		if result.Development["factual"] > best {
			best, bestStage = result.Development["factual"], count
		}
		if best >= 22 && result.Structural {
			bestStage = count
			break
		}
	}
	for _, arm := range []string{"swapped", "exposure"} {
		r := models[arm]
		r.SetEventLog(nil)
		heatCheckpoint(t, r, filepath.Join(s.p.out, arm+".json"), phase3At.Add(time.Duration(seen+1)*time.Second))
	}
	cp := filepath.Join(s.p.out, fmt.Sprintf("factual-%03d.json", bestStage))
	replay := phase2Replay(t, s.base, cp, filepath.Join(s.p.out, "education-factual.wal"))
	s1Write(t, filepath.Join(s.p.out, "education-summary.json"), map[string]any{
		"selected": bestStage, "executed": seen, "checkpoint": filepath.Base(cp), "stages": stages, "replay": replay,
		"learned_relations":  "L1 observations in native LearnExperience WAL",
		"provided_structure": "grounded instrument addresses and open V6 lanes"})
}

func phase3StructuralPacket(x phase3Fixture, r *BrainRuntime, v handFrame, id string, at time.Time) NumericalExecutionRequest {
	tol := .09
	f := func(i int, value float64, open ...NumericalLane) NumericalSensorFrame {
		return NumericalSensorFrame{Address: x.Sensors[i], SampleID: fmt.Sprintf("%s/%d", id, i), ObservationID: id,
			ContextID: "calibration-instrument", Revision: r.LastSequence(), Open: open, Input: k.CompositionInput{
				Scene: numericalScene(at), RequiredPrecision: &tol, Sequence: [][]float64{{value, 0, 0, 0, 0, 0, 1}}}}
	}
	return NumericalExecutionRequest{ObservationID: id, ContextID: "calibration-instrument", Revision: r.LastSequence(),
		ObservedAt: at, At: at, Seed: &k.ObservationTrace{Stimulus: [][]k.NodeID{x.StructCue}}, Selection: NumericalSingleCycle, Steps: 1,
		Frames: []NumericalSensorFrame{f(3, v[0]), f(4, 0, NumericalLane{0, 0})}}
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

var phase2EducationAt = heatEvaluationAt.Add(5 * time.Minute)
var phase2EvaluationAt = phase2EducationAt.Add(2 * time.Minute)

type phase2Design struct {
	Stages               []int      `json:"stages"`
	FluidDomain          uint16     `json:"fluid_domain"`
	CoupledDomain        uint16     `json:"coupled_domain"`
	StepMS               int        `json:"step_ms"`
	Tolerance            float64    `json:"tolerance"`
	RolloutRead          float64    `json:"rollout_read"`
	RolloutScore         float64    `json:"rollout_score"`
	MeterShift           float64    `json:"meter_shift"`
	RelevantShift        float64    `json:"relevant_shift"`
	MeterPair            [2]float64 `json:"meter_pair"`
	MinDevelopment       float64    `json:"minimum_development"`
	MinHeld              float64    `json:"minimum_held"`
	MinGain              float64    `json:"minimum_gain"`
	MinDrop              float64    `json:"minimum_drop"`
	MinSelection         float64    `json:"minimum_selection"`
	MinComposition       float64    `json:"minimum_composition"`
	MinMeter             float64    `json:"minimum_meter"`
	CoupledRead          float64    `json:"coupled_read"`
	MeterLessonPrecision float64    `json:"meter_lesson_precision"`
	CoupledScore         float64    `json:"coupled_score"`
}

func (d phase2Design) fluid() NumericalDomain {
	return NumericalDomain{ID: d.FluidDomain, StateDimensions: 2, ActionDimensions: 3, ContextDimensions: 1,
		StepNS: int64(time.Duration(d.StepMS) * time.Millisecond)}
}

type phase2Paths struct {
	protocol, thermal, parent, ports, out string
}

func phase2Read(t testing.TB, path string, dst any) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err == nil {
		err = json.Unmarshal(data, dst)
	}
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
}

func phase2Setup(t testing.TB) (phase2Paths, phase2Design) {
	t.Helper()
	p := phase2Paths{os.Getenv("HORIZON_PHASE2_PROTOCOL"), os.Getenv("HORIZON_PHASE2_THERMAL"),
		os.Getenv("HORIZON_PHASE2_PARENT"), os.Getenv("P2_PORTS"), os.Getenv("HORIZON_PHASE2_OUT")}
	if p.protocol == "" || p.parent == "" || p.out == "" || p.thermal == "" || p.ports == "" {
		t.Skip("requires isolated Phase II paths")
	}
	if err := os.MkdirAll(p.out, 0700); err != nil {
		t.Fatal(err)
	}
	var d phase2Design
	phase2Read(t, filepath.Join(p.protocol, "design.json"), &d)
	return p, d
}

func phase2HeatPanel(t *testing.T, p phase2Paths, name string, r *BrainRuntime, at time.Time) [2]int {
	t.Helper()
	var d heatDesign
	var held []heatCase
	s1Read(t, filepath.Join(p.thermal, "design.json"), &d)
	s1Read(t, filepath.Join(p.thermal, "held.json"), &held)
	var counts [2]int
	for step := 1; step <= 2; step++ {
		rows, count := heatPanel(t, r, d, held, at, step)
		counts[step-1] = count
		s1Write(t, filepath.Join(p.out, fmt.Sprintf("%s-thermal-%d.json", name, step)), rows)
	}
	return counts
}

func TestHorizonPhase2Baseline(t *testing.T) {
	p, _ := phase2Setup(t)
	r := l1Load(t, p.parent)
	exact := u2Snapshot(t, r)
	counts := phase2HeatPanel(t, p, "baseline", r, phase2EvaluationAt)
	if exact != u2Snapshot(t, r) || counts != [2]int{64, 64} {
		t.Fatalf("restored thermal baseline: %v, expected 64/64 both and detached read", counts)
	}
	var d heatDesign
	var held []heatCase
	s1Read(t, filepath.Join(p.thermal, "design.json"), &d)
	s1Read(t, filepath.Join(p.thermal, "held.json"), &held)
	at := phase2EvaluationAt
	single := heatCognitivePort(t, r, d, held, at)
	s1Write(t, filepath.Join(p.out, "baseline-thermal-cognitive.json"), single)
	correct := 0
	for _, row := range single {
		if row.Correct {
			correct++
		}
	}
	if correct != 64 {
		t.Fatalf("restored one-cycle thermal port: %d/64", correct)
	}
	t.Logf("SHA-verified restored Brain: thermal steps %v; one cycle %d/64", counts, correct)
}

type phase2FluidRow struct {
	ID     string     `json:"id"`
	Group  string     `json:"group"`
	Start  [2]float64 `json:"start"`
	Stroke float64    `json:"stroke"`
	Dwell  float64    `json:"dwell"`
	Meter  float64    `json:"meter"`
	Role   string     `json:"role,omitempty"`
}

func (row phase2FluidRow) action() []float64 {
	return []float64{row.Stroke, 0, row.Dwell}
}

// Virtual hydraulic plant. Only simulator and evaluator call this function.
func phase2FluidActual(x [2]float64, stroke, dwell float64) [2]float64 {
	transfer := .18*x[0] - .12*x[1] + .22*stroke
	boundary := 2*(.10+.08*dwell) - .20
	return [2]float64{x[0] - transfer, x[1] + transfer + boundary}
}

func phase2FluidData(d phase2Design, rows []phase2FluidRow) ([]NumericalTransition, []bool) {
	data := make([]NumericalTransition, len(rows))
	fit := make([]bool, len(rows))
	for i, row := range rows {
		at := phase2EducationAt.Add(time.Duration(i) * 100 * time.Millisecond)
		next := phase2FluidActual(row.Start, row.Stroke, row.Dwell)
		data[i] = NumericalTransition{EpisodeID: row.ID,
			Before: NumericalFrame{Values: row.Start[:], At: at},
			After:  NumericalFrame{Values: next[:], At: at.Add(time.Duration(d.fluid().StepNS))},
			Action: row.action(), Context: []float64{row.Meter}}
		fit[i] = row.Role == "fit"
	}
	return data, fit
}

func phase2Proposal() *k.NMetricProposalConfig {
	return &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: k.NMetricCurriculumResearchV1, PreserveShared: true}
}

func phase2TrainNative(t testing.TB, r *BrainRuntime, batch NumericalTransitionLesson, at time.Time) CompositionLearningReceipt {
	t.Helper()
	exp, err := CompileNumericalTransitionTarget(batch, at)
	if err != nil {
		t.Fatal(err)
	}
	exp.Resolution.Proposal = phase2Proposal()
	switch os.Getenv("HORIZON_PHASE2_REFIT") {
	case "full-refit":
		exp.Resolution.Proposal.Strategy = "full-refit"
	case "sparse-precision":
		exp.Resolution.Proposal.Strategy = k.NSparsePrecisionResearchV1
	}
	seq, receipt, err := r.LearnCompositionWithDiagnosis(exp, at)
	if err != nil || receipt == nil || seq != r.LastSequence() {
		t.Fatalf("no native lesson receipt at revision %d: %v", seq, err)
	}
	return *receipt
}

func phase2FluidLesson(t testing.TB, r *BrainRuntime, d phase2Design, data []NumericalTransition, fit []bool, swap bool, at time.Time, j int) CompositionLearningReceipt {
	t.Helper()
	batch := NumericalTransitionLesson{
		ID: fmt.Sprintf("hydraulic-%03d", len(data)), Domain: d.fluid(), Output: j, RequiredPrecision: &d.Tolerance,
	}
	for i, row := range data {
		if fit[i] {
			batch.Fit = append(batch.Fit, row)
		} else {
			batch.Check = append(batch.Check, row)
		}
	}
	if swap {
		for _, group := range [][]NumericalTransition{batch.Fit, batch.Check} {
			results := make([][]float64, len(group))
			for i := range group {
				results[i] = group[i].After.Values
			}
			offset := (len(group) + 1) / 2
			for i := range group {
				group[i].After.Values = results[(i+offset)%len(group)]
			}
		}
	}
	return phase2TrainNative(t, r, batch, at)
}

func phase2FluidExpose(t *testing.T, r *BrainRuntime, d phase2Design, rows []NumericalTransition) {
	t.Helper()
	for _, row := range rows {
		for i, frame := range []NumericalFrame{row.Before, row.After} {
			in := numericalTransitionInput(d.fluid(), 0, frame, row.Action, row.Context, &d.Tolerance)
			_, err := r.ObserveCompositionInput(CompositionPerception{ID: fmt.Sprintf("hydraulic/%s/%d", row.EpisodeID, i),
				Source: "virtual-hydraulic-instrument", Input: in}, frame.At)
			s1Check(t, err)
		}
	}
}

func phase2FluidRequest(d phase2Design, row phase2FluidRow, at time.Time, step int) NumericalImaginationRequest {
	read := d.Tolerance
	if step > 1 {
		read = d.RolloutRead
	}
	actions := make([][]float64, step)
	for j := range actions {
		actions[j] = row.action()
	}
	return NumericalImaginationRequest{Domain: d.fluid(), Start: NumericalFrame{Values: row.Start[:], At: at},
		Actions: actions, Context: []float64{row.Meter}, Tolerances: []float64{read, read}}
}

type phase2FluidResult struct {
	Observation phase2FluidRow
	Actual      [][2]float64
	Predicted   [][2]float64
	Absolute    [][2]float64
	MassDrift   []float64
	DirectionOK bool
	Correct     bool
	Native      NumericalTrajectory
	Gate        []k.CompositionReadout `json:",omitempty"`
}

func phase2FluidProbe(t *testing.T, r *BrainRuntime, d phase2Design, row phase2FluidRow, at time.Time, step int) phase2FluidResult {
	t.Helper()
	req := phase2FluidRequest(d, row, at, step)
	before := r.LastSequence()
	trajectory, err := r.ImagineNumericalTrajectory(req)
	s1Check(t, err)
	if trajectory.Sequence != before || r.LastSequence() != before || !trajectory.Hypothetical {
		t.Fatal("detached evaluation altered runtime or lost provenance")
	}
	out := phase2FluidResult{Observation: row, Native: trajectory,
		Correct: trajectory.StopReason == "complete" && len(trajectory.Steps) == step}
	x := row.Start
	limit := d.Tolerance
	if step > 1 {
		limit = d.RolloutScore
	}
	for i := 0; i < step; i++ {
		x = phase2FluidActual(x, row.Stroke, row.Dwell)
		if math.Abs(x[0]) >= 1 || math.Abs(x[1]) >= 1 {
			t.Fatal("virtual fluid case exceeded the encoded state domain", row.ID)
		}
		out.Actual = append(out.Actual, x)
		if i >= len(trajectory.Steps) {
			continue
		}
		s := trajectory.Steps[i]
		y := [2]float64(s.State.Values)
		delta := heatDistance(x, y)
		out.Predicted = append(out.Predicted, y)
		out.Absolute = append(out.Absolute, delta)
		out.MassDrift = append(out.MassDrift, y[0]+y[1]-x[0]-x[1])
		out.Correct = out.Correct && s.State.Hypothetical && max(delta[0], delta[1]) <= limit
	}
	if len(out.Predicted) != 0 {
		out.DirectionOK = (row.Start[0]-out.Predicted[0][0])*(row.Start[0]-out.Actual[0][0]) > 0
	}
	if len(out.Predicted) == 0 {
		// Diagnostic only. A refused step is still a miss even when its raw
		// readouts, observed through the fixed ports, contain a useful value.
		for j := range req.Tolerances {
			in := numericalTransitionInput(req.Domain, j, req.Start, req.Actions[0], req.Context, &req.Tolerances[j])
			read, err := r.ReadComposition(in, at)
			s1Check(t, err)
			out.Gate = append(out.Gate, read)
		}
	}
	return out
}

func phase2FluidPanel(t *testing.T, r *BrainRuntime, d phase2Design, rows []phase2FluidRow, at time.Time, step int) ([]phase2FluidResult, int) {
	t.Helper()
	results := make([]phase2FluidResult, 0, len(rows))
	n := 0
	for _, row := range rows {
		result := phase2FluidProbe(t, r, d, row, at, step)
		if result.Correct {
			n++
		}
		results = append(results, result)
	}
	return results, n
}

func phase2Stages(p phase2Paths, arm string, stage int) string {
	return filepath.Join(p.out, fmt.Sprintf("fluid-%s-%03d.json", arm, stage))
}

type phase2Education struct {
	Selected, Executed int
	Stages             []heatStage
}

func TestHorizonPhase2FluidEducation(t *testing.T) {
	p, d := phase2Setup(t)
	var training, development []phase2FluidRow
	s1Read(t, filepath.Join(p.protocol, "fluid-training.json"), &training)
	s1Read(t, filepath.Join(p.protocol, "fluid-development.json"), &development)
	data, fit := phase2FluidData(d, training)
	s1Write(t, filepath.Join(p.out, "fluid-measurements.json"), data)

	arms := []string{"parent", "exposure", "factual", "swapped"}
	models := map[string]*BrainRuntime{}
	logs := map[string]*EventLog{}
	for _, arm := range arms {
		models[arm] = l1Load(t, p.parent)
		if arm == "parent" {
			continue
		}
		if u2Snapshot(t, models["parent"]) != u2Snapshot(t, models[arm]) {
			t.Fatal("different starting checkpoint", arm)
		}
		path := filepath.Join(p.out, "fluid-"+arm+".wal")
		if _, err := os.Stat(path); !os.IsNotExist(err) {
			t.Fatal("use a fresh output directory", path)
		}
		log, err := OpenEventLog(path)
		s1Check(t, err)
		t.Cleanup(func() { s1Check(t, log.Close()) })
		logs[arm] = log
		models[arm].SetEventLog(log)
	}

	var result phase2Education
	best, inactive := -1, 0
	committed := [2]bool{}
	for _, count := range d.Stages {
		at := phase2EducationAt
		stage := heatStage{Experiences: count, Development: map[string]int{}, Learning: map[string][]CompositionLearningReceipt{}}
		changed := false
		if count > 0 {
			at = data[count-1].After.At
			for _, arm := range arms[1:] {
				phase2FluidExpose(t, models[arm], d, data[result.Executed:count])
				if arm == "exposure" {
					continue
				}
				for j := 0; j < 2; j++ {
					receipt := phase2FluidLesson(t, models[arm], d, data[:count], fit[:count], arm == "swapped", at, j)
					stage.Learning[arm] = append(stage.Learning[arm], receipt)
					if arm == "factual" && receipt.Diagnosis.Committed {
						changed, committed[j] = true, true
					}
				}
			}
		}
		for _, arm := range arms {
			rows, correct := phase2FluidPanel(t, models[arm], d, development, phase2EvaluationAt, 1)
			stage.Development[arm] = correct
			s1Write(t, filepath.Join(p.out, fmt.Sprintf("fluid-dev-%03d-%s.json", count, arm)), rows)
		}
		// Save every executed education stage so an improving estimate before
		// the release gate is independently recoverable.
		for _, arm := range arms[1:] {
			models[arm].SetEventLog(nil)
			heatCheckpoint(t, models[arm], phase2Stages(p, arm, count), at)
			models[arm].SetEventLog(logs[arm])
		}
		score := stage.Development["factual"]
		if count > 0 && !changed && score <= result.Stages[len(result.Stages)-1].Development["factual"] && committed[0] && committed[1] {
			inactive++
		} else {
			inactive = 0
		}
		if score > best {
			best, result.Selected = score, count
		}
		result.Stages = append(result.Stages, stage)
		result.Executed = count
		t.Logf("experiences=%d development=%v commit=%v", count, stage.Development, changed)
		if float64(score)/float64(len(development)) >= d.MinDevelopment || inactive >= 2 {
			break
		}
	}
	s1Write(t, filepath.Join(p.out, "fluid-education.json"), result)
}

func phase2Ablate(t *testing.T, r *BrainRuntime, queries ...[]float64) int {
	t.Helper()
	n := 0
	for _, query := range queries {
		ids := r.brain.DirectHandoffQuery(query)
		if len(ids) == 0 {
			continue
		}
		for _, target := range ids {
			for _, f := range r.brain.BrainState.NResolution.Features {
				src := r.brain.Registry.GetByID(f.Node)
				for _, inhibitory := range []bool{true, false} {
					if syn := src.FindDynamicSynapse(target, inhibitory); syn != nil && syn.Dynamic.Weight != 0 {
						syn.Dynamic.Weight, syn.Weight = 0, 0
						n++
					}
				}
			}
		}
	}
	return n
}

func phase2Selected(t *testing.T, p phase2Paths) string {
	t.Helper()
	var education phase2Education
	s1Read(t, filepath.Join(p.out, "fluid-education.json"), &education)
	return phase2Stages(p, "factual", education.Selected)
}

func phase2PortCycles(t *testing.T, r *BrainRuntime, d phase2Design, held []phase2FluidRow) []heatPortResult {
	t.Helper()
	var results []heatPortResult
	for i, row := range held {
		at := phase2EvaluationAt.Add(time.Duration(i) * 100 * time.Millisecond)
		req := phase2FluidRequest(d, row, at, 1)
		in := numericalTransitionInput(req.Domain, 0, req.Start, req.Actions[0], req.Context, &req.Tolerances[0])
		seq, err := r.ObserveCompositionInput(CompositionPerception{ID: "hydraulic-cycle/" + row.ID, Source: "virtual-instrument", Input: in}, at)
		s1Check(t, err)
		out, err := r.CognitiveProcess(Event{ID: "hydraulic-pulse/" + row.ID, Timestamp: at, Cycles: 1})
		s1Check(t, err)
		want := phase2FluidActual(row.Start, row.Stroke, row.Dwell)[0]
		got := out.Composition
		results = append(results, heatPortResult{row.ID, seq, out.Sequence - seq, out.PredictionAssessment, got, want,
			got != nil && got.Accepted && got.NResolution != nil && math.Abs(got.NResolution.Value-want) <= d.Tolerance})
	}
	return results
}

func phase2Advance(t *testing.T, r *BrainRuntime, ports, observation string, at time.Time) {
	t.Helper()
	var p cwPort
	s1Read(t, ports, &p)
	_, _, err := r.Process(Event{ID: observation, Timestamp: at, EpisodeID: "disjoint-observation", Cycles: 1, ResetContext: true,
		NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{p.Local[7]}}})
	s1Check(t, err)
}

func TestHorizonPhase2FluidHeld(t *testing.T) {
	p, d := phase2Setup(t)
	var education phase2Education
	var held []phase2FluidRow
	s1Read(t, filepath.Join(p.out, "fluid-education.json"), &education)
	s1Read(t, filepath.Join(p.protocol, "fluid-held.json"), &held)
	results := map[string]int{}
	cuts := map[string]int{}
	groupCounts := map[string]int{}
	var factual []phase2FluidResult
	for _, arm := range []string{"parent", "exposure", "factual", "swapped", "ablated", "ablated-left", "ablated-right"} {
		path := phase2Stages(p, arm, education.Selected)
		if arm == "parent" {
			path = p.parent
		}
		if arm == "ablated" || arm == "ablated-left" || arm == "ablated-right" {
			path = phase2Selected(t, p)
		}
		r := l1Load(t, path)
		if arm == "ablated" || arm == "ablated-left" {
			cuts[arm] += phase2Ablate(t, r, numericalTransitionQuery(d.fluid(), 0))
		}
		if arm == "ablated" || arm == "ablated-right" {
			cuts[arm] += phase2Ablate(t, r, numericalTransitionQuery(d.fluid(), 1))
		}
		rows, correct := phase2FluidPanel(t, r, d, held, phase2EvaluationAt, 1)
		results[arm] = correct
		s1Write(t, filepath.Join(p.out, "fluid-held-"+arm+".json"), rows)
		if arm == "factual" {
			factual = rows
			for _, answer := range rows {
				if answer.Correct {
					groupCounts[answer.Observation.Group]++
				}
			}
		}
	}
	r := l1Load(t, phase2Selected(t, p))
	thermal := phase2HeatPanel(t, p, "after-fluid", r, phase2EvaluationAt)
	roll, steps := phase2FluidPanel(t, r, d, held, phase2EvaluationAt, 2)
	s1Write(t, filepath.Join(p.out, "fluid-rollout-2.json"), roll)
	direction, persistence := 0, 0
	for _, observed := range factual {
		if observed.DirectionOK {
			direction++
		}
		if heatMaxDistance(observed.Observation.Start, observed.Actual[0]) <= d.Tolerance {
			persistence++
		}
	}
	cycles := phase2PortCycles(t, l1Load(t, phase2Selected(t, p)), d, held)
	s1Write(t, filepath.Join(p.out, "fluid-cognitive-port.json"), cycles)
	cycleCorrect := 0
	for _, answer := range cycles {
		if answer.Revisions != 1 {
			t.Fatal("test did not execute exactly one cognitive revision")
		}
		if answer.Correct {
			cycleCorrect++
		}
	}
	delay := phase2EvaluationAt.Add(24 * time.Hour)
	phase2Advance(t, r, p.ports, "hydraulic-retention-delay", delay)
	heatCheckpoint(t, r, filepath.Join(p.out, "fluid-delayed.json"), delay)
	r = l1Load(t, filepath.Join(p.out, "fluid-delayed.json"))
	delayedThermal := phase2HeatPanel(t, p, "after-fluid-delayed", r, delay.Add(time.Second))
	delayedRows, delayedFluid := phase2FluidPanel(t, r, d, held, delay.Add(time.Second), 1)
	s1Write(t, filepath.Join(p.out, "fluid-held-delayed.json"), delayedRows)
	gate := float64(results["factual"])/float64(len(held)) >= d.MinHeld &&
		float64(results["factual"]-max(results["parent"], results["exposure"]))/float64(len(held)) >= d.MinGain &&
		float64(results["factual"]-results["ablated"])/float64(len(held)) >= d.MinDrop &&
		thermal == [2]int{64, 64} && float64(education.Stages[len(education.Stages)-1].Development["factual"])/24 >= d.MinDevelopment
	s1Write(t, filepath.Join(p.out, "fluid-summary.json"), map[string]any{
		"counts": results, "group_counts": groupCounts, "denominator": len(held), "cut_weights": cuts, "target_A": gate,
		"thermal": thermal, "delayed_thermal": delayedThermal, "delayed_fluid": delayedFluid, "two_steps": steps,
		"one_cycle_port": cycleCorrect, "correct_flow_direction": direction, "persistence": persistence,
	})
	t.Logf("A=%v: held=%v by group=%v; thermal %v delayed %v; fluid two steps=%d, cognitive port=%d",
		gate, results, groupCounts, thermal, delayedThermal, steps, cycleCorrect)
}

func phase2Replay(t *testing.T, base, snapshot, wal string) map[string]any {
	t.Helper()
	incumbent := l1Load(t, snapshot)
	fromLog := l1Load(t, base)
	first := fromLog.LastSequence() + 1
	events, err := readEventSegment(wal, first)
	s1Check(t, err)
	events = slices.DeleteFunc(events, func(e LoggedEvent) bool { return e.Sequence > incumbent.LastSequence() })
	s1Check(t, replayEventLogFromSequence(fromLog, events, first))
	before, err := incumbent.CompositionStatus()
	s1Check(t, err)
	after, err := fromLog.CompositionStatus()
	s1Check(t, err)
	if u2Snapshot(t, incumbent) != u2Snapshot(t, fromLog) || k.NativeDigest(before) != k.NativeDigest(after) ||
		k.NativeDigest(incumbent.processedEvents) != k.NativeDigest(fromLog.processedEvents) {
		t.Fatal("native WAL recovery differs", snapshot)
	}
	return map[string]any{"events": len(events), "sequence": fromLog.LastSequence(), "state_sha256": u2Snapshot(t, fromLog)}
}

func TestHorizonPhase2FluidRecovery(t *testing.T) {
	p, _ := phase2Setup(t)
	var education phase2Education
	s1Read(t, filepath.Join(p.out, "fluid-education.json"), &education)
	results := map[string]any{}
	for _, arm := range []string{"factual", "exposure", "swapped"} {
		results[arm] = phase2Replay(t, p.parent, phase2Stages(p, arm, education.Selected), filepath.Join(p.out, "fluid-"+arm+".wal"))
	}
	s1Write(t, filepath.Join(p.out, "fluid-recovery.json"), results)
}

func BenchmarkHorizonPhase2Fluid(b *testing.B) {
	p, d := phase2Setup(b)
	r := NewBrainRuntime(k.NewBrain())
	if err := r.RestoreCheckpoint(p.parent); err != nil {
		b.Fatal(err)
	}
	var dev []phase2FluidRow
	phase2Read(b, filepath.Join(p.protocol, "fluid-development.json"), &dev)
	for _, steps := range []int{1, 2} {
		b.Run(fmt.Sprintf("steps-%d", steps), func(b *testing.B) {
			req := phase2FluidRequest(d, dev[0], phase2EvaluationAt, steps)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				if _, err := r.ImagineNumericalTrajectory(req); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

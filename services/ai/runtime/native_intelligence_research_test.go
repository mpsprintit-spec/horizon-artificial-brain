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

type heatDesign struct {
	DomainID             uint16     `json:"domain_id"`
	StepMS               int        `json:"step_ms"`
	Stages               []int      `json:"stages"`
	Tolerance            float64    `json:"tolerance"`
	RolloutReadTolerance float64    `json:"rollout_read_tolerance"`
	RolloutTolerance     float64    `json:"rollout_score_tolerance"`
	NuisanceTolerance    float64    `json:"nuisance_tolerance"`
	CrossTolerance       float64    `json:"cross_difference_tolerance"`
	MinDevelopment       float64    `json:"minimum_development"`
	MinHeld              float64    `json:"minimum_held"`
	MinGain              float64    `json:"minimum_gain"`
	MinAblatedDrop       float64    `json:"minimum_ablated_drop"`
	MeterChallenge       [2]float64 `json:"meter_challenge"`
}

func (d heatDesign) domain() NumericalDomain {
	return NumericalDomain{ID: d.DomainID, StateDimensions: 2, ContextDimensions: 1, StepNS: int64(time.Duration(d.StepMS) * time.Millisecond)}
}

type heatCase struct {
	ID    string     `json:"id"`
	Start [2]float64 `json:"start"`
	Meter float64    `json:"meter"`
	Role  string     `json:"role,omitempty"`
}

var heatEducationAt = s1Base.Add(2 * time.Minute)
var heatEvaluationAt = heatEducationAt.Add(time.Minute)

func heatActual(x [2]float64) [2]float64 {
	d := x[0] - x[1]
	j := .24*d + .12*d*d
	return [2]float64{x[0] - j, x[1] + j}
}

func heatMeasurement(d heatDesign, row heatCase, index int) NumericalTransition {
	at := heatEducationAt.Add(time.Duration(index) * 100 * time.Millisecond)
	actual := heatActual(row.Start)
	return NumericalTransition{
		EpisodeID: row.ID,
		Before:    NumericalFrame{Values: row.Start[:], At: at},
		After:     NumericalFrame{Values: actual[:], At: at.Add(time.Duration(d.domain().StepNS))},
		Context:   []float64{row.Meter},
	}
}

func heatRequest(d heatDesign, row heatCase, at time.Time, steps int) NumericalImaginationRequest {
	precision := d.Tolerance
	if steps > 1 {
		precision = d.RolloutReadTolerance
	}
	return NumericalImaginationRequest{
		Domain: d.domain(), Start: NumericalFrame{Values: row.Start[:], At: at},
		Context: []float64{row.Meter}, Actions: make([][]float64, steps),
		Tolerances: []float64{precision, precision},
	}
}

type heatAnswer struct {
	ID            string              `json:"id"`
	Observation   heatCase            `json:"observation"`
	Actual        [][2]float64        `json:"actual"`
	Predicted     [][2]float64        `json:"predicted"`
	AbsoluteError [][2]float64        `json:"absolute_error"`
	Drift         []float64           `json:"total_drift"`
	Correct       bool                `json:"correct"`
	Native        NumericalTrajectory `json:"native"`
}

func heatProbe(t *testing.T, r *BrainRuntime, d heatDesign, row heatCase, at time.Time, steps int) heatAnswer {
	t.Helper()
	// Only physical sensor values and the same device contract cross the API.
	seq := r.LastSequence()
	trajectory, err := r.ImagineNumericalTrajectory(heatRequest(d, row, at, steps))
	s1Check(t, err)
	if r.LastSequence() != seq || trajectory.Sequence != seq || !trajectory.Hypothetical {
		t.Fatal("detached native prediction mutated sequence or lost its provenance")
	}
	answer := heatAnswer{ID: row.ID, Observation: row, Native: trajectory, Correct: trajectory.StopReason == "complete" && len(trajectory.Steps) == steps}
	actual := row.Start
	threshold := d.Tolerance
	if steps > 1 {
		threshold = d.RolloutTolerance
	}
	for i := 0; i < steps; i++ {
		actual = heatActual(actual)
		answer.Actual = append(answer.Actual, actual)
		if i >= len(trajectory.Steps) {
			continue
		}
		step := trajectory.Steps[i]
		if !step.State.Hypothetical || len(step.State.Values) != 2 || len(step.Readouts) != 2 {
			t.Fatal("incomplete native state or readout")
		}
		predicted := [2]float64(step.State.Values)
		delta := heatDistance(predicted, actual)
		answer.Predicted = append(answer.Predicted, predicted)
		answer.AbsoluteError = append(answer.AbsoluteError, delta)
		answer.Drift = append(answer.Drift, predicted[0]+predicted[1]-row.Start[0]-row.Start[1])
		answer.Correct = answer.Correct && step.Readouts[0].Accepted && step.Readouts[1].Accepted &&
			math.Max(delta[0], delta[1]) <= threshold
	}
	return answer
}

func heatDistance(a, b [2]float64) [2]float64 {
	return [2]float64{math.Abs(a[0] - b[0]), math.Abs(a[1] - b[1])}
}

func heatMaxDistance(a, b [2]float64) float64 {
	d := heatDistance(a, b)
	return math.Max(d[0], d[1])
}

func heatPanel(t *testing.T, r *BrainRuntime, d heatDesign, cases []heatCase, at time.Time, steps int) ([]heatAnswer, int) {
	t.Helper()
	answers := make([]heatAnswer, 0, len(cases))
	correct := 0
	for _, row := range cases {
		answer := heatProbe(t, r, d, row, at, steps)
		if answer.Correct {
			correct++
		}
		answers = append(answers, answer)
	}
	return answers, correct
}

type heatStage struct {
	Experiences int
	Development map[string]int
	Learning    map[string][]CompositionLearningReceipt
}

func heatLesson(t *testing.T, r *BrainRuntime, d heatDesign, data []NumericalTransition, fit []bool, swapped bool, at time.Time, output int) CompositionLearningReceipt {
	t.Helper()
	lesson := NumericalTransitionLesson{ID: fmt.Sprintf("reservoirs-%03d", len(data)), Domain: d.domain(), Output: output, RequiredPrecision: &d.Tolerance}
	for i, row := range data {
		if fit[i] {
			lesson.Fit = append(lesson.Fit, row)
		} else {
			lesson.Check = append(lesson.Check, row)
		}
	}
	if swapped {
		for _, rows := range [][]NumericalTransition{lesson.Fit, lesson.Check} {
			initial := rows[0].After.Values
			for i := 0; i < len(rows)-1; i++ {
				rows[i].After.Values = rows[i+1].After.Values
			}
			rows[len(rows)-1].After.Values = initial
		}
	}
	exp, err := CompileNumericalTransitionTarget(lesson, at)
	s1Check(t, err)
	exp.Resolution.Proposal = &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: k.NMetricCurriculumResearchV1, PreserveShared: true}
	seq, receipt, err := r.LearnCompositionWithDiagnosis(exp, at)
	s1Check(t, err)
	if receipt == nil || seq != r.LastSequence() {
		t.Fatal("missing native learning diagnosis")
	}
	return *receipt
}

func heatExpose(t *testing.T, r *BrainRuntime, d heatDesign, data []NumericalTransition) {
	t.Helper()
	for _, row := range data {
		for i, frame := range []NumericalFrame{row.Before, row.After} {
			in := numericalTransitionInput(d.domain(), 0, frame, nil, row.Context, &d.Tolerance)
			_, err := r.ObserveCompositionInput(CompositionPerception{
				ID: fmt.Sprintf("reservoirs-measurement/%s/%d", row.EpisodeID, i), Source: "reservoirs-thermal-meter", Input: in,
			}, frame.At)
			s1Check(t, err)
		}
	}
}

func heatPaths(t testing.TB) (string, string, string) {
	t.Helper()
	proto, source, out := os.Getenv("HORIZON_HEAT_PROTOCOL"), os.Getenv("HORIZON_HEAT_PARENT"), os.Getenv("HORIZON_HEAT_OUT")
	if proto == "" || source == "" || out == "" {
		t.Skip("explicit isolated protocol, parent and output required")
	}
	return proto, source, out
}

func heatCheckpoint(t *testing.T, r *BrainRuntime, path string, at time.Time) {
	t.Helper()
	r.SetClock(NewFixedClock(at))
	s1Check(t, r.Checkpoint(path))
}

func TestHorizonHeatEducation(t *testing.T) {
	proto, parentPath, out := heatPaths(t)
	s1Check(t, os.MkdirAll(out, 0700))
	var d heatDesign
	var curriculum, development []heatCase
	s1Read(t, filepath.Join(proto, "design.json"), &d)
	s1Read(t, filepath.Join(proto, "curriculum.json"), &curriculum)
	s1Read(t, filepath.Join(proto, "development.json"), &development)
	arms := []string{"parent", "factual", "exposure", "swapped"}
	models := make(map[string]*BrainRuntime)
	logs := make(map[string]*EventLog)
	for _, arm := range arms {
		models[arm] = l1Load(t, parentPath)
		if arm == "parent" {
			continue
		}
		wal, err := OpenEventLog(filepath.Join(out, arm+".wal"))
		s1Check(t, err)
		t.Cleanup(func() { s1Check(t, wal.Close()) })
		models[arm].SetEventLog(wal)
		logs[arm] = wal
	}
	original := u2Snapshot(t, models["parent"])
	for _, arm := range arms[1:] {
		if original != u2Snapshot(t, models[arm]) {
			t.Fatal("control does not start from an identical Brain", arm)
		}
	}
	data := make([]NumericalTransition, len(curriculum))
	fit := make([]bool, len(curriculum))
	for i, row := range curriculum {
		data[i] = heatMeasurement(d, row, i)
		fit[i] = row.Role == "fit"
	}
	// Only the executed prefix of this sealed numerical table enters Brain.
	s1Write(t, filepath.Join(out, "measurement-plan.json"), data)

	stages := []heatStage{}
	bestCount, bestCorrect, previous, inactive := 0, -1, 0, 0
	committed := [2]bool{}
	for _, count := range append([]int{0}, d.Stages...) {
		stage := heatStage{Experiences: count, Development: map[string]int{}, Learning: map[string][]CompositionLearningReceipt{}}
		at := heatEducationAt
		if count > 0 {
			at = data[count-1].After.At
			for _, arm := range arms[1:] {
				heatExpose(t, models[arm], d, data[previous:count])
				if arm == "exposure" {
					continue
				}
				for output := 0; output < 2; output++ {
					receipt := heatLesson(t, models[arm], d, data[:count], fit[:count], arm == "swapped", at, output)
					stage.Learning[arm] = append(stage.Learning[arm], receipt)
				}
			}
		}
		for _, arm := range arms {
			rows, correct := heatPanel(t, models[arm], d, development, heatEvaluationAt, 1)
			stage.Development[arm] = correct
			s1Write(t, filepath.Join(out, fmt.Sprintf("development-%03d-%s.json", count, arm)), rows)
		}
		stages = append(stages, stage)
		score := stage.Development["factual"]
		changed := false
		for j, receipt := range stage.Learning["factual"] {
			committed[j] = committed[j] || receipt.Diagnosis.Committed
			changed = changed || receipt.Diagnosis.Committed
		}
		for _, arm := range arms[1:] {
			// Retain standalone checkpoints alongside the exact write-ahead journal.
			models[arm].SetEventLog(nil)
			heatCheckpoint(t, models[arm], filepath.Join(out, fmt.Sprintf("%s-%03d.json", arm, count)), at)
			models[arm].SetEventLog(logs[arm])
		}
		t.Logf("experiences=%d development=%v committed=%v", count, stage.Development, changed)
		if count > 0 && !changed && score <= stages[len(stages)-2].Development["factual"] && committed[0] && committed[1] {
			inactive++
		} else {
			inactive = 0
		}
		if score > bestCorrect {
			bestCount, bestCorrect = count, score
		}
		previous = count
		if float64(score)/float64(len(development)) >= d.MinDevelopment || inactive >= 2 {
			break
		}
	}
	if u2Snapshot(t, models["parent"]) != original {
		t.Fatal("baseline prediction mutated its Brain")
	}
	s1Write(t, filepath.Join(out, "education.json"), struct {
		Selected, Executed int
		Stages             []heatStage
	}{bestCount, previous, stages})
}

type heatPortResult struct {
	ID         string
	Perception uint64
	Revisions  uint64
	Assessment *k.PredictionAssessment
	Readout    *k.CompositionReadout
	Truth      float64
	Correct    bool
}

func heatCognitivePort(t *testing.T, r *BrainRuntime, d heatDesign, panel []heatCase, at time.Time) []heatPortResult {
	t.Helper()
	var answers []heatPortResult
	for i, row := range panel {
		stamp := at.Add(time.Duration(i) * 100 * time.Millisecond)
		before := r.LastSequence()
		in := numericalTransitionInput(d.domain(), 0, NumericalFrame{Values: row.Start[:], At: stamp}, nil, []float64{row.Meter}, &d.Tolerance)
		seq, err := r.ObserveCompositionInput(CompositionPerception{ID: "single-perception/" + row.ID, Source: "reservoirs-thermal-meter", Input: in}, stamp)
		s1Check(t, err)
		// A single native cognitive pulse. No forecast is written back to input.
		out, err := r.CognitiveProcess(Event{ID: "single-cycle/" + row.ID, Timestamp: stamp, Cycles: 1})
		s1Check(t, err)
		if seq != before+1 || out.Sequence != seq+1 {
			t.Fatal("expected one perception revision and one cognitive revision")
		}
		want := heatActual(row.Start)[0]
		rowOut := heatPortResult{row.ID, seq, out.Sequence - seq, out.PredictionAssessment, out.Composition, want, false}
		if read := out.Composition; read != nil && read.NResolution != nil && read.Accepted {
			rowOut.Correct = math.Abs(read.NResolution.Value-want) <= d.Tolerance
		}
		answers = append(answers, rowOut)
	}
	return answers
}

// The intervention works on a disposable Brain and removes only learned
// readout connections from the pre-existing numerical feature bank.
func heatAblate(t *testing.T, r *BrainRuntime, d heatDesign, outputMask int, sourceFilter func(k.NFeature) bool) int {
	t.Helper()
	cut := 0
	for output := 0; output < d.domain().StateDimensions; output++ {
		if outputMask&(1<<output) == 0 {
			continue
		}
		for _, target := range r.brain.DirectHandoffQuery(numericalTransitionQuery(d.domain(), output)) {
			for _, feature := range r.brain.BrainState.NResolution.Features {
				if !sourceFilter(feature) {
					continue
				}
				origin := r.brain.Registry.GetByID(feature.Node)
				for _, inhibitory := range []bool{false, true} {
					if s := origin.FindDynamicSynapse(target, inhibitory); s != nil && s.Dynamic.Weight != 0 {
						s.Dynamic.Weight, s.Weight = 0, 0
						cut++
					}
				}
			}
		}
	}
	return cut
}

type heatContrast struct {
	ID         string
	First      heatAnswer
	Second     heatAnswer
	ChangeGood bool
}

func TestHorizonHeatHeld(t *testing.T) {
	proto, parentPath, out := heatPaths(t)
	reference := os.Getenv("HORIZON_HEAT_EDUCATED")
	if reference == "" {
		reference = out
	}
	s1Check(t, os.MkdirAll(out, 0700))
	var d heatDesign
	var cases []heatCase
	var education struct{ Selected, Executed int }
	s1Read(t, filepath.Join(proto, "design.json"), &d)
	s1Read(t, filepath.Join(reference, "education.json"), &education)
	s1Read(t, filepath.Join(proto, "held.json"), &cases)
	if len(cases) != 64 {
		t.Fatal("held panel size changed")
	}
	path := func(arm string) string {
		return filepath.Join(reference, fmt.Sprintf("%s-%03d.json", arm, education.Selected))
	}
	arms := map[string]string{"parent": parentPath, "factual": path("factual"), "exposure": path("exposure"), "swapped": path("swapped")}
	scores := make(map[string]int)
	for _, arm := range []string{"parent", "factual", "exposure", "swapped"} {
		r := l1Load(t, arms[arm])
		before := u2Snapshot(t, r)
		rows, correct := heatPanel(t, r, d, cases, heatEvaluationAt, 1)
		if u2Snapshot(t, r) != before {
			t.Fatal("held readout changed canonical state")
		}
		scores[arm] = correct
		s1Write(t, filepath.Join(out, "held-"+arm+".json"), rows)
	}
	for _, row := range cases {
		if heatMaxDistance(row.Start, heatActual(row.Start)) <= d.Tolerance {
			scores["temperature-persistence"]++
		}
	}
	factual := l1Load(t, arms["factual"])
	for _, steps := range []int{2, 4} {
		rows, correct := heatPanel(t, factual, d, cases, heatEvaluationAt, steps)
		name := fmt.Sprintf("native-rollout-%d", steps)
		scores[name] = correct
		s1Write(t, filepath.Join(out, name+".json"), rows)
	}

	cuts := map[string]int{}
	for _, item := range []struct {
		name   string
		mask   int
		filter func(k.NFeature) bool
	}{
		{"both-readouts", 3, func(k.NFeature) bool { return true }},
		{"left-readout", 1, func(k.NFeature) bool { return true }},
		{"right-readout", 2, func(k.NFeature) bool { return true }},
		{"product-readouts", 3, func(f k.NFeature) bool { return f.Kind == 2 || f.Kind == 3 }},
	} {
		branch := l1Load(t, arms["factual"])
		cuts[item.name] = heatAblate(t, branch, d, item.mask, item.filter)
		rows, correct := heatPanel(t, branch, d, cases, heatEvaluationAt, 1)
		scores[item.name] = correct
		s1Write(t, filepath.Join(out, "cut-"+item.name+".json"), rows)
	}

	var nuisance, relevantLeft, relevantRight []heatContrast
	for _, row := range cases {
		low, high := row, row
		low.Meter, high.Meter = d.MeterChallenge[0], d.MeterChallenge[1]
		a := heatProbe(t, factual, d, low, heatEvaluationAt, 1)
		b := heatProbe(t, factual, d, high, heatEvaluationAt, 1)
		good := a.Correct && b.Correct && heatMaxDistance(a.Predicted[0], b.Predicted[0]) <= d.NuisanceTolerance
		nuisance = append(nuisance, heatContrast{row.ID, a, b, good})
		if good {
			scores["nuisance"]++
		}
		original := heatProbe(t, factual, d, row, heatEvaluationAt, 1)
		for channel, keep := range []*[]heatContrast{&relevantLeft, &relevantRight} {
			shifted := row
			if row.Start[channel] <= .44 {
				shifted.Start[channel] += .15
			} else {
				shifted.Start[channel] -= .15
			}
			changed := heatProbe(t, factual, d, shifted, heatEvaluationAt, 1)
			good := original.Correct && changed.Correct
			if good {
				for j := 0; j < 2; j++ {
					got := changed.Predicted[0][j] - original.Predicted[0][j]
					want := changed.Actual[0][j] - original.Actual[0][j]
					good = good && math.Abs(got-want) <= d.CrossTolerance
				}
			}
			*keep = append(*keep, heatContrast{row.ID, original, changed, good})
			if good {
				scores[fmt.Sprintf("change-sensor-%d", channel)]++
			}
		}
	}
	for name, data := range map[string][]heatContrast{"nuisance": nuisance, "change-sensor-0": relevantLeft, "change-sensor-1": relevantRight} {
		s1Write(t, filepath.Join(out, name+".json"), data)
	}
	for _, arm := range []string{"parent", "factual"} {
		rows := heatCognitivePort(t, l1Load(t, arms[arm]), d, cases, heatEvaluationAt)
		for _, row := range rows {
			if row.Correct {
				scores["single-cognitive-port-"+arm]++
			}
		}
		s1Write(t, filepath.Join(out, "single-cognitive-port-"+arm+".json"), rows)
	}
	s1Write(t, filepath.Join(out, "held-summary.json"), map[string]any{"scores": scores, "cuts": cuts, "cases": len(cases)})
	t.Logf("selected=%d held=%v cuts=%v", education.Selected, scores, cuts)
}

func TestHorizonHeatRestoreAndDelay(t *testing.T) {
	proto, parent, out := heatPaths(t)
	var d heatDesign
	var selection struct{ Selected, Executed int }
	var cases []heatCase
	s1Read(t, filepath.Join(proto, "design.json"), &d)
	s1Read(t, filepath.Join(out, "education.json"), &selection)
	s1Read(t, filepath.Join(proto, "held.json"), &cases)
	var ports cwPort
	s1Read(t, os.Getenv("P2_PORTS"), &ports)
	at := heatEvaluationAt.Add(24 * time.Hour)
	for _, arm := range []string{"parent", "factual"} {
		source := parent
		if arm == "factual" {
			source = filepath.Join(out, fmt.Sprintf("factual-%03d.json", selection.Selected))
		}
		r := l1Load(t, source)
		_, _, err := r.Process(Event{ID: "heat-retention-delay", Timestamp: at, EpisodeID: "disjoint-observation", Cycles: 1, ResetContext: true,
			NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{ports.Local[7]}},
		})
		s1Check(t, err)
		heatCheckpoint(t, r, filepath.Join(out, "delayed-"+arm+".json"), at)
		answers, correct := heatPanel(t, r, d, cases, at.Add(time.Second), 1)
		s1Write(t, filepath.Join(out, "delayed-panel-"+arm+".json"), answers)
		t.Logf("delay %s: %d/%d", arm, correct, len(cases))
	}
}

func heatBenchmarkInput(b *testing.B) (*BrainRuntime, heatDesign, heatCase) {
	proto, source, _ := heatPaths(b)
	var design heatDesign
	var cases []heatCase
	for path, target := range map[string]any{"design.json": &design, "development.json": &cases} {
		raw, err := os.ReadFile(filepath.Join(proto, path))
		if err != nil {
			b.Fatal(err)
		}
		if err := json.Unmarshal(raw, target); err != nil {
			b.Fatal(err)
		}
	}
	r := NewBrainRuntime(k.NewBrain())
	if err := r.RestoreCheckpoint(source); err != nil {
		b.Fatal(err)
	}
	return r, design, cases[0]
}

func BenchmarkHorizonHeatNative(b *testing.B) {
	r, design, row := heatBenchmarkInput(b)
	for _, step := range []int{1, 2, 4} {
		b.Run(fmt.Sprintf("steps-%d", step), func(b *testing.B) {
			req := heatRequest(design, row, heatEvaluationAt, step)
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				out, err := r.ImagineNumericalTrajectory(req)
				if err != nil || !slices.Contains([]string{"complete", "untrained-transition", "precision-not-met"}, out.StopReason) {
					b.Fatalf("unexpected benchmark response %s: %v", out.StopReason, err)
				}
			}
		})
	}
}

func BenchmarkHorizonHeatCognitiveCycle(b *testing.B) {
	r, design, row := heatBenchmarkInput(b)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		at := heatEvaluationAt.Add(time.Duration(i) * 100 * time.Millisecond)
		in := numericalTransitionInput(design.domain(), 0, NumericalFrame{Values: row.Start[:], At: at}, nil, []float64{row.Meter}, &design.Tolerance)
		seq, err := r.ObserveCompositionInput(CompositionPerception{ID: fmt.Sprintf("benchmark-meter/%d", i), Source: "reservoirs-thermal-meter", Input: in}, at)
		if err != nil {
			b.Fatal(err)
		}
		event := Event{ID: fmt.Sprintf("benchmark-cycle/%d", i), Timestamp: at, Cycles: 1}
		b.StartTimer()
		out, err := r.CognitiveProcess(event)
		b.StopTimer()
		if err != nil || out.Sequence != seq+1 || out.Composition == nil {
			b.Fatalf("single cognitive revision required: %v", err)
		}
		b.StartTimer()
	}
}

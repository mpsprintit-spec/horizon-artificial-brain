//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

var creditArms = []string{"A", "B", "C", "D", "G"}
var creditEvalArms = []string{"A", "B", "C", "D", "E", "F", "G"}

const choiceMeterStep = 100 * time.Millisecond

type creditProtocol struct {
	Stages    []int   `json:"stages"`
	Tolerance float64 `json:"utility_precision"`
	Tie       float64 `json:"primary_tie_tolerance"`
}

type creditCase struct {
	phase2SelectionRow
	Sample, Cost float64
}

type creditFixture struct {
	study   phase3Study
	ports   phase3Fixture
	catalog []k.NodeID
	options [4][]k.NodeID
	plan    [4][]k.NodeID
}

func creditDomain(option int) NumericalDomain {
	return NumericalDomain{ID: uint16(49000 + option), StateDimensions: 2, StepNS: int64(choiceMeterStep)}
}

func creditTeachRelation(t testing.TB, r *BrainRuntime, from, to, context []k.NodeID, id string, at time.Time) {
	t.Helper()
	e := learning.Experience{NeuralSequence: [][]k.NodeID{from, to}, Weight: .9, Confidence: .95, Reliability: 1,
		Timestamp: at, ExperienceID: id, EpisodeID: id, IndependenceGroup: id,
		Source: "observed-available-operation", CausalGroup: "numerical-choice-relation"}
	if len(context) > 0 {
		e.NeuralContext = [][]k.NodeID{context}
	}
	_, err := r.LearnExperience(e, at)
	if err != nil {
		t.Fatal(err)
	}
}

func creditSetupFixture(t testing.TB, r *BrainRuntime, u uncaNumericalStudy, prepare bool, at time.Time) creditFixture {
	t.Helper()
	s, x := u.fixture(t, r)
	f := creditFixture{study: s, ports: x, plan: s.p2.Option}
	// The already learned empty spelling makes the available idle operation explicit.
	f.plan[0] = s.p2.Stop
	ground := func(v k.NeuralVector) []k.NodeID {
		if prepare {
			_, err := r.GroundVectorAt(v, at)
			if err != nil {
				t.Fatal(err)
			}
		}
		return r.brain.GroundedNumericalRelation(v)
	}
	f.catalog = ground(phase3FixtureVector(8))
	operation := ground(numericalRelationLandmark(numericalChoiceOperation))
	ground(numericalRelationLandmark(numericalChoiceEstimate))
	for i := range f.options {
		f.options[i] = ground(phase3FixtureVector(9 + i))
		if len(f.options[i]) == 0 {
			t.Fatal("missing calibrated affordance reference", i)
		}
		if !prepare {
			continue
		}
		for rep := 0; rep < 5; rep++ {
			creditTeachRelation(t, r, f.catalog, f.options[i], nil, fmt.Sprintf("credit-affordance-%d-%d", i, rep), at)
			creditTeachRelation(t, r, operation, f.plan[i], f.options[i], fmt.Sprintf("credit-operation-%d-%d", i, rep), at)
		}
	}
	return f
}

func creditOpen(t *testing.T, file string, r *BrainRuntime) *EventLog {
	t.Helper()
	s1Check(t, os.MkdirAll(filepath.Dir(file), 0700))
	wal, err := OpenEventLog(file)
	s1Check(t, err)
	r.SetEventLog(wal)
	t.Cleanup(func() { _ = wal.Close() })
	return wal
}

func creditMeasurement(row creditCase, at time.Time, coarse bool) NumericalFrame {
	values := []float64{row.Heat[0] - row.Goal[0], row.Fluid[0] - row.Goal[1]}
	for i, v := range values {
		if coarse {
			values[i] = math.Copysign(1, v)
		} else {
			values[i] = v * v
		}
	}
	return NumericalFrame{Values: values, At: at}
}

func creditRequest(r *BrainRuntime, f creditFixture, row creditCase, at time.Time, precision float64, explore, estimate, missing bool) NumericalExecutionRequest {
	req := uncaNumericalPacket(f.study, f.ports, r, row.phase2SelectionRow, "credit-control", at)
	req.SelectedReadsOnly = true
	req.Choice = &NumericalChoiceRequest{Cue: f.catalog, SampleID: row.ID + "/goal-deviation", UseEstimate: estimate,
		Measurement: numericalTransitionObservation(creditDomain(0), creditMeasurement(row, at, false), nil, nil, &precision)}
	if explore {
		req.Choice.Sample = &row.Sample
	}
	if missing {
		req.Frames = slices.Delete(req.Frames, 1, 2)
	}
	return req
}

func creditIndex(f creditFixture, ids []k.NodeID) int {
	return slices.IndexFunc(f.options[:], func(o []k.NodeID) bool { return handIDS(o, ids) })
}

func creditSelected(f creditFixture, run NumericalExecution) int {
	if run.Choice != nil && run.Choice.Selected >= 0 {
		return creditIndex(f, run.Choice.Options[run.Choice.Selected].Population)
	}
	return phase3CountSelected(run, f.study.p2)
}

type creditPhysical struct {
	Selected, Executed, Optimal int
	Measured, Applied, Residual [2]float64
	Utility, Ideal, Regret      float64
	Reads                       int
}

func creditMeasure(f creditFixture, row creditCase, run NumericalExecution, missing bool) creditPhysical {
	p := creditPhysical{Selected: creditSelected(f, run), Measured: [2]float64{heatActual(row.Heat)[0], phase2FluidActual(row.Fluid, row.Stroke, row.Dwell)[0]}}
	for index, op := range run.Invocations {
		if op.Read != nil {
			p.Reads++
		}
		if !slices.Contains(run.Conclusions, index) || op.Fact == nil || !op.Fact.Accepted {
			continue
		}
		for channel, reader := range f.study.p2.Query {
			if handIDS(op.Reader, reader) {
				p.Executed |= 1 << channel
				p.Applied[channel] = max(-1, min(1, row.Goal[channel]-op.Fact.Value))
			}
		}
	}
	p.Utility = -row.Cost * float64(p.Reads)
	for channel, actual := range p.Measured {
		idle := actual - row.Goal[channel]
		p.Residual[channel] = idle + p.Applied[channel]
		p.Utility -= .5 * p.Residual[channel] * p.Residual[channel]
		idleCost := .5 * idle * idle
		if idleCost > row.Cost && !(missing && channel == 1) {
			p.Optimal |= 1 << channel
			p.Ideal -= row.Cost
		} else {
			p.Ideal -= idleCost
		}
	}
	p.Regret = p.Ideal - p.Utility
	return p
}

type creditTrial struct {
	Case          creditCase
	Choice        int
	Measurement   k.CompositionInput
	Outcome       ucChoiceObservation
	OutcomeSource string
	Receipt       *ucChoiceReceipt
	Physical      creditPhysical
}

type creditArm struct {
	name, dir   string
	r           *BrainRuntime
	f           creditFixture
	wal         *EventLog
	pending     [4][]creditTrial
	bound       [4]bool
	trace       *json.Encoder
	Negative    int
	Accepted    int
	BindingNS   int64
	TeachingNS  int64
	Diagnostics []map[string]any
}

func (a *creditArm) trial(t *testing.T, row creditCase, at time.Time, precision float64) creditTrial {
	t.Helper()
	req := creditRequest(a.r, a.f, row, at, precision, true, false, false)
	session := ucChoiceSession{r: a.r}
	var run NumericalExecution
	var ticket *ucChoiceTicket
	var err error
	if a.name == "D" {
		run, ticket, err = session.execute(req)
	} else {
		run, err = a.r.ExecuteLearnedNumerical(req)
	}
	s1Check(t, err)
	if run.Status != "complete" || run.Choice == nil || run.Choice.Status != "exploratory" || run.CognitiveCycles != 1 {
		t.Fatalf("%s %s could not execute a learned choice: %s %+v", a.name, row.ID, run.Status, run.Choice)
	}
	physical := creditMeasure(a.f, row, run, false)
	if physical.Selected < 0 || physical.Selected != physical.Executed {
		t.Fatalf("selection failed to actuate on %s: %+v", row.ID, physical)
	}
	o := ucChoiceObservation{Action: ucChoiceAction{ID: row.ID + "/actuator", Device: "reservoir-goal-actuator", At: at.Add(choiceMeterStep / 2)},
		SampleID: row.ID + "/meter", At: at.Add(choiceMeterStep), NetReturn: physical.Utility}
	trial := creditTrial{Case: row, Choice: physical.Selected, Measurement: run.Choice.Measurement, Outcome: o, OutcomeSource: row.ID, Physical: physical}
	if a.name == "D" {
		if ticket == nil {
			t.Fatal("authentic execution did not issue a choice ticket")
		}
		begin := time.Now()
		o.Action.Ticket = *ticket
		foreign := o.Action
		foreign.Ticket.Episode += "-foreign"
		if session.acknowledge(foreign) == nil {
			t.Fatal("foreign source was acknowledged")
		}
		s1Check(t, session.acknowledge(o.Action))
		late := o
		late.At = at.Add(ucTTL + time.Nanosecond)
		if _, err := session.observe(late); err == nil {
			t.Fatal("late observation was accepted")
		}
		receipt, err := session.observe(o)
		s1Check(t, err)
		if receipt.Digest == "" || len(receipt.Released) != physical.Reads || !handIDS(receipt.Option.Population, a.f.options[physical.Selected]) {
			t.Fatal("receipt does not describe the realized released operations")
		}
		if _, err := session.observe(o); err == nil {
			t.Fatal("duplicate observation was accepted")
		}
		a.BindingNS += time.Since(begin).Nanoseconds()
		a.Accepted++
		a.Negative += 3
		trial.Receipt, trial.Outcome, trial.Measurement = &receipt, receipt.Observation, receipt.Measurement
	}
	s1Check(t, a.trace.Encode(map[string]any{"trial": trial, "execution": run}))
	return trial
}

func (a *creditArm) teach(t *testing.T, stage int, at time.Time, precision float64) {
	t.Helper()
	for option, examples := range a.pending {
		if len(examples) < 12 {
			continue
		}
		a.pending[option] = nil
		lesson := NumericalTransitionLesson{ID: fmt.Sprintf("choice-%s-%03d-%d", a.name, stage, option),
			Domain: creditDomain(option), Output: 0, RequiredPrecision: &precision}
		var bindings []string
		var donors []string
		for i, x := range examples {
			before := creditMeasurement(x.Case, x.Outcome.Action.At.Add(-choiceMeterStep/2), a.name == "B")
			if a.name != "B" {
				// Consume precisely the feature lanes captured at the decision.
				before.Values = slices.Clone(x.Measurement.Sequence[3][:2])
				before.At = x.Measurement.Scene.ObservedAt
			}
			if x.Receipt != nil {
				bindings = append(bindings, x.Receipt.Digest)
			}
			donors = append(donors, x.OutcomeSource)
			row := NumericalTransition{Before: before, After: NumericalFrame{At: x.Outcome.At, Values: []float64{x.Outcome.NetReturn, 0}}, EpisodeID: x.Case.ID}
			if i%3 == 0 {
				lesson.Check = append(lesson.Check, row)
			} else {
				lesson.Fit = append(lesson.Fit, row)
			}
		}
		exposure, err := CompileNumericalTransitionTarget(lesson, at)
		s1Check(t, err)
		exposure.Resolution.Proposal = &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: k.NSparsePrecisionResearchV1, PreserveShared: true}
		if len(bindings) > 0 {
			exposure.CausalGroup = "consumed:" + k.NativeDigest(bindings)
		}
		// The clock of the meter is independent of the physical transaction that
		// submits the course. Never refresh a stale observation with commit time.
		exposure.After.ObservedAt = examples[len(examples)-1].Outcome.At
		exposure.TrainingOnly = true
		liveScene := k.NativeDigest(a.r.composition)
		begin := time.Now()
		_, confirmation, err := a.r.LearnCompositionWithDiagnosis(exposure, at)
		a.TeachingNS += time.Since(begin).Nanoseconds()
		if err != nil && a.name == "B" && strings.Contains(err.Error(), "numerical check repeats encoded fit input") {
			a.Diagnostics = append(a.Diagnostics, map[string]any{"stage": stage, "option": option, "examples": len(examples), "rejected": err.Error()})
			continue
		}
		s1Check(t, err)
		if confirmation == nil {
			t.Fatal("native learner did not expose a diagnosis")
		}
		if k.NativeDigest(a.r.composition) != liveScene {
			t.Fatal("education published its historical observations as the live scene")
		}
		a.Diagnostics = append(a.Diagnostics, map[string]any{"stage": stage, "option": option, "examples": len(examples),
			"receipt_ids": bindings, "donor_ids": donors, "learning": confirmation})
		if reader := a.r.brain.DirectHandoffQuery(numericalTransitionQuery(lesson.Domain, 0)); !a.bound[option] && len(reader) > 0 && confirmation.Diagnosis.Committed {
			role := a.r.brain.GroundedNumericalRelation(numericalRelationLandmark(numericalChoiceEstimate))
			for rep := 0; rep < 5; rep++ {
				creditTeachRelation(t, a.r, role, reader, a.f.options[option], fmt.Sprintf("credit-estimator-%d-%d", option, rep), at)
			}
			a.bound[option] = true
		}
	}
}

type creditScore struct {
	Total, Correct, Executed, OneCycle, Estimates, Qualified, Reads int
	SelectionNS, ExecutionNS, EstimateNS                            int64
	Regret, Utility                                                 float64
	Confusion                                                       [4][5]int
	Status                                                          map[string]int
}

func creditEval(t *testing.T, u uncaNumericalStudy, r *BrainRuntime, cases []creditCase, precision float64, estimate, missing bool, trace *json.Encoder, tie float64) creditScore {
	t.Helper()
	f := creditSetupFixture(t, r, u, false, time.Time{})
	at := r.nowLocked().Add(2 * time.Second)
	result := creditScore{Status: map[string]int{}}
	for i, row := range cases {
		req := creditRequest(r, f, row, at.Add(time.Duration(i)*time.Millisecond), precision, false, estimate, missing)
		run, err := r.ExecuteLearnedNumerical(req)
		s1Check(t, err)
		physical := creditMeasure(f, row, run, missing)
		result.Total++
		result.Regret += physical.Regret
		result.Utility += physical.Utility
		result.Reads += physical.Reads
		result.Confusion[physical.Optimal][physical.Selected+1]++
		result.Status[run.Status]++
		if physical.Selected == physical.Optimal {
			result.Correct++
		}
		if physical.Selected == physical.Optimal && physical.Executed == physical.Optimal && run.Status == "complete" {
			result.Executed++
		}
		if run.CognitiveCycles == 1 && run.SelectionSteps == 0 && run.ExternalCalls == 1 {
			result.OneCycle++
		}
		if physical.Regret <= tie {
			result.Qualified++
		}
		if run.Choice != nil {
			result.EstimateNS += run.Choice.EstimateNS
			if run.Choice.Status == "estimated" {
				result.Estimates++
			}
		}
		result.SelectionNS += run.SelectionCostNS
		result.ExecutionNS += run.InvocationCostNS + run.TransferCostNS
		if trace != nil {
			s1Check(t, trace.Encode(map[string]any{"case": row, "physical": physical, "execution": run}))
		}
	}
	if result.Total > 0 {
		result.Regret /= float64(result.Total)
		result.Utility /= float64(result.Total)
	}
	return result
}

func creditInputs(t *testing.T, file string, output any) {
	t.Helper()
	root := os.Getenv("HORIZON_CREDIT_PROTOCOL")
	if root == "" {
		t.Skip("requires frozen native credit protocol")
	}
	phase2Read(t, filepath.Join(root, file+".json"), output)
}

func creditPath(t *testing.T, u uncaNumericalStudy) (string, string) {
	t.Helper()
	base := os.Getenv("HORIZON_CREDIT_BASE")
	if base == "" {
		t.Skip("requires verified 8d83d45 final D checkpoint")
	}
	out := filepath.Join(u.output, "credit")
	s1Check(t, os.MkdirAll(out, 0700))
	return base, out
}

func TestNativeCreditIntegration(t *testing.T) {
	u := uncaNumericalSetup(t)
	base, out := creditPath(t, u)
	var d creditProtocol
	var train, development []creditCase
	creditInputs(t, "protocol", &d)
	creditInputs(t, "train", &train)
	creditInputs(t, "development", &development)
	start := filepath.Join(out, "start.json")
	r := uncaLoad(t, base)
	origin := r.nowLocked().Add(2 * time.Second)
	setup := creditOpen(t, filepath.Join(out, "affordances.wal"), r)
	creditSetupFixture(t, r, u, true, origin)
	r.SetEventLog(nil)
	s1Check(t, setup.Close())
	heatCheckpoint(t, r, start, origin)
	arms := map[string]*creditArm{}
	for _, name := range creditArms {
		r := uncaLoad(t, start)
		dir := filepath.Join(out, name)
		wal := creditOpen(t, filepath.Join(dir, "education.wal"), r)
		arms[name] = &creditArm{name: name, r: r, dir: dir, wal: wal,
			f: creditSetupFixture(t, r, u, false, origin), trace: phase3Trace(t, filepath.Join(dir, "episodes.jsonl"))}
	}
	stages := map[int]map[string]creditScore{}
	last := 0
	var swapped []creditTrial
	for _, n := range d.Stages {
		for i := last; i < n; i++ {
			row, at := train[i], origin.Add(time.Duration(i+1)*2*time.Second)
			var reference creditPhysical
			for j, name := range creditArms {
				a := arms[name]
				x := a.trial(t, row, at, d.Tolerance)
				if j == 0 {
					reference = x.Physical
				} else if x.Physical.Selected != reference.Selected || math.Abs(x.Physical.Utility-reference.Utility) > 1e-9 {
					t.Fatalf("comparison %s changed experience %s: %+v versus %+v", name, row.ID, x.Physical, reference)
				}
				if name == "G" {
					swapped = append(swapped, x)
				} else if name != "A" {
					a.pending[x.Choice] = append(a.pending[x.Choice], x)
				}
			}
		}
		if len(swapped) > 1 {
			for i, sample := range swapped {
				donor := swapped[(i+1)%len(swapped)]
				sample.Outcome.NetReturn, sample.OutcomeSource = donor.Outcome.NetReturn, donor.Case.ID
				g := arms["G"]
				g.pending[sample.Choice] = append(g.pending[sample.Choice], sample)
			}
			swapped = nil
		}
		at := origin.Add(time.Duration(n)*2*time.Second + 500*time.Millisecond)
		paths := map[string]string{}
		for _, name := range creditArms {
			a := arms[name]
			a.teach(t, n, at, d.Tolerance)
			a.r.SetEventLog(nil)
			path := filepath.Join(a.dir, fmt.Sprintf("stage-%03d.json", n))
			heatCheckpoint(t, a.r, path, at)
			a.r.SetEventLog(a.wal)
			paths[name] = path
		}
		paths["E"], paths["F"] = paths["D"], paths["D"]
		stages[n] = map[string]creditScore{}
		for _, name := range creditEvalArms {
			stages[n][name] = creditEval(t, u, uncaLoad(t, paths[name]), development, d.Tolerance, name == "E" || name == "G", false, nil, d.Tie)
		}
		t.Logf("development after %d: baseline %d, integrated %d, swapped %d of %d", n, stages[n]["A"].Correct, stages[n]["E"].Correct, stages[n]["G"].Correct, len(development))
		s1Write(t, filepath.Join(out, "development.json"), stages)
		if n < d.Stages[len(d.Stages)-1] {
			for _, name := range creditArms {
				uncaCompress(t, paths[name])
			}
		}
		last = n
	}
	assessments := map[string]map[string]creditScore{}
	for _, panel := range []string{"held", "boundary", "missing"} {
		var cases []creditCase
		creditInputs(t, panel, &cases)
		assessments[panel] = map[string]creditScore{}
		for _, name := range creditEvalArms {
			checkpoint := name
			if name == "E" || name == "F" {
				checkpoint = "D"
			}
			path := filepath.Join(out, checkpoint, fmt.Sprintf("stage-%03d.json", last))
			trace := phase3Trace(t, filepath.Join(out, fmt.Sprintf("%s-%s.jsonl", panel, name)))
			assessments[panel][name] = creditEval(t, u, uncaLoad(t, path), cases, d.Tolerance, name == "E" || name == "G", panel == "missing", trace, d.Tie)
		}
	}
	controls := map[string]any{}
	for _, name := range creditArms {
		a := arms[name]
		a.r.SetEventLog(nil)
		s1Check(t, a.wal.Close())
		controls[name] = map[string]any{"accepted": a.Accepted, "rejected": a.Negative, "binding_ns_with_controls": a.BindingNS,
			"fit_learning_ns": a.TeachingNS, "attempts": a.Diagnostics, "bound_options": a.bound}
	}
	s1Write(t, filepath.Join(out, "controls.json"), controls)
	s1Write(t, filepath.Join(out, "assessment.json"), assessments)
	t.Logf("held after %d: baseline %d, integrated %d, ablated %d, swapped %d", last, assessments["held"]["A"].Correct,
		assessments["held"]["E"].Correct, assessments["held"]["F"].Correct, assessments["held"]["G"].Correct)
}

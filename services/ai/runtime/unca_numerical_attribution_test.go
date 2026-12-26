//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestUNCANumericalReceipts(t *testing.T) {
	u := uncaNumericalSetup(t)
	r := uncaLoad(t, u.base)
	s, x := u.fixture(t, r)
	at := r.nowLocked().Add(time.Second)
	row := u.rows(t, "development")[0]
	session := ucNewNumerical(r)
	req := uncaNumericalPacket(s, x, r, phase3CalRow(row), uncaObservationContext, at)
	// Supply an addressable instrument in the same packet that is never called.
	unused := req.Frames[0]
	unused.Address = x.Sensors[3]
	unused.SampleID = row.ID + "/unused-instrument"
	req.Frames = append(req.Frames, unused)
	run, cmd, err := session.execute(req)
	s1Check(t, err)
	if cmd == nil || run.ConsumedFacts != 2 {
		t.Fatal("expected one authentic numerical command after two consumptions")
	}
	action, outcome, meter := uncaAction(row, run, cmd, at, time.Duration(s.d.StepMS)*time.Millisecond)
	trace := phase3Trace(t, filepath.Join(u.study.p.out, "receipt-cases.jsonl"))
	results := map[string]string{}
	rejected := func(name string, candidate any, err error) {
		if err == nil {
			t.Fatalf("invalid %s receipt accepted", name)
		}
		results[name] = err.Error()
		s1Check(t, trace.Encode(map[string]any{"case": name, "input": candidate, "rejected": err.Error()}))
	}
	_, err = session.observe(outcome)
	rejected("without-actuator-acknowledgment", outcome, err)
	changed := outcome.Action
	changed.Command.Context = "other-instrument-context"
	rejected("context", changed, session.acknowledge(changed))
	changed = outcome.Action
	changed.Command.Revision++
	rejected("revision", changed, session.acknowledge(changed))
	changed = outcome.Action
	changed.Command.Digest = k.NativeDigest(req.Frames[3])
	rejected("available-but-unused", changed, session.acknowledge(changed))
	changed = outcome.Action
	changed.Command.Conclusion = 0
	rejected("produced-but-not-actuator-command", changed, session.acknowledge(changed))
	changed = outcome.Action
	changed.Command.Episode = "operation-not-performed"
	rejected("no-execution", changed, session.acknowledge(changed))
	s1Check(t, session.acknowledge(outcome.Action))
	rejected("duplicate-acknowledgment", outcome.Action, session.acknowledge(outcome.Action))
	bad := outcome
	bad.At = at.Add(ucTTL + time.Nanosecond)
	_, err = session.observe(bad)
	rejected("late", bad, err)
	bad = outcome
	bad.At = bad.Action.At
	_, err = session.observe(bad)
	rejected("outcome-precedes-sample-boundary", bad, err)
	bad = outcome
	bad.Action.ID += "-other"
	_, err = session.observe(bad)
	rejected("action-identity", bad, err)
	bad = outcome
	bad.Action.Command.Digest = k.NativeDigest(run.Invocations[0].Fact)
	_, err = session.observe(bad)
	rejected("source-identity", bad, err)
	factual, err := session.observe(outcome)
	s1Check(t, err)
	if factual.Digest == "" || len(factual.Evidence.Sources) != 2 ||
		math.Abs(outcome.Residual+outcome.Action.Applied-meter.Reported) > u.design.Epsilon ||
		factual.Evidence.Receiver.SourceSampleID != run.Invocations[cmd.Conclusion].InputSample {
		t.Fatal("factual receipt does not link the action to the physical result")
	}
	for _, source := range factual.Evidence.Sources {
		if source.Fact.SourceSampleID == unused.SampleID {
			t.Fatal("unused input received consumption credit")
		}
	}
	s1Check(t, trace.Encode(map[string]any{"case": "factual", "receipt": factual, "action": action, "execution": run, "physical": meter}))
	_, err = session.observe(outcome)
	rejected("duplicate-outcome", outcome, err)
	_, _, err = session.execute(req)
	rejected("duplicate-execution-identity", req.ObservationID, err)

	donor := u.rows(t, "development")[1]
	later := at.Add(time.Second)
	req = uncaNumericalPacket(s, x, r, phase3CalRow(donor), uncaObservationContext, later)
	run, cmd, err = session.execute(req)
	s1Check(t, err)
	_, second, _ := uncaAction(donor, run, cmd, later, time.Duration(s.d.StepMS)*time.Millisecond)
	s1Check(t, session.acknowledge(second.Action))
	_, err = session.observe(outcome)
	rejected("swapped-authentic-outcome", outcome, err)
	phase2Advance(t, r, s.p.ports, "intervening-context", later.Add(time.Second))
	_, err = session.observe(second)
	rejected("stale-revision-after-acknowledgment", second, err)
	t.Logf("accepted one authentic action with %d consumed inputs; rejected %d nonmatching cases", len(factual.Evidence.Sources), len(results))
	s1Write(t, filepath.Join(u.study.p.out, "receipt-summary.json"), map[string]any{
		"factual": 1, "invalid": len(results), "rejected": results, "receipt_bytes": uncaJSONSize(t, factual),
		"consume_trace_bytes": uncaJSONSize(t, factual.Evidence)})
}

type uncaAttributionEndpoint struct {
	TruePositive, FalsePositive, FalseNegative, TrueNegative int
}

func (e *uncaAttributionEndpoint) record(predicted, observed bool) {
	switch {
	case predicted && observed:
		e.TruePositive++
	case predicted:
		e.FalsePositive++
	case observed:
		e.FalseNegative++
	default:
		e.TrueNegative++
	}
}

func (e uncaAttributionEndpoint) evidence() map[string]any {
	res := map[string]any{"TP": e.TruePositive, "FP": e.FalsePositive, "FN": e.FalseNegative, "TN": e.TrueNegative,
		"precision": nil, "recall": nil}
	if e.TruePositive+e.FalseNegative != 0 {
		res["recall"] = float64(e.TruePositive) / float64(e.TruePositive+e.FalseNegative)
		if e.TruePositive+e.FalsePositive != 0 {
			res["precision"] = float64(e.TruePositive) / float64(e.TruePositive+e.FalsePositive)
		}
	}
	return res
}

type uncaAttributionReadout struct {
	Selection []k.NodeID
	Calls     [][]k.NodeID
	Uses      [][2]string
	Inputs    [][2]float64
	Action    phase3Consequence
}

func uncaAttribReadout(run NumericalExecution, measure phase2Calorimetry) uncaAttributionReadout {
	var result uncaAttributionReadout
	if len(run.CognitiveForecasts) != 0 {
		result.Selection = run.CognitiveForecasts[0].NodeIDs
	}
	var read *k.CompositionReadout
	if len(run.Conclusions) == 1 && run.Status == "complete" {
		read = run.Invocations[run.Conclusions[0]].Read
	}
	result.Action = phase3Apply(read, measure)
	for _, invocation := range run.Invocations {
		if invocation.Read == nil {
			continue
		}
		result.Calls = append(result.Calls, invocation.Reader)
		for _, used := range invocation.Consumed {
			result.Uses = append(result.Uses, [2]string{numericalPopulationKey(run.Invocations[used.Fact].Reader),
				numericalPopulationKey(invocation.Reader)})
			result.Inputs = append(result.Inputs, [2]float64{used.Value, used.AbsError})
		}
	}
	return result
}

func (before uncaAttributionReadout) changed(after uncaAttributionReadout, tol float64) []bool {
	moved := before.Action.Actuated != after.Action.Actuated
	input := len(before.Inputs) != len(after.Inputs)
	for i, before := range before.Inputs[:min(len(before.Inputs), len(after.Inputs))] {
		x := after.Inputs[i]
		input = input || math.Abs(before[0]-x[0]) > tol || math.Abs(before[1]-x[1]) > tol
	}
	return []bool{!slices.Equal(before.Selection, after.Selection), !reflect.DeepEqual(before.Calls, after.Calls),
		!reflect.DeepEqual(before.Uses, after.Uses), input, moved,
		moved || math.Abs(before.Action.Command-after.Action.Command) > tol,
		math.Abs(before.Action.Residual-after.Action.Residual) > tol}
}

type uncaTrialCut struct {
	name  string
	role  int
	query []int
}

func uncaContributionRuns(t *testing.T, u uncaNumericalStudy, rows []phase2CoupledRow, cut uncaTrialCut) ([]NumericalExecution, int) {
	t.Helper()
	r := uncaLoad(t, u.base)
	s, x := u.fixture(t, r)
	changed := 0
	switch cut.name {
	case "selector":
		changed = phase3Cut(r, "phase3-joint-selection", nil)
	case "thermal-invocation", "fluid-invocation":
		i := 0
		if cut.name == "fluid-invocation" {
			i = 1
		}
		changed = phase3Cut(r, phase3Invoke, func(tr *k.ObservationTrace) bool {
			return len(tr.Context) == 1 && handIDS(tr.Context[0], x.Readers[i])
		})
	case "successor":
		changed = phase3Cut(r, phase3Next, func(tr *k.ObservationTrace) bool {
			return handIDS(tr.Stimulus[len(tr.Stimulus)-1], x.Readers[2])
		})
	case "lane-0", "lane-1":
		marker := r.brain.GroundedNumericalRelation(numericalRelationLandmark(cut.role))
		changed = phase3Cut(r, phase3Lane, func(tr *k.ObservationTrace) bool {
			return handIDS(tr.Stimulus[0], marker)
		})
	}
	for _, i := range cut.query {
		changed += phase2Ablate(t, r, r.brain.DirectHandoffPrototype(x.Readers[i]))
	}
	at := r.nowLocked().Add(time.Second)
	result := make([]NumericalExecution, 0, len(rows))
	for i, row := range rows {
		req := uncaNumericalPacket(s, x, r, phase3CalRow(row), "causal-reservoir", at.Add(time.Duration(i)*time.Millisecond))
		run, err := r.ExecuteLearnedNumerical(req)
		s1Check(t, err)
		result = append(result, run)
	}
	return result, changed
}

func uncaCutPredictions(cut uncaTrialCut, before NumericalExecution, predicates []bool) []bool {
	switch cut.name {
	case "selector":
		p := len(before.CognitiveForecasts) == 1 && len(before.CognitiveForecasts[0].NodeIDs) > 0
		return []bool{p, p, p, p, p, p, p}
	case "unused-frame":
		return []bool{false, false, false, false, false, false, false}
	}
	if len(cut.query) > 0 {
		involved := false
		for _, i := range cut.query {
			involved = involved || predicates[i]
		}
		inputChanged := involved && cut.query[0] != 2
		return []bool{false, false, false, inputChanged, false, involved, involved}
	}
	if len(before.Conclusions) != 1 {
		return make([]bool, 7)
	}
	terminal := before.Invocations[before.Conclusions[0]]
	supported := false
	switch cut.name {
	case "thermal-invocation", "fluid-invocation", "lane-0", "lane-1":
		i := 0
		if cut.name == "fluid-invocation" || cut.name == "lane-1" {
			i = 1
		}
		if i < len(terminal.Consumed) {
			used := terminal.Consumed[i]
			if cut.name == "lane-0" || cut.name == "lane-1" {
				supported = len(used.Witnesses) > 0
			} else {
				supported = len(before.Invocations[used.Fact].InvocationWitnesses) > 0
			}
		}
	case "successor":
		supported = slices.ContainsFunc(before.Relationships, func(use NumericalRelationshipUse) bool {
			return use.Status == "bound" && len(use.Witnesses) > 0 && handIDS(use.Output, terminal.Reader)
		})
	}
	return []bool{false, supported, supported, supported, supported, supported, supported}
}

func TestUNCANumericalAttribution(t *testing.T) {
	u := uncaNumericalSetup(t)
	rows := u.rows(t, "development")[:u.design.AttributionCases]
	base, _ := uncaContributionRuns(t, u, rows, uncaTrialCut{name: "base"})
	cuts := []uncaTrialCut{
		{name: "selector"}, {name: "thermal-invocation"}, {name: "fluid-invocation"}, {name: "successor"},
		{name: "lane-0", role: numericalLaneIndex(NumericalLane{3, 0})},
		{name: "lane-1", role: numericalLaneIndex(NumericalLane{3, 1})},
		{name: "thermal-parameters", query: []int{0}}, {name: "fluid-parameters", query: []int{1}},
		{name: "terminal-parameters", query: []int{2}}, {name: "both-source-parameters", query: []int{0, 1}},
		{name: "unused-frame"},
	}

	endpoints := []string{"selection_identity", "numerical_invocation_identity", "consumption_identity",
		"consumed_numbers", "actuation_release", "actuator_value", "physical_residual"}
	scores := make([]uncaAttributionEndpoint, len(endpoints))
	contrasts := make(map[string][]uncaAttributionReadout)
	output := phase3Trace(t, filepath.Join(u.study.p.out, "contribution-contrasts.jsonl"))
	for _, cut := range cuts {
		var runs []NumericalExecution
		var changes int
		if cut.name == "unused-frame" {
			r := uncaLoad(t, u.base)
			s, x := u.fixture(t, r)
			at := r.nowLocked().Add(time.Second)
			for i, row := range rows {
				req := uncaNumericalPacket(s, x, r, phase3CalRow(row), "causal-reservoir", at.Add(time.Duration(i)*time.Millisecond))
				f := req.Frames[0]
				f.Address, f.SampleID = x.Sensors[3], row.ID+"/unused"
				f.Input.Sequence = kCloneNumericalFrames(f.Input.Sequence)
				f.Input.Sequence[3][0] = -.83
				req.Frames = append(req.Frames, f)
				altered, err := r.ExecuteLearnedNumerical(req)
				s1Check(t, err)
				for _, op := range altered.Invocations {
					if op.InputSample == f.SampleID {
						t.Fatal("negative control instrument used")
					}
				}
				runs = append(runs, altered)
				changes++
			}
		} else {
			runs, changes = uncaContributionRuns(t, u, rows, cut)
		}
		if changes == 0 {
			t.Fatalf("intervention %s changed no candidate", cut.name)
		}
		for i, row := range rows {
			measure := phase2Calorimeter(row)
			m := uncaAttribReadout(base[i], measure)
			n := uncaAttribReadout(runs[i], measure)
			contrasts[cut.name] = append(contrasts[cut.name], n)
			var signs []bool
			for _, op := range base[i].Invocations {
				nonzero := op.Read != nil && op.Read.NResolution != nil && slices.ContainsFunc(op.Read.NResolution.Units,
					func(v k.NValue) bool { return math.Abs(v.Contribution) > u.design.Epsilon })
				signs = append(signs, nonzero)
			}
			if len(signs) != 3 {
				t.Fatal("baseline attribution requires the three actual reads")
			}
			// The selected populations are sorted separately from the lane
			// order. Map parameter cuts through actual lane consumption.
			terminal := base[i].Invocations[base[i].Conclusions[0]]
			active := []bool{signs[terminal.Consumed[0].Fact], signs[terminal.Consumed[1].Fact], signs[base[i].Conclusions[0]]}
			forecast := uncaCutPredictions(cut, base[i], active)
			changed := m.changed(n, u.design.Epsilon)
			for j := range scores {
				scores[j].record(forecast[j], changed[j])
			}
			s1Check(t, output.Encode(map[string]any{"case": row.ID, "cut": cut.name, "changed_entries": changes,
				"predicted": forecast, "observed": changed, "before": m, "after": n, "run_after": runs[i]}))
		}
	}
	joint := phase3Trace(t, filepath.Join(u.study.p.out, "joint-values.jsonl"))
	jointCount, changedJoint := 0, 0
	for i, row := range rows {
		p := uncaAttribReadout(base[i], phase2Calorimeter(row)).Action
		a, b, ab := contrasts["thermal-parameters"][i].Action, contrasts["fluid-parameters"][i].Action, contrasts["both-source-parameters"][i].Action
		if !p.Actuated || !a.Actuated || !b.Actuated || !ab.Actuated {
			continue
		}
		jointCount++
		ca, cb, cab := p.Command-a.Command, p.Command-b.Command, p.Command-ab.Command
		interaction := cab - ca - cb
		if math.Abs(interaction) > u.design.Epsilon {
			changedJoint++
		}
		s1Check(t, joint.Encode(map[string]any{"case": row.ID, "individual_thermal": ca, "individual_fluid": cb,
			"collective": cab, "interaction": interaction}))
	}
	report := map[string]any{}
	for i, endpoint := range endpoints {
		report[endpoint] = scores[i].evidence()
	}
	t.Logf("attribution endpoints %v; %d/%d numerical pairs showed interaction", report, changedJoint, jointCount)
	s1Write(t, filepath.Join(u.study.p.out, "attribution.json"), map[string]any{"endpoints": report,
		"cases": len(rows), "interventions": len(cuts), "joint_measurable": jointCount, "joint_interactions": changedJoint})
}

func kCloneNumericalFrames(rows [][]float64) [][]float64 {
	out := make([][]float64, len(rows))
	for i, row := range rows {
		out[i] = slices.Clone(row)
	}
	return out
}

func uncaJSONSize(t testing.TB, obj any) int {
	t.Helper()
	data, err := json.Marshal(obj)
	if err != nil {
		t.Fatal(fmt.Errorf("serialize numerical evidence: %w", err))
	}
	return len(data)
}

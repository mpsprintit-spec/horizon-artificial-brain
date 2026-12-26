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

func phase3Checkpoint(t testing.TB, filename string) string {
	t.Helper()
	dir := os.Getenv("HORIZON_PHASE3_EDUCATION")
	if filename == "" {
		var result struct{ Checkpoint string }
		phase2Read(t, filepath.Join(dir, "education-summary.json"), &result)
		filename = result.Checkpoint
	}
	return filepath.Join(dir, filename)
}

func phase3Cut(r *BrainRuntime, group string, predicate func(*k.ObservationTrace) bool) int {
	n := 0
	for _, p := range r.brain.Patterns.All() {
		if p.Observation == nil || !slices.ContainsFunc(p.Evidence, func(e k.ExperienceEvidence) bool { return e.CausalGroup == group }) {
			continue
		}
		if predicate == nil || predicate(p.Observation) {
			p.Weight, p.Confidence = 0, 0
			n++
		}
	}
	return n
}

type phase3PanelScore struct {
	Total, Correct, Selected, Ports, Transfers, Released, Commands, NumericReads, Costs int
	DelayMS, Missed, Unneeded                                                           int
	Status, Strata, StrataSize                                                          map[string]int
}

func (s *phase3PanelScore) result(group, status string, correct bool) {
	if s.Status == nil {
		s.Status, s.Strata, s.StrataSize = map[string]int{}, map[string]int{}, map[string]int{}
	}
	s.Total++
	s.Status[status]++
	s.StrataSize[group]++
	if correct {
		s.Correct++
		s.Strata[group]++
	}
}

func phase3CountSelected(run NumericalExecution, ports phase2SelectionPorts) int {
	if run.Selection != nil {
		n := run.Selection
		if n.Status != ContinuationComplete || len(n.Steps) != 3 {
			return -1
		}
		first, second := n.Steps[0].Forecast.NodeIDs, n.Steps[1].Forecast.NodeIDs
		value := 0
		switch {
		case handIDS(first, ports.Query[0]):
			value |= 1
		case !handIDS(first, ports.SkipT):
			return -1
		}
		switch {
		case handIDS(second, ports.Query[1]):
			value |= 2
		case !handIDS(second, ports.SkipF):
			return -1
		}
		if !handIDS(n.Steps[2].Forecast.NodeIDs, ports.Stop) {
			return -1
		}
		return value
	}
	if len(run.CognitiveForecasts) == 1 {
		return phase2ChoiceMask(ports, &k.PredictionAssessment{
			NodeIDs: run.CognitiveForecasts[0].NodeIDs, Confidence: run.CognitiveForecasts[0].Confidence})
	}
	if len(run.CognitiveForecasts) == 3 {
		steps := make([]ContinuationStep, 3)
		for i, p := range run.CognitiveForecasts {
			steps[i].Forecast = p
		}
		return phase3CountSelected(NumericalExecution{Selection: &ContinuationReadout{Status: ContinuationComplete, Steps: steps}}, ports)
	}
	return -1
}

func phase3Use(row phase2SelectionRow, s phase3Study, run NumericalExecution) (mask, good, reads int) {
	want := [2]float64{heatActual(row.Heat)[0], phase2FluidActual(row.Fluid, row.Stroke, row.Dwell)[0]}
	for _, op := range run.Invocations {
		if op.Derived || op.Read == nil {
			continue
		}
		for i, query := range s.p2.Query {
			if handIDS(op.Reader, query) {
				reads++
				mask |= 1 << i
				if phase2ScalarCorrect(*op.Read, want[i], s.d.Tolerance) {
					good |= 1 << i
				}
			}
		}
	}
	return mask, good, reads
}

func phase3VerifyTransfer(req NumericalExecutionRequest, run NumericalExecution, reader []k.NodeID, sources [2][]k.NodeID) bool {
	for _, op := range run.Invocations {
		if !op.Derived || !handIDS(op.Reader, reader) || len(op.Consumed) != len(sources) ||
			op.Input == nil || op.Read == nil || op.Fact == nil || len(op.Fact.Parents) != len(sources) {
			continue
		}
		match := true
		for i, c := range op.Consumed {
			parent := run.Invocations[c.Fact].Fact
			lane := c.Lane
			match = match && c.Fact == op.Fact.Parents[i] && len(c.Witnesses) > 0 && parent != nil && parent.Accepted &&
				handIDS(parent.Reader, sources[i]) && parent.SourceSampleID == req.Frames[i].SampleID &&
				parent.Revision == run.FinalRevision && parent.ObservationID == req.ObservationID && parent.ContextID == req.ContextID &&
				parent.ObservedAt.Equal(req.ObservedAt) && parent.ProducedAt.Equal(req.At) &&
				parent.Value == c.Value && parent.AbsError == c.AbsError && c.Value == op.Input.Sequence[lane.Frame][lane.Coordinate] &&
				c.AbsError == op.Input.MeasurementError[lane.Frame][lane.Coordinate]
		}
		return match
	}
	return false
}

func phase3ExplicitInput(s phase3Study, row phase2CoupledRow, at time.Time, inter phase2Intermediate) k.CompositionInput {
	frame, action, context := phase2CoupledSensors(row, at, false, inter.Values)
	frame.MeasurementError = inter.Uncertainty[:]
	return numericalTransitionInput(phase2CoupledDomain(s.d, false), 0, frame, action, context, &s.d.CoupledRead)
}

func phase3Explicit(t testing.TB, s phase3Study, r *BrainRuntime, row phase2CoupledRow, at time.Time,
	inter phase2Intermediate) k.CompositionReadout {
	t.Helper()
	if !inter.Released {
		return k.CompositionReadout{Status: "intermediate-unreleased"}
	}
	in := phase3ExplicitInput(s, row, at, inter)
	out, err := r.ReadComposition(in, at)
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func phase3ExplicitSources(t testing.TB, s phase3Study, r *BrainRuntime, row phase2CoupledRow, at time.Time) phase2Intermediate {
	t.Helper()
	out := phase2Intermediate{Released: true}
	a := heatRequest(s.h, heatCase{ID: row.ID, Start: row.Heat, Meter: row.Fluid.Meter}, at, 1)
	b := phase2FluidRequest(s.d, row.Fluid, at, 1)
	ports := []*k.CompositionReadout{&out.Thermal, &out.Hydraulic}
	for i, req := range []NumericalImaginationRequest{a, b} {
		in := numericalTransitionInput(req.Domain, 0, req.Start, req.Actions[0], req.Context, &req.Tolerances[0])
		read, err := r.ReadComposition(in, at)
		if err != nil {
			t.Fatal(err)
		}
		*ports[i] = read
		if !read.Accepted || read.NResolution == nil || read.NResolution.EstimatedAbsError == nil {
			out.Released = false
		} else {
			out.Values[i], out.Uncertainty[i] = read.NResolution.Value, *read.NResolution.EstimatedAbsError
		}
	}
	return out
}

func phase3Intermediate(x phase3Fixture, run NumericalExecution) phase2Intermediate {
	out := phase2Intermediate{}
	seen := 0
	for _, op := range run.Invocations {
		if op.Fact == nil || !op.Fact.Accepted {
			continue
		}
		for i, q := range x.Readers[:2] {
			if handIDS(op.Reader, q) {
				out.Values[i], out.Uncertainty[i] = op.Fact.Value, op.Fact.AbsError
				seen |= 1 << i
				if i == 0 {
					out.Thermal = *op.Read
				} else {
					out.Hydraulic = *op.Read
				}
			}
		}
	}
	out.Released = seen == 3
	return out
}

type phase3Consequence struct {
	Command, Initial, Applied, Residual float64
	Actuated                            bool
}

func phase3Apply(out *k.CompositionReadout, calor phase2Calorimetry) phase3Consequence {
	// A virtual compensator subtracts the reported command from an actual
	// calorimetric load. This is environmental actuation and measurement.
	actual := phase3Consequence{Initial: calor.Reported, Residual: calor.Reported}
	if out != nil && out.Accepted && out.NResolution != nil {
		// Instrument command is in normalized energy units.
		actual.Command = out.NResolution.Value
		actual.Applied = math.Max(-1, math.Min(1, actual.Command))
		actual.Residual = actual.Initial - actual.Applied
		actual.Actuated = true
	}
	return actual
}

func phase3Trace(t *testing.T, path string) *json.Encoder {
	t.Helper()
	f, err := os.Create(path)
	s1Check(t, err)
	t.Cleanup(func() { s1Check(t, f.Close()) })
	return json.NewEncoder(f)
}

func phase3CompositionArm(t *testing.T, s phase3Study, rows []phase2CoupledRow, arm string,
	checkpoint, panel string, at time.Time) phase3PanelScore {
	t.Helper()
	r := l1Load(t, checkpoint)
	x := phase3SetupFixture(t, r, s, false)
	if arm == "single-educated" {
		s.p2.Cue = r.brain.GroundedNumericalRelation(phase3FixtureVector(6))
	}
	var cuts int
	switch arm {
	case "D":
		cuts = phase3Cut(r, phase3Invoke, func(tr *k.ObservationTrace) bool {
			return len(tr.Context) == 1 && handIDS(tr.Context[0], x.Readers[1])
		})
	case "E":
		cuts = phase3Cut(r, phase3Lane, nil)
	case "F":
		cuts = phase2Ablate(t, r, numericalTransitionQuery(s.h.domain(), 0))
	case "G":
		cuts = phase2Ablate(t, r, numericalTransitionQuery(s.d.fluid(), 0))
	case "H":
		cuts = phase2Ablate(t, r, numericalTransitionQuery(phase2CoupledDomain(s.d, false), 0))
	case "cut-selector":
		cuts = phase2DisableRelevance(r)
	case "cut-recipient":
		cuts = phase3Cut(r, phase3Next, func(tr *k.ObservationTrace) bool {
			return handIDS(tr.Stimulus[len(tr.Stimulus)-1], x.Readers[2])
		})
	}
	if slices.Contains([]string{"D", "E", "F", "G", "H", "cut-selector", "cut-recipient"}, arm) && cuts == 0 {
		t.Fatal("causal intervention changed no native reference", arm)
	}
	trace := phase3Trace(t, filepath.Join(s.p.out, "composition-"+panel+"-"+arm+".jsonl"))
	stats := phase3PanelScore{}
	for i, row := range rows {
		var run *NumericalExecution
		var explicit *phase2Intermediate
		var read *k.CompositionReadout
		req := phase3Packet(s, x, r, phase3CalRow(row), at)
		switch arm {
		case "A", "swap", "mask-thermal", "mask-fluid":
			selection, err := r.ReadLearnedContinuation(req.Seed, 3, at)
			s1Check(t, err)
			if phase3CountSelected(NumericalExecution{Selection: &selection}, s.p2) == 3 {
				stats.Selected++
				stats.NumericReads += 2
				probe := row
				switch arm {
				case "swap":
					probe = rows[(i+len(rows)/2)%len(rows)]
				case "mask-thermal":
					probe.Heat = [2]float64{}
				case "mask-fluid":
					probe.Fluid.Start = [2]float64{}
				}
				inter := phase3ExplicitSources(t, s, r, probe, at)
				explicit = &inter
				if inter.Released {
					stats.Ports++
					stats.NumericReads++
				}
				v := phase3Explicit(t, s, r, row, at, inter)
				read = &v
			}
		default:
			req.SelectedReadsOnly = arm == "B"
			if arm == "single-educated" {
				req.Selection = NumericalSingleCycle
				req.Steps = 1
			}
			result, err := r.ExecuteLearnedNumerical(req)
			s1Check(t, err)
			run = &result
			stats.NumericReads += result.NumericalReads
			if phase3CountSelected(result, s.p2) == 3 {
				stats.Selected++
			}
			first := phase3Intermediate(x, result)
			if first.Released {
				stats.Ports++
			}
			if arm == "B" {
				if first.Released {
					stats.NumericReads++
				}
				explicit = &first
				v := phase3Explicit(t, s, r, row, at, first)
				read = &v
			} else {
				read = phase3Conclusion(result, x.Readers[2])
				if phase3VerifyTransfer(req, result, x.Readers[2], s.p2.Query) {
					stats.Transfers++
				}
			}
		}
		calor := phase2Calorimeter(row)
		effect := phase3Apply(read, calor)
		status := "no-conclusion"
		if run != nil {
			status = run.Status
		}
		if read != nil {
			status = read.Status
		}
		if effect.Actuated {
			stats.Commands++
			stats.Released++
		}
		correct := read != nil && phase2ScalarCorrect(*read, calor.Reported, s.d.CoupledScore) &&
			effect.Actuated && math.Abs(effect.Residual) <= s.d.CoupledScore
		stats.result(row.Group, status, correct)
		s1Check(t, trace.Encode(map[string]any{"case": row, "run": run, "explicit": explicit, "read": read,
			"consequence": effect, "physical": calor, "correct": correct, "cut": cuts}))
	}
	t.Logf("composition %s %s = %d/%d, released %d, ports %d, verified transfer %d (%v)", panel, arm,
		stats.Correct, stats.Total, stats.Released, stats.Ports, stats.Transfers, stats.Status)
	return stats
}

func phase3SelectionPanel(t *testing.T, s phase3Study, path, label string, mode NumericalSelectionMode, rows []phase2SelectionRow, at time.Time) phase3PanelScore {
	t.Helper()
	r := l1Load(t, path)
	x := phase3SetupFixture(t, r, s, false)
	if label == "single-educated" {
		s.p2.Cue = r.brain.GroundedNumericalRelation(phase3FixtureVector(6))
	}
	trace := phase3Trace(t, filepath.Join(s.p.out, "use-"+label+".jsonl"))
	stats := phase3PanelScore{}
	for _, row := range rows {
		req := phase3Packet(s, x, r, row, at)
		req.Selection = mode
		if mode == NumericalSingleCycle {
			req.Steps = 1
		}
		run, err := r.ExecuteLearnedNumerical(req)
		s1Check(t, err)
		got, want := phase3CountSelected(run, s.p2), phase2Need(row)
		mask, good, reads := phase3Use(row, s, run)
		stats.NumericReads += run.NumericalReads
		if got == want {
			stats.Selected++
		}
		if mask == want && good == want {
			stats.Ports++
		}
		stats.Costs += phase2Cost(mask, want)
		stats.DelayMS += 20 * reads
		if want&^mask != 0 {
			stats.Missed++
		}
		if mask&^want != 0 {
			stats.Unneeded++
		}
		correct := got == want && mask == want && good == want && run.Status == "complete"
		stats.result(row.Group, run.Status, correct)
		s1Check(t, trace.Encode(map[string]any{"case": row, "requirement": want, "selected": got, "executed": mask,
			"qualified": good, "observed_inspection_delay_ms": 20 * reads, "cost": phase2Cost(mask, want), "correct": correct, "run": run}))
	}
	t.Logf("use %s selected=%d read=%d end-to-end=%d/%d unneeded=%d missed=%d status=%v",
		label, stats.Selected, stats.Ports, stats.Correct, stats.Total, stats.Unneeded, stats.Missed, stats.Status)
	return stats
}

func phase3StructuralPanel(t *testing.T, s phase3Study, path string, at time.Time) map[string]phase3PanelScore {
	t.Helper()
	var held []handFrame
	phase2Read(t, filepath.Join(s.protocol, "structural-held.json"), &held)
	result := map[string]phase3PanelScore{}
	for _, name := range []string{"native", "cut-lane"} {
		r := l1Load(t, path)
		x := phase3SetupFixture(t, r, s, false)
		if name == "cut-lane" {
			if phase3Cut(r, phase3Lane, func(tr *k.ObservationTrace) bool {
				return len(tr.Context) == 1 && handIDS(tr.Context[0], x.Readers[4])
			}) == 0 {
				t.Fatal("missing learned legacy binding")
			}
		}
		trace := phase3Trace(t, filepath.Join(s.p.out, "structural-"+name+".jsonl"))
		var count phase3PanelScore
		for i, row := range held {
			req := phase3StructuralPacket(x, r, row, fmt.Sprintf("legacy-%03d", i), at)
			run, err := r.ExecuteLearnedNumerical(req)
			s1Check(t, err)
			read := phase3Conclusion(run, x.Readers[4])
			after := row
			after[0] = longTruth(7, row)
			expected := longTruth(3, after)
			correct := read != nil && phase2ScalarCorrect(*read, expected, .09) && run.ConsumedFacts == 1 && run.NumericalReads == 2
			if run.ConsumedFacts == 1 {
				count.Transfers++
			}
			count.NumericReads += run.NumericalReads
			count.result("legacy-level-after-affine", run.Status, correct)
			s1Check(t, trace.Encode(map[string]any{"input": row, "expected": expected, "correct": correct, "run": run}))
		}
		result[name] = count
		t.Logf("structural %s = %d/%d (%v)", name, count.Correct, count.Total, count.Status)
	}
	return result
}

func phase3Unavailable(t *testing.T, s phase3Study, path string, row phase2CoupledRow, at time.Time) map[string]string {
	t.Helper()
	trace := phase3Trace(t, filepath.Join(s.p.out, "unavailable.jsonl"))
	result := map[string]string{}
	for _, name := range []string{"missing-frame", "old-observation", "stale-request", "refused-precision", "cross-context",
		"cross-revision", "donor-observation", "missing-recipient", "unlearned-recipient", "unproductive-cycle", "missing-source-binding"} {
		r := l1Load(t, path)
		x := phase3SetupFixture(t, r, s, false)
		req := phase3Packet(s, x, r, phase3CalRow(row), at)
		switch name {
		case "missing-frame":
			req.Frames = slices.Delete(req.Frames, 1, 2)
		case "old-observation":
			req.Frames[0].Input.Scene.ObservedAt = at.Add(-time.Second)
		case "stale-request":
			req.Revision--
		case "refused-precision":
			seq := req.Frames[0].Input.Sequence
			errs := make([][]float64, len(seq))
			for i := range errs {
				errs[i] = []float64{.35, .35, .35, .35, .35, .35}
			}
			req.Frames[0].Input.MeasurementError = errs
		case "cross-context":
			req.Frames[0].ContextID = "other-context"
		case "cross-revision":
			req.Frames[0].Revision--
		case "donor-observation":
			req.Frames[0].ObservationID = "unrelated-donor"
		case "missing-recipient", "unlearned-recipient", "unproductive-cycle":
			phase3Cut(r, phase3Next, func(tr *k.ObservationTrace) bool {
				return len(tr.Context) == 1 && handIDS(tr.Context[0], numericalPopulationUnion(x.Readers[0], x.Readers[1]))
			})
			if name != "missing-recipient" {
				demo := phase3Demos(r, x, s.p2.Stop)[5]
				demo.To = x.Sensors[2]
				if name == "unproductive-cycle" {
					demo.To = x.Readers[0]
				}
				for i := 0; i < 4; i++ {
					phase3Teach(t, r, demo, i, "negative-"+name, at.Add(-time.Second))
				}
				req = phase3Packet(s, x, r, phase3CalRow(row), at)
			}
		case "missing-source-binding":
			phase3Cut(r, phase3Lane, nil)
		}
		run, err := r.ExecuteLearnedNumerical(req)
		s1Check(t, err)
		if len(run.Conclusions) != 0 || run.Status == "complete" {
			t.Fatalf("unauthorized conclusion on %s: %s %v", name, run.Status, run.Conclusions)
		}
		result[name] = run.Status
		s1Check(t, trace.Encode(map[string]any{"condition": name, "run": run}))
	}
	return result
}

func phase3StateSize(t *testing.T, path string) map[string]int64 {
	t.Helper()
	r := l1Load(t, path)
	count := int64(0)
	for _, n := range r.brain.Registry.Nodes() {
		count += int64(len(n.OutboundAll()))
	}
	stat, err := os.Stat(path)
	s1Check(t, err)
	return map[string]int64{"revision": int64(r.seq), "units": int64(len(r.brain.Registry.Nodes())),
		"synapses": count, "patterns": int64(len(r.brain.Patterns.All())),
		"heads":    int64(len(r.brain.BrainState.NResolution.Heads)),
		"features": int64(len(r.brain.BrainState.NResolution.Features)), "checkpoint_bytes": stat.Size()}
}

func phase3PairPanel(t *testing.T, s phase3Study, x phase3Fixture, r *BrainRuntime, rows []phase2SelectionRow, at time.Time) map[string]int {
	t.Helper()
	result := map[string]int{}
	trace := phase3Trace(t, filepath.Join(s.p.out, "positive-contrasts.jsonl"))
	for _, g := range []string{"goal", "order", "meter", "context", "relevant-temperature", "relevant-volume"} {
		for _, row := range rows {
			if row.Group != "goal" {
				continue
			}
			a, b := row, row
			b.ID = row.ID + "-" + g
			switch g {
			case "goal":
				b.Goal[0], b.Goal[1] = -b.Goal[0], -b.Goal[1]
			case "order":
				b.Group = "order"
			case "meter":
				b.Meter = -b.Meter
			case "context":
				b.History = -b.History
			case "relevant-temperature":
				b.Heat[0] = -b.Heat[0]
			case "relevant-volume":
				b.Fluid[0] = -b.Fluid[0]
			}
			ra, err := r.ExecuteLearnedNumerical(phase3Packet(s, x, r, a, at))
			s1Check(t, err)
			rb, err := r.ExecuteLearnedNumerical(phase3Packet(s, x, r, b, at))
			s1Check(t, err)
			am, ag, _ := phase3Use(a, s, ra)
			bm, bg, _ := phase3Use(b, s, rb)
			ok := am == phase2Need(a) && bm == phase2Need(b) && am == ag && bm == bg &&
				phase3CountSelected(ra, s.p2) == am && phase3CountSelected(rb, s.p2) == bm
			if ok {
				result[g]++
			}
			s1Check(t, trace.Encode(map[string]any{"group": g, "before": a, "after": b, "used_before": am, "used_after": bm, "correct": ok, "runs": []NumericalExecution{ra, rb}}))
		}
	}
	return result
}

func TestHorizonPhase3Panel(t *testing.T) {
	s := phase3StudyAt(t)
	learned := phase3Checkpoint(t, "")
	r := l1Load(t, learned)
	x := phase3SetupFixture(t, r, s, false)
	at := r.nowLocked().Add(time.Minute)
	var selection, historicalSelection []phase2SelectionRow
	var composition, historicalComposition []phase2CoupledRow
	phase2Read(t, filepath.Join(s.protocol, "selection-held.json"), &selection)
	phase2Read(t, filepath.Join(s.protocol, "composition-held.json"), &composition)
	phase2Read(t, filepath.Join(os.Getenv("HORIZON_PHASE2_SELECTION_PROTOCOL"), "selection-held.json"), &historicalSelection)
	phase2Read(t, filepath.Join(s.p.protocol, "coupled-held.json"), &historicalComposition)
	report := map[string]any{"base": phase3StateSize(t, s.base), "candidate": phase3StateSize(t, learned)}
	arms := map[string]phase3PanelScore{}
	for _, arm := range []string{"A", "B", "C", "D", "E", "F", "G", "H", "cut-selector", "cut-recipient", "swap", "mask-thermal", "mask-fluid", "swapped-education"} {
		checkpoint := learned
		if arm == "A" {
			checkpoint = s.base
		}
		if arm == "swapped-education" {
			checkpoint = phase3Checkpoint(t, "swapped.json")
		}
		arms[arm] = phase3CompositionArm(t, s, composition, arm, checkpoint, "new", at)
	}
	historical := map[string]phase3PanelScore{}
	for _, arm := range []string{"A", "C", "F", "G", "H", "swap", "mask-thermal", "mask-fluid"} {
		checkpoint := learned
		if arm == "A" {
			checkpoint = s.base
		}
		historical[arm] = phase3CompositionArm(t, s, historicalComposition, arm, checkpoint, "historical", at)
	}
	report["new_arms"], report["historical_arms"] = arms, historical
	uses := map[string]phase3PanelScore{}
	for _, mode := range []struct {
		label string
		value NumericalSelectionMode
	}{
		{"l1", NumericalContinuation}, {"one-cycle", NumericalSingleCycle},
		{"cycle-and-continuation", NumericalCycleAndContinuation}, {"several-cycles", NumericalSequentialCycles}} {
		uses[mode.label] = phase3SelectionPanel(t, s, learned, mode.label, mode.value, selection, at)
	}
	uses["historical"] = phase3SelectionPanel(t, s, learned, "historical", NumericalContinuation, historicalSelection, at)
	report["use"], report["structural"] = uses, phase3StructuralPanel(t, s, learned, at)
	report["fail_closed"] = phase3Unavailable(t, s, learned, composition[0], at)
	report["paired"] = phase3PairPanel(t, s, x, r, selection, at)

	// The delay advances the same native Brain clock and introduces one
	// unrelated observation through the established Phase II port.
	delayedAt := at.Add(24 * time.Hour)
	delayFile := filepath.Join(s.p.out, "cumulative-delayed.json")
	phase2Advance(t, r, s.p.ports, "phase3-24h-disjoint-observation", delayedAt)
	heatCheckpoint(t, r, delayFile, delayedAt)
	after := l1Load(t, delayFile)
	beforeDir := s.p.out
	original := s
	original.p.out = filepath.Join(beforeDir, "retention-immediate")
	delayed := s
	delayed.p.out = filepath.Join(beforeDir, "retention-delay")
	s1Check(t, os.MkdirAll(original.p.out, 0700))
	s1Check(t, os.MkdirAll(delayed.p.out, 0700))
	report["retention_immediate"] = original.historicalCalibration(t, l1Load(t, learned))
	report["retention_delayed"] = delayed.historicalCalibration(t, after)
	report["delayed_use"] = phase3SelectionPanel(t, s, delayFile, "delayed", NumericalContinuation, historicalSelection, delayedAt.Add(time.Second))
	report["delayed_composition"] = phase3CompositionArm(t, s, historicalComposition, "C", delayFile, "delayed", delayedAt.Add(time.Second))
	report["delay_elapsed_hours"] = 24
	report["delayed_revision"] = after.LastSequence()
	s1Write(t, filepath.Join(s.p.out, "summary.json"), report)
}

func TestHorizonPhase3Replay(t *testing.T) {
	s := phase3StudyAt(t)
	cp := phase3Checkpoint(t, "")
	after := l1Load(t, cp)
	fromWAL := l1Load(t, s.base)
	first := fromWAL.LastSequence() + 1
	wal := filepath.Join(os.Getenv("HORIZON_PHASE3_EDUCATION"), "education-factual.wal")
	events, err := readEventSegment(wal, first)
	s1Check(t, err)
	events = slices.DeleteFunc(events, func(e LoggedEvent) bool { return e.Sequence > after.LastSequence() })
	s1Check(t, replayEventLogFromSequence(fromWAL, events, first))
	a, err := after.brain.CanonicalJSON()
	s1Check(t, err)
	b, err := fromWAL.brain.CanonicalJSON()
	s1Check(t, err)
	if k.NativeDigest(a) != k.NativeDigest(b) {
		t.Fatal("checkpoint and WAL restore disagree")
	}
	var held []phase2CoupledRow
	phase2Read(t, filepath.Join(s.protocol, "composition-held.json"), &held)
	at := after.nowLocked().Add(time.Second)
	var evidence []map[string]any
	for _, row := range held {
		out1, err := after.ExecuteLearnedNumerical(phase3Packet(s, phase3SetupFixture(t, after, s, false), after, phase3CalRow(row), at))
		s1Check(t, err)
		out2, err := fromWAL.ExecuteLearnedNumerical(phase3Packet(s, phase3SetupFixture(t, fromWAL, s, false), fromWAL, phase3CalRow(row), at))
		s1Check(t, err)
		for _, out := range []*NumericalExecution{&out1, &out2} {
			out.SelectionCostNS, out.InvocationCostNS, out.TransferCostNS, out.ElapsedNS = 0, 0, 0, 0
		}
		if k.NativeDigest(out1) != k.NativeDigest(out2) {
			t.Fatal("native result replay differs", row.ID)
		}
		evidence = append(evidence, map[string]any{"case": row.ID, "digest": k.NativeDigest(out1), "status": out1.Status})
	}
	t.Logf("native WAL %d events and checkpoint agree on %d full traces", len(events), len(evidence))
	s1Write(t, filepath.Join(s.p.out, "replay.json"), map[string]any{"events": len(events), "brain_digest": k.NativeDigest(a), "traces": evidence})
}

func BenchmarkHorizonPhase3(b *testing.B) {
	s := phase3StudyAt(b)
	var pairs []phase2CoupledRow
	phase2Read(b, filepath.Join(s.p.protocol, "coupled-held.json"), &pairs)
	for _, mode := range []string{"explicit", "native", "native-selected"} {
		b.Run(mode, func(b *testing.B) {
			path := phase3Checkpoint(b, "")
			if mode == "explicit" {
				path = s.base
			}
			r := NewBrainRuntime(k.NewBrain())
			if err := r.RestoreCheckpoint(path); err != nil {
				b.Fatal(err)
			}
			x := phase3SetupFixture(b, r, s, false)
			at := r.nowLocked().Add(time.Minute)
			row := pairs[0]
			req := phase3Packet(s, x, r, phase3CalRow(row), at)
			req.SelectedReadsOnly = mode == "native-selected"
			b.ReportAllocs()
			b.ResetTimer()
			var selectNS, invokeNS, transferNS, readCount, factCount, micro uint64
			for i := 0; i < b.N; i++ {
				if mode == "explicit" {
					counter := r.activation.Microsteps()
					start := time.Now()
					selected, err := r.ReadLearnedContinuation(req.Seed, 3, at)
					selectNS += uint64(time.Since(start).Nanoseconds())
					if err != nil || selected.Status != ContinuationComplete {
						b.Fatal("explicit selection", err)
					}
					micro += r.activation.Microsteps() - counter
					start = time.Now()
					inter := phase3ExplicitSources(b, s, r, row, at)
					invokeNS += uint64(time.Since(start).Nanoseconds())
					start = time.Now()
					in := phase3ExplicitInput(s, row, at, inter)
					transferNS += uint64(time.Since(start).Nanoseconds())
					start = time.Now()
					out, err := r.ReadComposition(in, at)
					if err != nil {
						b.Fatal(err)
					}
					invokeNS += uint64(time.Since(start).Nanoseconds())
					if !out.Accepted || !inter.Released {
						b.Fatal("explicit baseline declined equivalent case")
					}
					readCount += 3
					factCount += 2
					continue
				}
				out, err := r.ExecuteLearnedNumerical(req)
				if err != nil || out.Status != "complete" {
					b.Fatal("native benchmark", out.Status, err)
				}
				if mode == "native" && phase3Conclusion(out, x.Readers[2]) == nil {
					b.Fatal("no equivalent native conclusion")
				}
				selectNS += uint64(out.SelectionCostNS)
				invokeNS += uint64(out.InvocationCostNS)
				transferNS += uint64(out.TransferCostNS)
				readCount += uint64(out.NumericalReads)
				factCount += uint64(out.ConsumedFacts)
				micro += out.Microsteps
			}
			b.StopTimer()
			n := float64(b.N)
			b.ReportMetric(float64(selectNS)/n, "selection-ns/op")
			b.ReportMetric(float64(invokeNS)/n, "invoke-ns/op")
			b.ReportMetric(float64(transferNS)/n, "transfer-ns/op")
			b.ReportMetric(float64(readCount)/n, "V6-reads/op")
			b.ReportMetric(float64(factCount)/n, "values-used/op")
			b.ReportMetric(float64(micro)/n, "microsteps/op")
		})
	}
}

func phase3SingleExample(index int, development bool) phase2SelectionRow {
	signed := func(bit int, magnitude float64) float64 {
		if (index>>bit)&1 == 0 {
			return -magnitude
		}
		return magnitude
	}
	h, v, g := .36, .43, .40
	if development {
		h, v, g = .317, .477, .369
	}
	return phase2SelectionRow{ID: fmt.Sprintf("single-development-%03d", index), Group: "single-development",
		Heat: [2]float64{signed(0, h), .18}, Fluid: [2]float64{signed(1, v), .221},
		Goal: [2]float64{signed(2, g), signed(3, g)}, Meter: -.418, History: -1, Stroke: .136, Dwell: .319}
}

func TestHorizonPhase3SingleCycle(t *testing.T) {
	s := phase3StudyAt(t)
	base := phase3Checkpoint(t, "")
	r := l1Load(t, base)
	walPath := filepath.Join(s.p.out, "single-education.wal")
	wal, err := OpenEventLog(walPath)
	s1Check(t, err)
	t.Cleanup(func() { s1Check(t, wal.Close()) })
	r.SetEventLog(wal)
	symbol, err := r.GroundVectorAt(phase3FixtureVector(6), phase3At.Add(2*time.Minute))
	s1Check(t, err)
	s.p2.Cue = symbol.Population
	stamp := phase3At.Add(3 * time.Minute)
	seen := 0
	var stages []map[string]any
	var curriculum []phase3Demo
	best := 0
	// Separate numeric cue for this parallel-selection study. Education
	// presents physically measured sign/goal combinations on the old L1
	// contract. It sees no held rows or final numerical answer.
	for _, n := range []int{0, 8, 16, 25, 50} {
		for i := seen; i < n; i++ {
			row := phase3SingleExample(i%16, false)
			sense := phase2Sense(row, s.p2)
			demo := phase3Demo{From: s.p2.Cue, To: s.p2.Option[phase2Need(row)],
				Context: phase2Join(sense[:4]...), Group: "phase3-joint-selection"}
			curriculum = append(curriculum, demo)
			phase3Teach(t, r, demo, i, "joint", stamp.Add(time.Duration(i)*time.Second))
		}
		checkpoint := filepath.Join(s.p.out, fmt.Sprintf("single-%03d.json", n))
		at := stamp.Add(time.Duration(n+1) * time.Second)
		r.SetEventLog(nil)
		heatCheckpoint(t, r, checkpoint, at)
		r.SetEventLog(wal)
		var development []phase2SelectionRow
		for i := 0; i < 16; i++ {
			development = append(development, phase3SingleExample(i, true))
		}
		p := phase3SelectionPanel(t, s, checkpoint, fmt.Sprintf("single-dev-%03d", n), NumericalSingleCycle, development, at)
		stages = append(stages, map[string]any{"experiences": n, "result": p})
		seen = n
		if p.Correct >= 13 {
			best = n
			break
		}
	}
	var held, historical []phase2SelectionRow
	var compound []phase2CoupledRow
	phase2Read(t, filepath.Join(s.protocol, "selection-held.json"), &held)
	phase2Read(t, filepath.Join(os.Getenv("HORIZON_PHASE2_SELECTION_PROTOCOL"), "selection-held.json"), &historical)
	phase2Read(t, filepath.Join(s.protocol, "composition-held.json"), &compound)
	checkpoint := filepath.Join(s.p.out, fmt.Sprintf("single-%03d.json", seen))
	at := stamp.Add(time.Duration(seen+1) * time.Second)
	final := phase3SelectionPanel(t, s, checkpoint, "single-educated", NumericalSingleCycle, held, at)
	joined := phase3CompositionArm(t, s, compound, "single-educated", checkpoint, "new", at)
	s1Write(t, filepath.Join(s.p.out, "single-curriculum.json"), curriculum)
	replay := phase2Replay(t, base, checkpoint, walPath)
	phase2Read(t, os.Getenv("HORIZON_PHASE2_SELECTION_PORTS"), &s.p2)
	retained := phase3SelectionPanel(t, s, checkpoint, "historical", NumericalContinuation, historical, at)
	s1Write(t, filepath.Join(s.p.out, "single-summary.json"), map[string]any{
		"stages": stages, "first_qualified": best, "evaluated_checkpoint": filepath.Base(checkpoint),
		"held": final, "historical_l1": retained, "composition": joined, "replay": replay,
		"scope": "one CognitiveProcess for selection followed by native associative execution, selection needs no additional continuation steps"})
}

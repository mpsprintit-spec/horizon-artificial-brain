//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"math"
	"math/bits"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

var phase2SelectionAt = phase2EvaluationAt.Add(8 * time.Minute)

type phase2SelectionRow struct {
	ID      string
	Group   string
	Heat    [2]float64
	Fluid   [2]float64
	Goal    [2]float64
	Meter   float64
	Stroke  float64
	Dwell   float64
	History int
}

func phase2Need(row phase2SelectionRow) int {
	mask := 0
	if math.Abs(row.Heat[0]-row.Goal[0]) > .34 {
		mask |= 1
	}
	if math.Abs(row.Fluid[0]-row.Goal[1]) > .34 {
		mask |= 2
	}
	return mask
}

func phase2Join(frames ...[]k.NodeID) []k.NodeID {
	var out []k.NodeID
	for _, frame := range frames {
		out = append(out, frame...)
	}
	slices.Sort(out)
	return slices.Compact(out)
}

type phase2SelectionPorts struct {
	Sensor                        [6][2][]k.NodeID
	Cue, None, SkipT, SkipF, Stop []k.NodeID
	Query                         [2][]k.NodeID
	Option                        [4][]k.NodeID
}

func phase2GroundSelection(t *testing.T, r *BrainRuntime, d phase2Design, hd heatDesign, at time.Time) phase2SelectionPorts {
	t.Helper()
	var ports phase2SelectionPorts
	coordinate := 72
	ground := func() []k.NodeID {
		vector := make([]float64, 96)
		vector[coordinate] = 1
		coordinate++
		p, err := r.GroundVectorAt(k.NewNeuralVector(vector), at)
		s1Check(t, err)
		return p.Population
	}
	for i := range ports.Sensor {
		for j := range ports.Sensor[i] {
			ports.Sensor[i][j] = ground()
		}
	}
	ports.Cue, ports.None, ports.SkipT, ports.SkipF, ports.Stop = ground(), ground(), ground(), ground(), ground()
	for i, domain := range []NumericalDomain{hd.domain(), d.fluid()} {
		ports.Query[i] = r.brain.DirectHandoffQuery(numericalTransitionQuery(domain, 0))
		if len(ports.Query[i]) != 4 {
			t.Fatal("missing learned physical port", domain.ID)
		}
	}
	ports.Option = [4][]k.NodeID{ports.None, ports.Query[0], ports.Query[1], phase2Join(ports.Query[0], ports.Query[1])}
	return ports
}

func phase2Sense(row phase2SelectionRow, ports phase2SelectionPorts) [6][]k.NodeID {
	var out [6][]k.NodeID
	for i, v := range []float64{row.Heat[0], row.Fluid[0], row.Goal[0], row.Goal[1], row.Meter, float64(row.History)} {
		index := 0
		if v >= 0 {
			index = 1
		}
		out[i] = ports.Sensor[i][index]
	}
	return out
}

func phase2RouteLesson(t *testing.T, r *BrainRuntime, from, to, condition []k.NodeID, id string, at time.Time) {
	t.Helper()
	exp := learning.Experience{NeuralSequence: [][]k.NodeID{from, to},
		Weight: .9, Confidence: .95, Reliability: 1, Timestamp: at,
		ExperienceID: id, EpisodeID: id, IndependenceGroup: id,
		Source: "calibrated-inspection-demonstration", CausalGroup: "phase2-use-relevance"}
	if len(condition) != 0 {
		exp.NeuralContext = [][]k.NodeID{condition}
	}
	_, err := r.LearnExperience(exp, at)
	s1Check(t, err)
}

func phase2TeachSelection(t *testing.T, r *BrainRuntime, d phase2Design, hd heatDesign, rows []phase2SelectionRow,
	ports phase2SelectionPorts, arm string) []map[string]any {
	t.Helper()
	if arm == "local" {
		// ReadLearnedContinuation realizes its internal populations through
		// the pre-existing spelling protocol. Only node IDs reach the ports.
		for i, pair := range []struct {
			pop []k.NodeID
			io  string
		}{{ports.Query[0], "A"}, {ports.SkipT, "a"}, {ports.Query[1], "B"}, {ports.SkipF, "b"}, {ports.Stop, ""}} {
			exp, err := k.NewSpellingExposure(pair.pop, pair.io, .9, .95)
			s1Check(t, err)
			_, err = r.LearnSpelling(exp, phase2SelectionAt.Add(time.Duration(i)*time.Millisecond))
			s1Check(t, err)
		}
	}
	var trace []map[string]any
	for i, row := range rows {
		at := phase2SelectionAt.Add(time.Duration(i+1) * time.Second)
		sense, choose := phase2Sense(row, ports), phase2Need(row)
		switch arm {
		case "joint":
			phase2RouteLesson(t, r, ports.Cue, ports.Option[choose], phase2Join(sense[:4]...), row.ID, at)
		case "local":
			first, second := ports.SkipT, ports.SkipF
			if choose&1 != 0 {
				first = ports.Query[0]
			}
			if choose&2 != 0 {
				second = ports.Query[1]
			}
			phase2RouteLesson(t, r, ports.Cue, first, phase2Join(sense[0], sense[2]), row.ID+"-first", at)
			phase2RouteLesson(t, r, first, second, phase2Join(sense[1], sense[3]), row.ID+"-second", at.Add(time.Millisecond))
			phase2RouteLesson(t, r, second, ports.Stop, nil, row.ID+"-stop", at.Add(2*time.Millisecond))
		}
		out := phase2UseSelected(t, r, d, hd, row, ports, choose, at)
		trace = append(trace, map[string]any{"case": row, "sensor_populations": sense, "demonstrated_choice": choose,
			"outcome": out, "all_ports_cost": phase2Cost(3, choose), "no_ports_cost": phase2Cost(0, choose)})
	}
	return trace
}

func phase2Cost(choice, required int) int {
	if choice < 0 {
		choice = 0
	}
	return bits.OnesCount(uint(choice)) + 5*bits.OnesCount(uint(required&^choice))
}

type phase2UseResult struct {
	Chosen   int
	Readouts []k.CompositionReadout
	Accepted []bool
	DelayMS  int
	AllValid bool
}

// The fixture is a fixed device bus. One registered endpoint per device is
// available before the trial. The decision is already a Brain population;
// there is no scorer-driven lookup, ranking, or fallback to another endpoint.
func phase2UseSelected(t *testing.T, r *BrainRuntime, d phase2Design, hd heatDesign, row phase2SelectionRow,
	ports phase2SelectionPorts, mask int, at time.Time) phase2UseResult {
	t.Helper()
	result := phase2UseResult{Chosen: mask, AllValid: mask >= 0}
	if mask < 0 {
		return result
	}
	for i := range ports.Query {
		if mask&(1<<i) == 0 {
			continue
		}
		var request NumericalImaginationRequest
		var target float64
		if i == 0 {
			request = heatRequest(hd, heatCase{ID: row.ID, Start: row.Heat, Meter: row.Meter}, at, 1)
			target = heatActual(row.Heat)[0]
		} else {
			x := phase2FluidRow{ID: row.ID, Start: row.Fluid, Dwell: row.Dwell, Stroke: row.Stroke, Meter: row.Meter}
			request = phase2FluidRequest(d, x, at, 1)
			target = phase2FluidActual(row.Fluid, row.Stroke, row.Dwell)[0]
		}
		in := numericalTransitionInput(request.Domain, 0, request.Start, request.Actions[0], request.Context, &request.Tolerances[0])
		in.Words = nil
		read, err := r.brain.DirectHandoffRead(r.composition.Config, ports.Query[i], in, at)
		s1Check(t, err)
		ok := phase2ScalarCorrect(read, target, d.Tolerance)
		result.AllValid = result.AllValid && ok
		result.Accepted = append(result.Accepted, ok)
		result.Readouts = append(result.Readouts, read)
		result.DelayMS += 20
	}
	return result
}

type phase2Choice struct {
	Arm              string
	Input            phase2SelectionRow
	Trace            *k.ObservationTrace
	Forecast         *k.PredictionAssessment
	Continuation     *ContinuationReadout
	NativeReadStatus string
	CognitiveCycles  int
	Decision, Want   int
	Use              phase2UseResult
	Cost, AllCost    int
	Correct          bool
}

func phase2ChoiceMask(ports phase2SelectionPorts, prediction *k.PredictionAssessment) int {
	if prediction == nil || prediction.Confidence <= ContinuationConfidenceGate {
		return -1
	}
	for i, opt := range ports.Option {
		if handIDS(opt, prediction.NodeIDs) {
			return i
		}
	}
	return -1
}

func phase2SelectionTrial(t *testing.T, r *BrainRuntime, d phase2Design, hd heatDesign, row phase2SelectionRow,
	ports phase2SelectionPorts, arm string, at time.Time) phase2Choice {
	t.Helper()
	sense := phase2Sense(row, ports)
	seed := &k.ObservationTrace{Stimulus: [][]k.NodeID{ports.Cue}, Context: [][]k.NodeID{phase2Join(sense[:]...)}}
	out := phase2Choice{Arm: arm, Input: row, Trace: seed, Decision: -1}
	before := r.LastSequence()
	switch arm {
	case "local", "local-ablation":
		native, err := r.ReadLearnedContinuation(seed, 3, at)
		s1Check(t, err)
		out.Continuation = &native
		if native.Status == ContinuationComplete && len(native.Steps) == 3 {
			first, second := native.Steps[0].Forecast.NodeIDs, native.Steps[1].Forecast.NodeIDs
			if (handIDS(first, ports.Query[0]) || handIDS(first, ports.SkipT)) &&
				(handIDS(second, ports.Query[1]) || handIDS(second, ports.SkipF)) {
				out.Decision = 0
				if handIDS(first, ports.Query[0]) {
					out.Decision |= 1
				}
				if handIDS(second, ports.Query[1]) {
					out.Decision |= 2
				}
			}
		}
		if r.LastSequence() != before {
			t.Fatal("detached continuation changed revision")
		}
	default:
		c, err := r.CognitiveProcess(Event{ID: "phase2-use/" + row.ID, EpisodeID: row.ID,
			NeuralTrace: seed, ResetContext: true, Cycles: 1, Timestamp: at})
		s1Check(t, err)
		if c.Sequence != before+1 {
			t.Fatal("expected one native cognitive cycle")
		}
		if c.Composition != nil {
			out.NativeReadStatus = c.Composition.Status
		}
		out.CognitiveCycles = 1
		out.Forecast = c.PredictionAssessment
		out.Decision = phase2ChoiceMask(ports, out.Forecast)
	}
	out.Use = phase2UseSelected(t, r, d, hd, row, ports, out.Decision, at)
	out.Want = phase2Need(row)
	out.Correct = out.Decision == out.Want
	out.Cost, out.AllCost = phase2Cost(out.Decision, out.Want), phase2Cost(3, out.Want)
	return out
}

func phase2DisableRelevance(r *BrainRuntime) int {
	cuts := 0
	for _, p := range r.brain.Patterns.All() {
		if slices.ContainsFunc(p.Evidence, func(e k.ExperienceEvidence) bool { return e.CausalGroup == "phase2-use-relevance" }) {
			p.Weight, p.Confidence = 0, 0
			cuts++
		}
	}
	return cuts
}

func TestHorizonPhase2Selection(t *testing.T) {
	p, d := phase2Setup(t)
	base := phase2Capability(t)
	var hd heatDesign
	var train, held []phase2SelectionRow
	s1Read(t, filepath.Join(p.thermal, "design.json"), &hd)
	s1Read(t, filepath.Join(p.protocol, "selection-training.json"), &train)
	s1Read(t, filepath.Join(p.protocol, "selection-held.json"), &held)
	summary := map[string]any{}
	paths := map[string]string{}
	var ports phase2SelectionPorts
	for _, arm := range []string{"grounding", "joint", "local"} {
		source := base
		if arm != "grounding" {
			source = paths["grounding"]
		}
		r := l1Load(t, source)
		walPath := filepath.Join(p.out, "selection-"+arm+".wal")
		wal, err := OpenEventLog(walPath)
		s1Check(t, err)
		r.SetEventLog(wal)
		if arm == "grounding" {
			ports = phase2GroundSelection(t, r, d, hd, phase2SelectionAt)
			s1Write(t, filepath.Join(p.out, "selection-populations.json"), ports)
		} else {
			trace := phase2TeachSelection(t, r, d, hd, train, ports, arm)
			s1Write(t, filepath.Join(p.out, "selection-lessons-"+arm+".json"), trace)
		}
		r.SetEventLog(nil)
		s1Check(t, wal.Close())
		paths[arm] = filepath.Join(p.out, "selection-"+arm+".json")
		heatCheckpoint(t, r, paths[arm], phase2SelectionAt.Add(time.Minute))
		summary[arm+"-replay"] = phase2Replay(t, source, paths[arm], walPath)
	}
	at := phase2SelectionAt.Add(2 * time.Minute)
	heldExact := map[string]int{}
	for _, arm := range []string{"grounding", "joint", "joint-ablation", "local", "local-ablation", "local-one-cycle"} {
		name := arm
		if arm == "joint-ablation" {
			name = "joint"
		}
		if arm == "local-ablation" || arm == "local-one-cycle" {
			name = "local"
		}
		source := paths[name]
		replay := newSensorAuditReplay(t, source, l1Load(t, source))
		var results []phase2Choice
		var byNeed, totals [4]int
		baseCases, stateSwitch, thermalSwitch, fluidSwitch, meterStable, historyStable := 0, 0, 0, 0, 0, 0
		cost, allCost, correctUse, denied, explicitRoute, cutCount := 0, 0, 0, 0, 0, 0
		groups := map[string]int{}
		for i, row := range held {
			run := func(v phase2SelectionRow) phase2Choice {
				r := replay.load(t)
				if arm == "joint-ablation" || arm == "local-ablation" {
					cutCount = phase2DisableRelevance(r)
				}
				return phase2SelectionTrial(t, r, d, hd, v, ports, arm, at.Add(time.Duration(i)*time.Second))
			}
			answer := run(row)
			results = append(results, answer)
			totals[answer.Want]++
			if answer.Correct {
				baseCases++
				groups[row.Group]++
				byNeed[answer.Want]++
				if answer.Use.AllValid {
					correctUse++
				}
			}
			if answer.Decision < 0 {
				denied++
			} else {
				explicitRoute++
			}
			cost, allCost = cost+answer.Cost, allCost+answer.AllCost
			if (arm != "joint" && arm != "local") || i >= 16 {
				continue
			}
			for _, kind := range []string{"thermal", "fluid", "both", "meter", "history"} {
				v := row
				v.ID += "-" + kind
				switch kind {
				case "thermal":
					v.Heat[0] *= -1
				case "fluid":
					v.Fluid[0] *= -1
				case "both":
					v.Heat[0], v.Fluid[0] = -v.Heat[0], -v.Fluid[0]
				case "meter":
					v.Meter = math.Copysign(.96, -v.Meter)
				case "history":
					v.History *= -1
				}
				z := run(v)
				results = append(results, z)
				if !answer.Correct || !z.Correct {
					continue
				}
				switch kind {
				case "thermal":
					thermalSwitch++
				case "fluid":
					fluidSwitch++
				case "both":
					stateSwitch++
				case "meter":
					meterStable++
				case "history":
					historyStable++
				}
			}
		}
		s1Write(t, filepath.Join(p.out, "selection-held-"+arm+".json"), results)
		goalPairs := 0
		for i := 0; i < len(held); i += 2 {
			if held[i].Group != "goal-pair" {
				break
			}
			first, second := "", ""
			for _, r := range results {
				if r.Correct && r.Input.ID == held[i].ID {
					first = r.Input.ID
				}
				if r.Correct && r.Input.ID == held[i+1].ID {
					second = r.Input.ID
				}
			}
			if first != "" && second != "" {
				goalPairs++
			}
		}
		heldExact[arm] = baseCases
		summary[arm] = map[string]any{
			"correct": baseCases, "denominator": len(held), "exact_usage_and_numeric_accuracy": correctUse, "by_need": byNeed,
			"totals_by_need": totals, "by_group": groups, "abstentions": denied, "released_route": explicitRoute,
			"cost": cost, "cost_always_read_both": allCost, "goal_pairs": goalPairs, "goal_pair_denominator": 16,
			"thermal_switch": thermalSwitch, "fluid_switch": fluidSwitch, "both_switch": stateSwitch,
			"meter_stable": meterStable, "history_stable": historyStable, "perturbation_denominator": 16, "cut_patterns": cutCount,
		}
		t.Logf("%s choice=%d/%d issued=%d valid=%d goal pairs=%d/16 cost=%d vs all=%d",
			arm, baseCases, len(held), explicitRoute, correctUse, goalPairs, cost, allCost)
	}
	summary["native_population_selection_at_threshold"] = float64(max(heldExact["joint"], heldExact["local"]))/float64(len(held)) >= d.MinSelection
	summary["native_automatic_dispatch"] = false
	s1Write(t, filepath.Join(p.out, "selection-summary.json"), summary)
}

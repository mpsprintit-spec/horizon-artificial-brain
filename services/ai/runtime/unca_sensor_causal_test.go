//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"compress/gzip"
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

type sensorAuditState struct {
	World          cwWorld
	Input          *k.ObservationTrace
	Ideal          []int
	NativeFeasible []int
}

type sensorAuditPair struct {
	Kind        string
	Index       int
	Left, Right sensorAuditState
}

type sensorAuditProbe struct {
	Trace                             *k.ObservationTrace
	Injected                          map[k.NodeID]float64
	Activation, ActivationConfidence  map[k.NodeID]float64
	Forecast                          *a.ObservationPrediction
	Rows                              k.CPSCache
	SupportVector                     k.CPSVector
	BeforeModulation, AfterModulation k.OrderedPatternPrediction
	Assessment                        *k.PredictionAssessment
	Score                             []float64
	Witness                           []k.PatternID
	Actual                            u2Actual
	Pulses                            []a.DCPulse
	TraceComplete                     bool
	TraceIssues                       []string
}

func sensorAuditSetup(t *testing.T) (string, string, *BrainRuntime, thoughtEnv, cwPort) {
	t.Helper()
	u2Original(t)
	source, out := os.Getenv("P2_GROUNDED"), os.Getenv("P2_NATIVE_OUT")
	if source == "" || out == "" {
		t.Skip("requires an authentic grounded checkpoint and output directory")
	}
	s1Check(t, os.MkdirAll(out, 0700))
	parent := l1Load(t, source)
	var ports cwPort
	s1Read(t, os.Getenv("P2_PORTS"), &ports)
	return source, out, parent, u2Env(t, parent), ports
}

func sensorAuditOracle(t *testing.T, parent *BrainRuntime, env thoughtEnv, ports cwPort, state cwWorld, input *k.ObservationTrace) sensorAuditState {
	t.Helper()
	_, ideal := u2MinimumActions(state)
	var feasible []int
	for _, action := range ideal {
		if u2Execute(t, env, parent, ports, state, action, nil).Result.Within {
			feasible = append(feasible, action)
		}
	}
	return sensorAuditState{state, input, ideal, feasible}
}

func sensorAuditDisjoint(left, right []int) bool {
	for _, action := range left {
		if slices.Contains(right, action) {
			return false
		}
	}
	return true
}

func sensorAuditPanel(t *testing.T, parent *BrainRuntime, env thoughtEnv, ports cwPort) []sensorAuditPair {
	t.Helper()
	donors := u2Donors(t, parent, ports)
	worlds := u2Worlds(t, env, parent, 7140123, 1536)
	var panel []sensorAuditPair
	add := func(kind string, variants func(cwWorld) []cwWorld, condition func([]int, []int) bool) {
		count := 0
		for _, world := range worlds {
			_, left := u2MinimumActions(world)
			if len(left) == 0 {
				continue
			}
			for _, alt := range variants(world) {
				_, right := u2MinimumActions(alt)
				if len(right) == 0 || !condition(left, right) {
					continue
				}
				panel = append(panel, sensorAuditPair{kind, count,
					sensorAuditOracle(t, parent, env, ports, world, u2Cue(ports, world, donors)),
					sensorAuditOracle(t, parent, env, ports, alt, u2Cue(ports, alt, donors)),
				})
				count++
				break
			}
			if count == 12 {
				break
			}
		}
		if count != 12 {
			t.Fatalf("predeclared world pool contains %d/12 pairs for %s", count, kind)
		}
	}
	bits := func(world cwWorld) []cwWorld {
		first, second := world, world
		first.Mask ^= 1
		second.Mask ^= 2
		return []cwWorld{first, second}
	}
	numbers := func(world cwWorld) []cwWorld {
		var out []cwWorld
		for _, value := range []float64{world.Pair.X.A + .08, world.Pair.X.A - .08, world.Pair.X.A + .16, world.Pair.X.A - .16, 1.5*world.Pair.X.B - .5*world.Pair.X.A} {
			if math.Abs(value) > .75 {
				continue
			}
			alt := world
			alt.Pair.X.A = value
			alt.Pair.WantO = math.Copysign(.5, value-alt.Pair.X.B)
			alt.Pair.WantD = .55*math.Abs(value-alt.Pair.X.B) - .20
			out = append(out, alt)
		}
		return out
	}
	goals := func(world cwWorld) []cwWorld {
		var out []cwWorld
		for _, shift := range []float64{.025, -.025, .05, -.05} {
			alt := world
			alt.Goal += shift
			if alt.Goal >= 0 && alt.Goal <= 1 {
				out = append(out, alt)
			}
		}
		return out
	}
	initial := func(world cwWorld) []cwWorld {
		var out []cwWorld
		for _, shift := range []float64{.025, -.025, .05, -.05} {
			alt := world
			alt.Initial += shift
			out = append(out, alt)
		}
		return out
	}
	add("mask-need-changed", bits, sensorAuditDisjoint)
	add("mask-need-stable", bits, slices.Equal[[]int])
	add("numeric-need-changed", numbers, sensorAuditDisjoint)
	add("numeric-need-stable", numbers, slices.Equal[[]int])
	add("goal-need-changed", goals, sensorAuditDisjoint)
	add("initial-need-changed", initial, sensorAuditDisjoint)
	for i, world := range worlds[:12] {
		base := sensorAuditOracle(t, parent, env, ports, world, u2Cue(ports, world, donors))
		ctx := base
		ctx.Input = u2Cue(ports, world, []*k.ObservationTrace{donors[(world.Family+world.Polarity+1)%len(donors)]})
		noise := base
		noise.Input = base.Input.Clone()
		noise.Input.Data = append(noise.Input.Data, ports.Local[7])
		sensor := base
		sensor.Input = ports.measured(world, ports.localized(world))
		panel = append(panel, sensorAuditPair{"history-only", i, base, ctx},
			sensorAuditPair{"irrelevant-suffix", i, base, noise},
			sensorAuditPair{"apparatus-only", i, base, sensor})
	}
	return panel
}

func sensorAuditObserve(t *testing.T, source string, env thoughtEnv, ports cwPort, row sensorAuditState, id string, at time.Time, trace *a.DCTrace) sensorAuditProbe {
	t.Helper()
	return sensorAuditRead(t, l1Load(t, source), env, ports, row, id, at, trace)
}

func sensorAuditRead(t *testing.T, brain *BrainRuntime, env thoughtEnv, ports cwPort, row sensorAuditState, id string, at time.Time, trace *a.DCTrace) sensorAuditProbe {
	t.Helper()
	event := Event{ID: id, EpisodeID: id, Timestamp: at, ResetContext: true, Cycles: 1, NeuralTrace: row.Input}
	brain.activation.DCCT = trace
	res, _, err := brain.Process(event)
	s1Check(t, err)
	brain.activation.DCCT = nil
	read := brain.activation.PredictionAssessment(at, brain.dynamicsEncoding)
	state := brain.activation.SnapshotState()
	forecast := state.ObservationPrediction
	if forecast == nil {
		t.Fatal("physical observation did not reach the prediction boundary")
	}
	cue := state.LastTrace
	if !reflect.DeepEqual(cue, row.Input.Canonical()) {
		t.Fatal("trace was not preserved by canonical representation")
	}
	rows := brain.brain.Patterns.CPSPrepare(cue, nil, at)
	slices.SortFunc(rows, func(x, y k.CPSRow) int { return int(x.ID - y.ID) })
	vector := k.CPSVector{}
	before := rows.Resolve(cue.Data, vector)
	after := rows.Resolve(cue.Data, nil)
	brain.brain.Patterns.ModulatePatterns(&after, cue)
	if !reflect.DeepEqual(after.Credit, forecast.Patterns) {
		t.Fatal("audit credit differs from actual credit")
	}
	var scores []float64
	for _, alt := range read.Alternatives {
		scores = append(scores, k.PredictionPopulationScore(alt.NodeIDs, func(id k.NodeID) float64 {
			return forecast.Prediction[id]
		}))
	}
	choice := u2Choice(ports, read)
	out := sensorAuditProbe{
		Trace: cue, Injected: forecast.Source,
		Activation: res.Activations, ActivationConfidence: res.Confidence, Forecast: forecast,
		Rows: rows, SupportVector: vector, BeforeModulation: before, AfterModulation: after,
		Assessment: read, Score: scores, Witness: brain.brain.Patterns.CreditWitness(after.Credit, read.NodeIDs),
		Actual: u2Execute(t, env, brain, ports, row.World, choice, read),
	}
	if trace != nil {
		out.Pulses = trace.Events
		out.TraceComplete = trace.Complete
		out.TraceIssues = trace.Issues
		if trace.Assessment != nil && !reflect.DeepEqual(trace.Assessment.Read, read) {
			t.Fatal("DCCT read differs from actual assessment")
		}
	}
	return out
}

func sensorAuditScore(row sensorAuditState, z u2Actual) bool {
	return z.Choice >= 0 && slices.Contains(row.Ideal, z.Executed) && z.Result.Within
}

// sensorAuditReplay keeps a verified fixed checkpoint parsed across replay trials.
// Each branch still performs the canonical neural load and uses a fresh runtime.
// This helper is confined to the detached research harness.
type sensorAuditReplay struct {
	brainFile string
	snapshot  BrainSnapshot
}

func newSensorAuditReplay(t *testing.T, source string, parent *BrainRuntime) sensorAuditReplay {
	t.Helper()
	snapshot, err := readCheckpointForTest(source)
	s1Check(t, err)
	if len(snapshot.ActionBindings) != 0 || len(snapshot.SurfaceAnnotations) != 0 || snapshot.JournalPrefixHash != "" {
		t.Fatal("unsupported detached replay fixture")
	}
	path := filepath.Join(t.TempDir(), "verified-brain.json")
	s1Check(t, os.WriteFile(path, snapshot.Brain, 0600))
	snapshot.Brain = nil
	replay := sensorAuditReplay{path, snapshot}
	if u2Snapshot(t, parent) != u2Snapshot(t, replay.load(t)) {
		t.Fatal("native state differs from full restore")
	}
	return replay
}

func (replay sensorAuditReplay) load(t *testing.T) *BrainRuntime {
	t.Helper()
	state := replay.snapshot
	branch := NewBrainRuntime(k.NewBrain())
	s1Check(t, branch.brain.Load(replay.brainFile))
	branch.composition = cloneCompositionState(state.Composition)
	branch.neuralWrittenGrounding = state.NeuralWrittenGrounding
	if branch.neuralWrittenGrounding {
		branch.surfaceEncoding = k.NeuralWrittenEncoding
	}
	ledger, err := learning.RestoreEvidenceLedger(*state.EvidenceLedger)
	s1Check(t, err)
	branch.evidence = ledger
	branch.activation.RestoreState(state.Activation)
	branch.lastCognitiveState = cloneCognitiveState(state.CognitiveState)
	branch.inquiryValence = cloneInquiryValence(state.InquiryValence)
	branch.seq = state.Sequence
	branch.lastObservationPopulation = slices.Clone(state.LastObservationPopulation)
	branch.lastObservationAt = state.LastObservationAt
	branch.processedEvents = cloneProcessedEventIndex(state.ProcessedEvents)
	branch.SetClock(NewFixedClock(s1Base))
	return branch
}

func TestUNCASensorCausalAudit(t *testing.T) {
	source, out, parent, env, ports := sensorAuditSetup(t)
	panel := sensorAuditPanel(t, parent, env, ports)
	s1Write(t, filepath.Join(out, "panel.json"), panel)
	f, err := os.Create(filepath.Join(out, "sensor-stages.jsonl.gz"))
	s1Check(t, err)
	zip := gzip.NewWriter(f)
	enc := json.NewEncoder(zip)
	snapshot := u2Snapshot(t, parent)
	at := propTime(parent).Add(time.Second)
	replay := newSensorAuditReplay(t, source, parent)
	cache := make(map[string]sensorAuditProbe)
	probe := func(row sensorAuditState, id string) sensorAuditProbe {
		key := k.NativeDigest([]any{row.World, row.Input})
		if previous, found := cache[key]; found {
			// Reuse pure counterfactual results; the same source, time and
			// reset boundary are used for every identical world and cue.
			return previous
		}
		res := sensorAuditRead(t, replay.load(t), env, ports, row, id, at, a.NewDCTrace(id, false, nil))
		if len(cache) < 2 {
			check := sensorAuditObserve(t, source, env, ports, row, id, at, a.NewDCTrace(id, false, nil))
			if !reflect.DeepEqual(res, check) {
				t.Fatal("replay differs from full verified restore", id)
			}
		}
		cache[key] = res
		return res
	}
	for _, pair := range panel {
		id := fmt.Sprintf("sensor-causal-%s-%02d", pair.Kind, pair.Index)
		left, right := probe(pair.Left, id+"-L"), probe(pair.Right, id+"-R")
		u2Record(t, enc, map[string]any{"pair": pair, "left": left, "right": right,
			"left_correct": sensorAuditScore(pair.Left, left.Actual), "right_correct": sensorAuditScore(pair.Right, right.Actual)})
	}
	if snapshot != u2Snapshot(t, parent) {
		t.Fatal("read-only reference or audits changed the common parent")
	}
	s1Check(t, zip.Close())
	s1Check(t, f.Close())
	t.Logf("executed %d predeclared pairs across %d distinct reset observations", len(panel), len(cache))
}

func TestUNCASensorHistoricalPanels(t *testing.T) {
	_, out, parent, env, ports := sensorAuditSetup(t)
	at := propTime(parent).Add(time.Second)
	result := map[string]any{}
	for _, panel := range []struct {
		name   string
		worlds []cwWorld
	}{
		{"primary", cwWorlds(t, env, parent, 0, 6, 713371)},
		{"held", cwWorlds(t, env, parent, 6, 2, 917397)},
	} {
		rows := u2ReadOnly(t, env, parent, ports, panel.worlds, at)
		correct := 0
		for _, row := range rows {
			if row["correct"].(bool) {
				correct++
			}
		}
		result[panel.name] = map[string]any{"correct": correct, "total": len(rows), "rows": rows}
		t.Logf("%s %d/%d", panel.name, correct, len(rows))
	}
	s1Write(t, filepath.Join(out, "historical-panels.json"), result)
}

// Use a frozen real decision boundary to test dependence on pattern credit.
// Neither this comparison nor a preview can serve as a consumed action.
func sensorAuditRemoveWitness(brain *BrainRuntime, probe sensorAuditProbe) *k.PredictionAssessment {
	credit := maps.Clone(probe.Forecast.Patterns)
	for _, id := range probe.Witness {
		delete(credit, id)
	}
	source := make([]k.NodeID, 0, len(probe.Injected))
	for id := range probe.Injected {
		source = append(source, id)
	}
	return brain.brain.AssessObservedPrediction(source, credit, probe.Forecast.Prediction)
}

func TestUNCASensorNativeComposition(t *testing.T) {
	source, out, parent, env, ports := sensorAuditSetup(t)
	replay := newSensorAuditReplay(t, source, parent)
	donors := u2Donors(t, parent, ports)
	at := propTime(parent).Add(time.Second)
	var rows []map[string]any
	for index, world := range cwWorlds(t, env, parent, 0, 6, 713371) {
		_, reference := u2MinimumActions(world)
		if !slices.Equal(reference, []int{3}) {
			continue
		}
		id := fmt.Sprintf("native-joint-%02d", index)
		row := sensorAuditOracle(t, parent, env, ports, world, u2Cue(ports, world, donors))
		brain := replay.load(t)
		read := sensorAuditRead(t, brain, env, ports, row, id, at, nil)
		instrument := u2Execute(t, env, brain, ports, world, 3, nil)
		// This is a separate one-cycle probe of native continuation on the
		// same observation. First release is already frozen above.
		brain.SetClock(NewFixedClock(at.Add(time.Second)))
		continuation, err := brain.CognitiveThink(1)
		s1Check(t, err)
		rows = append(rows, map[string]any{
			"case": index, "world": world, "native": read,
			"instrument_calibration": instrument, "native_continuation": continuation.PredictionAssessment,
			"continuation_highest": continuation.RankedNodeIDs,
		})
	}
	s1Write(t, filepath.Join(out, "native-composition.json"), rows)
	t.Logf("primary cases with a joint minimum: %d", len(rows))
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"compress/gzip"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

const interactionSampleID = "native-interaction-single-observation"

var interactionArms = []string{"A", "B", "C"}

type interactionCase struct {
	ID       string
	Group    string
	Pair     string
	Side     string
	State    sensorAuditState
	Variants []string
	Nuisance int // -1 absent; otherwise insertion index in ordered Data
	Trace    bool
	Swap     string
}

type interactionPanel struct {
	InitialRevision uint64
	At              time.Time
	Reference       string
	Cases           []interactionCase
}

type interactionRead struct {
	ID, Arm                 string
	Error                   string `json:",omitempty"`
	At                      time.Time
	ParentRevision          uint64
	PresentedRevision       uint64
	DecisionRevision        uint64
	Input                   k.CompositionInput
	ContinuationScene       time.Time
	ContinuationSequence    *time.Time
	ContinuationSource      string
	Composition             *k.CompositionReadout
	NativeComposition       *k.CompositionReadout
	CompActivity            map[k.NodeID]float64
	Injected                map[k.NodeID]float64
	Cue                     *k.ObservationTrace
	Forecast                *a.ObservationPrediction
	Activation, Confidence  map[k.NodeID]float64
	Support, Transmission   map[k.NodeID]float64
	Strength                map[k.NodeID]float64
	Credit                  map[k.PatternID]float64
	Competitors             []k.NodeID
	Assessment              *k.PredictionAssessment
	Scores                  []float64
	Witness                 []k.PatternID
	Actual                  u2Actual
	Minimum, Feasible       bool
	ReadNS, ActivityNS      int64
	PerceptionNS, ProcessNS int64
	AssessmentNS, SupportNS int64
	PhysicalNS              int64
	NativeAdvances          int
	DC                      *a.DCTrace `json:",omitempty"`
}

func interactionFrozenCases(t *testing.T, parent *BrainRuntime, env thoughtEnv, ports cwPort) interactionPanel {
	t.Helper()
	p := interactionPanel{InitialRevision: parent.LastSequence(), At: propTime(parent).Add(time.Second), Reference: u2Snapshot(t, parent)}
	var archived []sensorAuditPair
	s1Read(t, os.Getenv("HORIZON_SENSOR_PANEL"), &archived)
	if len(archived) != 108 {
		t.Fatalf("requires all 108 archived pairs, got %d", len(archived))
	}
	fresh := 0
	for _, pair := range archived {
		bank := fmt.Sprintf("pair-%s-%02d", pair.Kind, pair.Index)
		idL, idR := bank+"-L", bank+"-R"
		nuisanceRight := -1
		if pair.Kind == "irrelevant-suffix" {
			nuisanceRight = len(pair.Right.Input.Data) - 1
		}
		l := interactionCase{ID: idL, Group: pair.Kind, Pair: bank, Side: "L", State: pair.Left, Nuisance: -1}
		r := interactionCase{ID: idR, Group: pair.Kind, Pair: bank, Side: "R", State: pair.Right, Nuisance: nuisanceRight}
		if pair.Index == 0 {
			l.Trace, r.Trace = true, true
			l.Variants = []string{"stale", "scene-only", "no-query", "legacy-before-perception"}
			r.Variants = []string{"swap"}
			r.Swap = idL
		}
		if pair.Kind == "numeric-need-changed" && pair.Index < 4 {
			r.Swap = idL
			r.Variants = appendUniqueStrings(r.Variants, "swap", "swap-coordinates", "swap-features")
		}
		p.Cases = append(p.Cases, l, r)
		if len(pair.Left.NativeFeasible) > 0 && len(pair.Right.NativeFeasible) > 0 && sensorAuditDisjoint(pair.Left.Ideal, pair.Right.Ideal) {
			fresh++
			for _, item := range []interactionCase{l, r} {
				item.ID = "held-" + item.ID
				item.Pair = "held-" + item.Pair
				item.Group = "held-solvable"
				item.State.Input = ports.measured(item.State.World, ports.localized(item.State.World))
				item.Nuisance = -1
				item.Variants, item.Swap, item.Trace = nil, "", false
				p.Cases = append(p.Cases, item)
			}
		}
	}
	if fresh != 13 {
		t.Fatalf("frozen two-sided solvable pairs = %d, expected 13", fresh)
	}
	donors := u2Donors(t, parent, ports)
	joint := 0
	for i, world := range cwWorlds(t, env, parent, 0, 6, 713371) {
		_, best := u2MinimumActions(world)
		if !slices.Equal(best, []int{3}) {
			continue
		}
		joint++
		p.Cases = append(p.Cases, interactionCase{ID: fmt.Sprintf("joint-%02d", i), Group: "joint", Nuisance: -1,
			State: sensorAuditOracle(t, parent, env, ports, world, u2Cue(ports, world, donors))})
	}
	if joint != 9 {
		t.Fatalf("frozen joint cases = %d, expected 9", joint)
	}

	// Mirror, translate and stretch an actual measured pair without any labels
	// in the observation. The physical apparatus and target stay fixed.
	base := archived[0].Left.World
	bases := []handFrame{{-.48, .20, 0, 0}, {-.33, .35, 0, 0}, {-.48, .42, 0, 0}, {.20, -.48, 0, 0}}
	fixedCue := u2Cue(ports, base, donors)
	for i, pair := range bases {
		world := base
		world.Pair.X.A, world.Pair.X.B = pair[0], pair[1]
		world.Pair.WantO = math.Copysign(.5, pair[0]-pair[1])
		world.Pair.WantD = .55*math.Abs(pair[0]-pair[1]) - .20
		cue := fixedCue.Clone()
		cue.Data = ports.measured(world, ports.localized(world)).Data
		p.Cases = append(p.Cases, interactionCase{ID: fmt.Sprintf("relation-%d", i), Group: "relation", Nuisance: -1,
			State: sensorAuditOracle(t, parent, env, ports, world, cue), Trace: i == 0})
	}
	return p
}

func appendUniqueStrings(values []string, additions ...string) []string {
	for _, add := range additions {
		if !slices.Contains(values, add) {
			values = append(values, add)
		}
	}
	return values
}

// Fixed physical readout shared by every head. The four analog measurements
// are the inputs to the actual ADC, verified against the exact neural frames.
// No target operation, post-action measurement or output label is used.
func interactionActualInput(t testing.TB, ports cwPort, row interactionCase, at time.Time, settings *CompositionContinuation) k.CompositionInput {
	t.Helper()
	w := row.State.World
	measured := []float64{w.Pair.X.A, w.Pair.X.B, w.Initial, w.Goal}
	cue := row.State.Input.Clone()
	if row.Nuisance >= 0 {
		if !handIDS(cue.Data[row.Nuisance], ports.Local[7]) {
			t.Fatal("unexpected nuisance frame", row.ID)
		}
		cue.Data = slices.Delete(cue.Data, row.Nuisance, row.Nuisance+1)
	}
	if len(cue.Data) != 6 {
		t.Fatal("a fixed sensor sample must contain four analog and two binary frames", row.ID)
	}
	for i, value := range measured {
		if !handIDS(cue.Data[i], ports.encode(value)) {
			t.Fatal("analog sample and ADC discordant", row.ID, i, value)
		}
	}
	var tool [2]float64
	for i := range tool {
		switch {
		case handIDS(cue.Data[4+i], ports.Demand[i][0]):
			tool[i] = -1
		case handIDS(cue.Data[4+i], ports.Demand[i][1]):
			tool[i] = 1
		default:
			t.Fatal("unknown physical relay frame", row.ID, i)
		}
	}
	if tool != [2]float64{2*float64(w.Mask&1) - 1, 2*float64(w.Mask>>1) - 1} {
		t.Fatal("relay sample and simulator discordant", row.ID)
	}
	input := handInput(handFrame{measured[0], measured[1], measured[2], measured[3]})
	input.Scene = s1Scene(at)
	// Ingress carries forward the checkpoint's already observed written query,
	// identical across all cases. A separate no-query control removes it.
	input.Words = settings.Words
	input.RequiredPrecision = settings.RequiredPrecision
	// Physical relay measurements extend the pre-existing numeric layout at
	// an older slot. This keeps all four exact values in the original lags.
	input.Sequence = append([][]float64{{tool[0], tool[1], 0, 0, 0, 0, 1}}, input.Sequence...)
	return input
}

func interactionContext(t *testing.T, r *BrainRuntime, at time.Time) (*k.CompositionReadout, map[k.NodeID]float64, int64, int64) {
	t.Helper()
	start := time.Now()
	read, err := r.compositionReadoutLocked(at)
	s1Check(t, err)
	readNS := time.Since(start).Nanoseconds()
	start = time.Now()
	activity, err := r.brain.CompositionActivation(*read)
	s1Check(t, err)
	return read, activity, readNS, time.Since(start).Nanoseconds()
}

func interactionPerceive(t *testing.T, r *BrainRuntime, input k.CompositionInput, at time.Time) {
	t.Helper()
	_, err := r.ObserveCompositionInput(CompositionPerception{ID: interactionSampleID + "-perception",
		Source: "current-apparatus-analog-and-relay", Input: input}, at)
	s1Check(t, err)
}

func interactionRun(t *testing.T, branch *BrainRuntime, env thoughtEnv, ports cwPort, row interactionCase,
	arm string, at time.Time, donor *k.CompositionInput, doTrace bool) interactionRead {
	t.Helper()
	out := interactionRead{ID: row.ID, Arm: arm, At: at, ParentRevision: branch.LastSequence()}
	input := interactionActualInput(t, ports, row, at, branch.composition)
	out.Input = input
	start := time.Now()
	switch arm {
	case "stale", "legacy-before-perception":
		// Both timestamps and all values come from the authenticated checkpoint.
	case "scene-only":
		// The native scene-only path changes Scene without changing the sequence.
		// Reproduce just that continuation write, without an extra physical cycle.
		scene := input.Scene
		branch.composition.Scene = &scene
	case "no-query":
		interactionPerceive(t, branch, input, at)
		empty := input
		empty.Words = nil
		_, err := branch.ObserveCompositionInput(CompositionPerception{ID: interactionSampleID + "-anonymous",
			Source: "current-apparatus-without-written-query", Input: empty}, at)
		if err == nil {
			t.Fatal("numeric perception unexpectedly accepted an observation without a written query")
		}
		out.Input = empty
		branch.composition.Words = nil
	default:
		interactionPerceive(t, branch, input, at)
	}
	out.PerceptionNS = time.Since(start).Nanoseconds()
	out.PresentedRevision = branch.LastSequence()
	out.ContinuationScene, out.ContinuationSequence, out.ContinuationSource =
		branch.composition.Scene.ObservedAt, branch.composition.SequenceObservedAt, branch.composition.SequenceSource
	if arm == "no-query" {
		_, err := branch.CognitiveProcess(Event{ID: interactionSampleID, EpisodeID: interactionSampleID,
			Timestamp: at, ResetContext: true, Cycles: 1, NeuralTrace: row.State.Input})
		out.DecisionRevision = branch.LastSequence()
		if err == nil || out.DecisionRevision != out.PresentedRevision {
			t.Fatal("the numeric contract did not refuse pre-activation readout without a query")
		}
		out.Error = err.Error()
		return out
	}
	out.Composition, out.CompActivity, out.ReadNS, out.ActivityNS = interactionContext(t, branch, at)
	event := Event{ID: interactionSampleID, EpisodeID: interactionSampleID, Timestamp: at, ResetContext: true, Cycles: 1,
		NeuralTrace: row.State.Input}
	switch arm {
	case "A", "legacy-before-perception":
		// Detached reads above are observers. The Engine receives no boosts.
	case "C", "swap", "swap-coordinates", "swap-features":
		// Scope the control to a detached branch. The numeric read has already
		// run and the numeric state is still available. Mute only the automatic
		// context injection; use Event.Context for the measured swap.
		scene := branch.composition.Scene
		defer func() { branch.composition.Scene = scene }()
		branch.composition.Scene = nil
		if donor != nil {
			read, err := branch.ReadComposition(*donor, at)
			s1Check(t, err)
			switch arm {
			case "swap-coordinates":
				read.NResolution = out.Composition.NResolution
			case "swap-features":
				read.Coordinates = out.Composition.Coordinates
			}
			event.Context, err = branch.brain.CompositionActivation(read)
			s1Check(t, err)
			out.Injected = event.Context
		}
	default:
		out.Injected = out.CompActivity
	}
	if doTrace {
		out.DC = a.NewDCTrace(interactionSampleID, false, nil)
		branch.activation.DCCT = out.DC
	}
	start = time.Now()
	if arm == "A" || arm == "legacy-before-perception" {
		result, seq, err := branch.Process(event)
		s1Check(t, err)
		out.Activation, out.Confidence, out.DecisionRevision = result.Activations, result.Confidence, seq
	} else {
		result, err := branch.CognitiveProcess(event)
		s1Check(t, err)
		out.Activation, out.Confidence, out.DecisionRevision = result.Activations, result.Confidence, result.Sequence
		out.Assessment, out.NativeComposition = result.PredictionAssessment, result.Composition
		if arm == "B" || arm == "stale" || arm == "scene-only" {
			expect := *out.Composition
			expect.Sequence = out.DecisionRevision
			if !reflect.DeepEqual(out.NativeComposition, &expect) {
				t.Fatal("runtime did not read the exact observed composition", arm, row.ID)
			}
		} else if out.NativeComposition == nil || out.NativeComposition.Status != "missing-scene" {
			t.Fatal("context ablation did not close the native injection path", arm, row.ID)
		}
	}
	out.ProcessNS = time.Since(start).Nanoseconds()
	branch.activation.DCCT = nil
	start = time.Now()
	assessment := branch.activation.PredictionAssessment(at, branch.dynamicsEncoding)
	out.AssessmentNS = time.Since(start).Nanoseconds()
	if out.Assessment == nil {
		out.Assessment = assessment
	}
	state := branch.activation.SnapshotState()
	out.Cue, out.Forecast = state.LastTrace, state.ObservationPrediction
	if out.DecisionRevision != out.PresentedRevision+1 || out.Forecast == nil || !out.Forecast.At.Equal(at) ||
		!reflect.DeepEqual(out.Cue, row.State.Input.Canonical()) {
		t.Fatal("observation was not one native cognitive event", arm, row.ID)
	}
	if out.DC != nil {
		out.NativeAdvances = out.DC.Steps
		// B can cross the inherited pulse budget. A truncated observer is
		// recorded as such and never stands in for the Engine's assessment.
		if out.DC.Complete && (out.DC.Assessment == nil || !reflect.DeepEqual(out.DC.Assessment.Read, out.Assessment)) {
			t.Fatal("DCCT observer disagrees with the actual assessment", arm, row.ID, out.DC.Issues)
		}
		expected := len(out.Cue.Context) + len(out.Cue.Data) + len(out.Cue.Stimulus) + 1
		if out.NativeAdvances != expected {
			t.Fatal("unexpected count of native propagation steps", expected, out.NativeAdvances, row.ID)
		}
	}
	start = time.Now()
	channels := branch.brain.Patterns.PredictRecurrent(out.Cue, nil, at)
	branch.brain.Patterns.ModulatePatterns(&channels, out.Cue)
	out.Support, out.Transmission, out.Strength, out.Credit, out.Competitors =
		channels.Support, channels.Transmission, channels.Strength, channels.Credit, channels.Competitors
	out.SupportNS = time.Since(start).Nanoseconds()
	if !reflect.DeepEqual(out.Credit, out.Forecast.Patterns) {
		t.Fatal("reconstructed native recurrent Credit differs from Engine", arm, row.ID)
	}
	for _, alt := range out.Assessment.Alternatives {
		out.Scores = append(out.Scores, k.PredictionPopulationScore(alt.NodeIDs, func(id k.NodeID) float64 {
			return out.Forecast.Prediction[id]
		}))
	}
	out.Witness = branch.brain.Patterns.CreditWitness(out.Credit, out.Assessment.NodeIDs)
	start = time.Now()
	out.Actual = u2Execute(t, env, branch, ports, row.State.World, u2Choice(ports, out.Assessment), out.Assessment)
	out.PhysicalNS = time.Since(start).Nanoseconds()
	out.Minimum = sensorAuditScore(row.State, out.Actual)
	out.Feasible = out.Actual.Choice >= 0 && slices.Contains(row.State.NativeFeasible, out.Actual.Executed) && out.Actual.Result.Within
	return out
}

func interactionExposed(t *testing.T, parent *BrainRuntime, env thoughtEnv, ports cwPort) interactionPanel {
	t.Helper()
	var data []sensorEducationEpisode
	s1Read(t, filepath.Join(os.Getenv("HORIZON_SENSOR_EDUCATION"), "factual-experience.json"), &data)
	at := data[len(data)-1].At.Add(2 * time.Second)
	p := interactionPanel{InitialRevision: parent.LastSequence(), At: at, Reference: u2Snapshot(t, parent)}
	held := u2Worlds(t, env, parent, 7149129, 24)
	for i, index := range sensorEducationIndices {
		e := data[i]
		for _, pos := range []int{-1, 0, 3, len(e.Before.Data)} {
			cue := e.Before.Clone()
			name := "seen"
			if pos >= 0 {
				name = map[int]string{0: "front", 3: "middle", len(cue.Data): "end"}[pos]
				cue.Data = slices.Insert(cue.Data, pos, ports.Local[7])
			}
			p.Cases = append(p.Cases, interactionCase{ID: fmt.Sprintf("exposed-%d-%s", i, name), Pair: fmt.Sprintf("exposed-%d", i), Group: name,
				Nuisance: pos, State: sensorAuditOracle(t, parent, env, ports, e.Actual.World, cue), Trace: i == 0})
		}
		for _, probe := range []struct {
			name  string
			world cwWorld
		}{{"new-numbers", held[index]}, {"new-relay", e.Actual.World}} {
			if probe.name == "new-relay" {
				probe.world.Mask ^= 1
			}
			cue := ports.measured(probe.world, ports.localized(probe.world))
			p.Cases = append(p.Cases, interactionCase{ID: fmt.Sprintf("exposed-%d-%s", i, probe.name), Pair: fmt.Sprintf("exposed-%d", i),
				Group: probe.name, Nuisance: -1, State: sensorAuditOracle(t, parent, env, ports, probe.world, cue)})
		}
	}
	return p
}

func TestHorizonInteractionFreeze(t *testing.T) {
	_, out, parent, env, ports := sensorAuditSetup(t)
	kind := os.Getenv("HORIZON_INTERACTION_COHORT")
	var panel interactionPanel
	switch kind {
	case "parent":
		panel = interactionFrozenCases(t, parent, env, ports)
	case "observed-action":
		r := l1Load(t, filepath.Join(os.Getenv("HORIZON_SENSOR_EDUCATION"), kind, "checkpoint.json"))
		panel = interactionExposed(t, r, env, ports)
	default:
		t.Fatalf("unknown panel cohort %q", kind)
	}
	path := filepath.Join(out, "panel-"+kind+".json")
	s1Write(t, path, panel)
	t.Logf("froze %d worlds/cues at %s for %s, revision %d", len(panel.Cases), panel.At, kind, panel.InitialRevision)
}

func TestHorizonInteractionActual(t *testing.T) {
	source, out, parent, env, ports := sensorAuditSetup(t)
	kind := os.Getenv("HORIZON_INTERACTION_COHORT")
	if kind != "parent" {
		source = filepath.Join(os.Getenv("HORIZON_SENSOR_EDUCATION"), kind, "checkpoint.json")
		parent = l1Load(t, source)
	}
	var panel interactionPanel
	s1Read(t, filepath.Join(out, "panel-"+kind+".json"), &panel)
	if panel.Reference != u2Snapshot(t, parent) || panel.InitialRevision != parent.LastSequence() {
		t.Fatal("panel and restored parent differ")
	}
	replay := newSensorAuditReplay(t, source, parent)
	shard, err := strconv.Atoi(os.Getenv("HORIZON_INTERACTION_SHARD"))
	s1Check(t, err)
	shards, err := strconv.Atoi(os.Getenv("HORIZON_INTERACTION_SHARDS"))
	s1Check(t, err)
	if shard < 0 || shards < 1 || shard >= shards {
		t.Fatal("invalid shard", shard, shards)
	}
	file, err := os.Create(filepath.Join(out, fmt.Sprintf("%s-%d-of-%d.jsonl.gz", kind, shard, shards)))
	s1Check(t, err)
	zip := gzip.NewWriter(file)
	enc := json.NewEncoder(zip)
	byID := map[string]interactionCase{}
	for _, row := range panel.Cases {
		byID[row.ID] = row
	}
	n := 0
	for i, row := range panel.Cases {
		if i%shards != shard {
			continue
		}
		for _, arm := range append(slices.Clone(interactionArms), row.Variants...) {
			var donor *k.CompositionInput
			if row.Swap != "" && (arm == "swap" || arm == "swap-coordinates" || arm == "swap-features") {
				input := interactionActualInput(t, ports, byID[row.Swap], panel.At, parent.composition)
				donor = &input
			}
			doTrace := row.Trace && (arm == "A" || arm == "B" || arm == "C" || arm == "swap")
			result := interactionRun(t, replay.load(t), env, ports, row, arm, panel.At, donor, doTrace)
			u2Record(t, enc, result)
			n++
		}
		if n%30 < 3 {
			t.Logf("%s shard %d progress: %d observations", kind, shard, n)
		}
	}
	s1Check(t, zip.Close())
	s1Check(t, file.Close())
	if u2Snapshot(t, parent) != panel.Reference {
		t.Fatal("reference runtime was modified")
	}
	t.Logf("%s shard %d: %d observations and virtual apparatus executions", kind, shard, n)
}

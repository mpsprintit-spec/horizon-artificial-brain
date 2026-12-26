//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

const idtModality = "virtual-instruments"
const idtOutcome = "relay-contact"
const idtStep = 100 * time.Millisecond

type idtCase struct {
	ID, Split, Task, Family string
	First, Second           float64
	Noise, Extra            *float64
	Expected                float64
}

type idtPanels struct {
	Stages                          []int
	Train, Audit, Development, Held []idtCase
	Transfer                        []discoveryRow
	ThermalTolerance                float64 `json:"thermal_tolerance"`
}

type idtConfig struct {
	Out, Parent, DiscoveryStart, Phase1WAL string
	Panel                                  idtPanels
}

func idtSetup(t *testing.T) idtConfig {
	t.Helper()
	cfg := idtConfig{
		Out: os.Getenv("HORIZON_IDT_OUT"), Parent: os.Getenv("HORIZON_IDT_PARENT"),
		DiscoveryStart: os.Getenv("HORIZON_DISCOVERY_BASE"), Phase1WAL: os.Getenv("HORIZON_IDT_PHASE1_WAL"),
	}
	path := os.Getenv("HORIZON_IDT_PANELS")
	if cfg.Out == "" || cfg.Parent == "" || path == "" {
		t.Skip("requires isolated candidate and sealed information panels")
	}
	phase2Read(t, path, &cfg.Panel)
	if !slices.Equal(cfg.Panel.Stages, []int{0, 10, 25, 50, 100, 200, 400}) || len(cfg.Panel.Train) != 400 {
		t.Fatal("frozen curriculum budget changed")
	}
	s1Check(t, os.MkdirAll(cfg.Out, 0700))
	return cfg
}

func idtSensor(id string, at time.Time) SensorObservation {
	return SensorObservation{
		SampleID: id, SessionID: id, Source: id, Modality: idtModality,
		Timestamp: at, Confidence: 1, Provenance: SensorProvenance{Adapter: "virtual-instrument-frame-v1"},
	}
}

func idtField(name, kind string, value float64) SensorField {
	return SensorField{FieldID: name, GroupID: "fixture", Kind: kind, Values: []float64{value}}
}

func idtCue(row idtCase, at time.Time, id string, isolated, flat bool) SensorObservation {
	sensor := idtSensor(id, at)
	if flat {
		family := map[string]float64{"reflectance": -.75, "volume": -.25, "elapsed-time": .25, "sound-level": .75}
		sensor.ChannelStates = []float64{family[row.Family]}
		if row.Split != "missing-primary" {
			sensor.ChannelStates = append(sensor.ChannelStates, row.First, row.Second)
		}
		if row.Noise != nil {
			sensor.ChannelStates = append(sensor.ChannelStates, *row.Noise)
		}
		if row.Extra != nil {
			sensor.ChannelStates = append(sensor.ChannelStates, *row.Extra)
		}
		return sensor
	}
	if row.Split != "missing-primary" {
		sensor.Fields = append(sensor.Fields, idtField("sample-1", row.Family+"/sample-1", row.First))
		if row.Task == "order" {
			sensor.Fields = append(sensor.Fields, idtField("sample-2", row.Family+"/sample-2", row.Second))
		}
	}
	if !isolated && row.Noise != nil {
		sensor.Fields = append(sensor.Fields, idtField("auxiliary", "auxiliary", *row.Noise))
	}
	if !isolated && row.Extra != nil {
		sensor.Fields = append(sensor.Fields, idtField("new-auxiliary", "new-auxiliary", *row.Extra))
	}
	return sensor
}

func idtObservation(t *testing.T, r *BrainRuntime, sensor SensorObservation) CognitiveInterpretation {
	t.Helper()
	out, err := r.ProcessSensorObservation(sensor)
	s1Check(t, err)
	return out
}

func idtPopulation(out CognitiveInterpretation) []k.NodeID {
	var ids []k.NodeID
	for _, population := range out.GroundedRepresentations {
		for _, id := range population.Population {
			if !slices.Contains(ids, id) {
				ids = append(ids, id)
			}
		}
	}
	return ids
}

func idtEducation(t *testing.T, r *BrainRuntime, row idtCase, at time.Time, arm string) map[string]any {
	t.Helper()
	flat, guided := arm == "H", arm == "C" || arm == "E" || arm == "F"
	input := idtCue(row, at, row.ID, arm == "C" || arm == "E", flat)
	output := idtSensor(row.ID+"/outcome", at.Add(idtStep))
	output.Source, output.SessionID = input.Source, input.SessionID
	actual := row.Expected
	if arm == "E" {
		actual = -actual
	}
	if flat {
		output.ChannelStates = []float64{.83 * actual}
	} else {
		output.Fields = []SensorField{idtField("relay", idtOutcome, .83*actual)}
	}
	before := idtObservation(t, r, input)
	after := idtObservation(t, r, output)
	if guided {
		_, err := r.LearnExperience(learning.Experience{
			NeuralSequence: [][]k.NodeID{idtPopulation(before), idtPopulation(after)},
			ExperienceID:   row.ID, EpisodeID: row.ID, IndependenceGroup: row.ID,
			Source: "paired-instrument-demonstration", Weight: .8, Confidence: .8, Reliability: 1,
		}, output.Timestamp)
		s1Check(t, err)
	}
	return map[string]any{"cue": input, "consequence": output, "cue_bindings": before.GroundedRepresentations,
		"outcome_bindings": after.GroundedRepresentations, "native_prior": before.Answer, "explicit_pair": guided}
}

func idtReadout(r *BrainRuntime, outcomeKind string, flat bool) map[string]float64 {
	if flat {
		return discoveryMeasuredPopulations(r)
	}
	values := map[string]float64{}
	for _, p := range r.brain.ProjectionPopulations {
		if p.Scope == nil || p.Scope.Modality != idtModality || p.Scope.Field != outcomeKind || len(p.Prototype) != 1 {
			continue
		}
		ids := make([]k.NodeID, 0, len(p.Units))
		for _, u := range p.Units {
			ids = append(ids, u.NodeID)
		}
		values[discoveryKey(ids)] = p.Prototype[0]
	}
	return values
}

type idtProbe struct {
	ID, Split, Mode     string
	Expected            float64
	Predicted           *float64
	Cue, Output         []k.NodeID
	Bindings            []k.SensoryFieldBinding
	Activations         map[k.NodeID]float64
	PatternSupport      map[k.NodeID]float64
	MatchedPatterns     int
	ExperienceWitnesses int
	RevisionDelta       uint64
	Microsteps          uint64
	ExternalCycles      int
	V6Reads             int
	LatencyNS           int64
	AnswerStatus        AnswerStatus
	Assessment          *k.PredictionAssessment
	Composition         *k.CompositionReadout
	Recommendation      *Recommendation
}

func idtProbeSensor(t *testing.T, r *BrainRuntime, sensor SensorObservation, measured map[string]float64) idtProbe {
	t.Helper()
	prior, micro := r.LastSequence(), r.activation.Microsteps()
	begin := time.Now()
	out := idtObservation(t, r, sensor)
	elapsed := time.Since(begin).Nanoseconds()
	cue := idtPopulation(out)
	witnesses := 0
	if witness := r.activation.SnapshotState().ObservationPrediction; witness != nil {
		witnesses = len(witness.Patterns)
	}
	// This re-reads ordered pattern support without supplying evidence to the
	// runtime. The selected population and any recommendation were captured above.
	channels := r.brain.Patterns.PredictRecurrent(&k.ObservationTrace{Stimulus: [][]k.NodeID{cue}}, nil, sensor.Timestamp)
	probe := idtProbe{ID: sensor.SampleID, Cue: cue, Bindings: out.SensorBindings,
		Output: out.Answer.NodeIDs, Activations: out.State.Activations, PatternSupport: channels.Support,
		MatchedPatterns: len(channels.Credit), ExperienceWitnesses: witnesses,
		RevisionDelta: r.LastSequence() - prior, Microsteps: r.activation.Microsteps() - micro,
		ExternalCycles: 1, LatencyNS: elapsed, AnswerStatus: out.Answer.Status, Assessment: out.Answer.PredictionAssessment,
		Composition: out.Composition, Recommendation: out.Recommendation,
	}
	if probe.RevisionDelta != 1 {
		t.Fatalf("%s: got %d revisions for one sensor cycle", probe.ID, probe.RevisionDelta)
	}
	if out.Composition != nil {
		probe.V6Reads = 1
	}
	if value, ok := measured[discoveryKey(probe.Output)]; ok {
		probe.Predicted = &value
	}
	return probe
}

type idtCounts struct {
	Total, Released, Correct, Uninterpreted, Recommendations, V6Reads, PatternCues int
	MedianMicros                                                                   float64
	MAE                                                                            *float64
}

func idtSummarize(rows []idtProbe, tolerance float64, binary bool) map[string]*idtCounts {
	groups := map[string]*idtCounts{}
	timing := map[string][]int64{}
	sums := map[string]float64{}
	for _, row := range rows {
		g := groups[row.Split]
		if g == nil {
			g = new(idtCounts)
			groups[row.Split] = g
		}
		g.Total++
		g.V6Reads += row.V6Reads
		timing[row.Split] = append(timing[row.Split], row.LatencyNS)
		if row.MatchedPatterns > 0 {
			g.PatternCues++
		}
		if row.AnswerStatus == AnswerUninterpreted {
			g.Uninterpreted++
		}
		if row.Recommendation != nil {
			g.Recommendations++
		}
		if row.Predicted == nil {
			continue
		}
		g.Released++
		errorValue := math.Abs(*row.Predicted - row.Expected)
		sums[row.Split] += errorValue
		if (binary && *row.Predicted*row.Expected > 0) || (!binary && errorValue <= tolerance) {
			g.Correct++
		}
	}
	for split, group := range groups {
		times := timing[split]
		slices.Sort(times)
		group.MedianMicros = float64(times[len(times)/2]) / 1e3
		if group.Released > 0 {
			mean := sums[split] / float64(group.Released)
			group.MAE = &mean
		}
	}
	return groups
}

func idtReadPanel(t *testing.T, r *BrainRuntime, rows []idtCase, mode string, flat bool) []idtProbe {
	t.Helper()
	at := r.nowLocked().Add(time.Second)
	measured := idtReadout(r, idtOutcome, flat)
	result := make([]idtProbe, 0, len(rows))
	for _, row := range rows {
		sensor := idtCue(row, at, "probe/"+row.ID, false, flat)
		p := idtProbeSensor(t, r, sensor, measured)
		p.Expected, p.Split, p.Mode = .83*row.Expected, row.Split, mode
		result = append(result, p)
		at = at.Add(time.Second)
	}
	return result
}

func idtPath(cfg idtConfig, arm string) string {
	return filepath.Join(cfg.Out, arm, "final.json")
}

func idtWritePanel(t *testing.T, path string, rows []idtProbe, tolerance float64, binary bool) {
	t.Helper()
	s1Write(t, path, map[string]any{"summary": idtSummarize(rows, tolerance, binary), "traces": rows})
}

func TestHorizonInformationInitial(t *testing.T) {
	cfg := idtSetup(t)
	for _, fixture := range []struct{ name, path string }{{"candidate", cfg.Parent}, {"comparison", cfg.DiscoveryStart}} {
		if fixture.path == "" {
			continue
		}
		for _, flat := range []bool{true, false} {
			r := uncaLoad(t, fixture.path)
			p := idtReadPanel(t, r, cfg.Panel.Audit, fixture.name, flat)
			idtWritePanel(t, filepath.Join(cfg.Out, fmt.Sprintf("initial-%s-flat-%t.json", fixture.name, flat)), p, 0, true)
		}
	}
	if cfg.DiscoveryStart != "" && cfg.Phase1WAL != "" {
		s1Write(t, filepath.Join(cfg.Out, "prior-phase1-wal-replay.json"), phase2Replay(t, cfg.DiscoveryStart, cfg.Parent, cfg.Phase1WAL))
	}
}

func TestHorizonInformationTrain(t *testing.T) {
	cfg := idtSetup(t)
	for _, arm := range []string{"B", "C", "D", "E", "F", "H"} {
		t.Run(arm, func(t *testing.T) {
			r := uncaLoad(t, cfg.Parent)
			dir := filepath.Join(cfg.Out, arm)
			walPath := filepath.Join(dir, "education.wal")
			wal := creditOpen(t, walPath, r)
			trace := phase3Trace(t, filepath.Join(dir, "education.jsonl"))
			final := idtPath(cfg, arm)
			at := r.nowLocked().Add(time.Second)
			startIndex, totalTime := 0, int64(0)
			stages := map[int]any{}
			for _, count := range cfg.Panel.Stages {
				for _, row := range cfg.Panel.Train[startIndex:count] {
					begin := time.Now()
					trainingArm := arm
					if arm == "B" {
						// Run full factual presentations only on this disposable state.
						trainingArm = "D"
					}
					entry := idtEducation(t, r, row, at, trainingArm)
					totalTime += time.Since(begin).Nanoseconds()
					s1Check(t, trace.Encode(entry))
					at = at.Add(idtStep * 2)
				}
				startIndex = count
				discoveryCheckpoint(t, r, final, at)
				probePath := final
				if arm == "B" {
					probePath = cfg.Parent
				}
				traces := idtReadPanel(t, uncaLoad(t, probePath), cfg.Panel.Development, arm, arm == "H")
				stages[count] = map[string]any{"inventory": discoveryInventory(r, final), "learn_ns": totalTime,
					"development": idtSummarize(traces, 0, true)}
				idtWritePanel(t, filepath.Join(dir, fmt.Sprintf("development-%03d.json", count)), traces, 0, true)
				t.Logf("arm %s stage %d saved", arm, count)
			}
			r.SetEventLog(nil)
			s1Check(t, wal.Close())
			s1Write(t, filepath.Join(dir, "stages.json"), stages)
			s1Write(t, filepath.Join(dir, "replay.json"), phase2Replay(t, cfg.Parent, final, walPath))
		})
	}
}

func idtCut(r *BrainRuntime, parent *BrainRuntime, limit int) [2]int {
	var cut [2]int
	old := map[k.PatternID]bool{}
	for _, p := range parent.brain.Patterns.All() {
		old[p.ID] = true
	}
	for _, p := range r.brain.Patterns.All() {
		if old[p.ID] || p.Weight == 0 {
			continue
		}
		p.Weight, p.Confidence = 0, 0
		cut[0]++
		if cut[0] == limit {
			return cut
		}
	}
	targets := map[k.NodeID]bool{}
	for _, population := range r.brain.ProjectionPopulations {
		if population.Scope != nil && population.Scope.Modality == idtModality && population.Scope.Field == idtOutcome {
			for _, u := range population.Units {
				targets[u.NodeID] = true
			}
		}
	}
	for _, node := range r.brain.Registry.Nodes() {
		if parent.brain.Registry.GetByID(node.ID) != nil {
			continue
		}
		for _, syn := range node.OutboundAll() {
			if !syn.Inhibitory && targets[syn.TargetID] && syn.Dynamic.Weight > 0 {
				syn.Dynamic.Weight, syn.Weight = 0, 0
				cut[1]++
			}
		}
	}
	return cut
}

func TestHorizonInformationHeld(t *testing.T) {
	cfg := idtSetup(t)
	for _, arm := range []string{"A", "B", "C", "D", "E", "F", "G-single", "G", "H"} {
		t.Run(arm, func(t *testing.T) {
			path := cfg.Parent
			if arm != "A" && arm != "B" {
				path = idtPath(cfg, arm)
			}
			cutMode := arm == "G" || arm == "G-single"
			if cutMode {
				path = idtPath(cfg, "C")
			}
			r := uncaLoad(t, path)
			if cutMode {
				limit := 0
				if arm == "G-single" {
					limit = 1
				}
				cut := idtCut(r, uncaLoad(t, cfg.Parent), limit)
				s1Write(t, filepath.Join(cfg.Out, "cut-"+arm+".json"), cut)
			}
			rows := idtReadPanel(t, r, cfg.Panel.Held, arm, arm == "H")
			idtWritePanel(t, filepath.Join(cfg.Out, "held-"+arm+".json"), rows, 0, true)
		})
	}
}

const idtFlow = "heat-flow"

var idtThermalKinds = []string{"temperature-left", "temperature-right", "valve-aperture", "reservoir-volume-left", "reservoir-volume-right", "auxiliary-meter"}

func idtThermalFrame(row discoveryRow, at time.Time, outcome, flat bool) SensorObservation {
	values, id := row.Before, row.ID
	if outcome {
		values, id = row.After, row.ID+"/outcome"
	}
	if flat {
		return discoverySensor(id, row.ID, values, at)
	}
	s := idtSensor(id, at)
	s.Source, s.SessionID = "two-reservoir-exchange", row.ID
	if outcome {
		s.Fields = []SensorField{idtField("flow", idtFlow, values[0])}
		return s
	}
	for i, value := range values {
		s.Fields = append(s.Fields, idtField(idtThermalKinds[i], idtThermalKinds[i], value))
	}
	return s
}

func idtThermalPanel(t *testing.T, r *BrainRuntime, rows []discoveryRow, flat bool) []idtProbe {
	t.Helper()
	at := r.nowLocked().Add(time.Second)
	measured := idtReadout(r, idtFlow, flat)
	trace := make([]idtProbe, 0, len(rows))
	for _, row := range rows {
		sensor := idtThermalFrame(row, at, false, flat)
		sensor.SampleID, sensor.SessionID, sensor.Source = "transfer/"+row.ID, "transfer/"+row.ID, "transfer/"+row.ID
		p := idtProbeSensor(t, r, sensor, measured)
		p.Expected, p.Split = row.After[0], row.Group
		trace = append(trace, p)
		at = at.Add(time.Second)
	}
	return trace
}

func TestHorizonInformationTransfer(t *testing.T) {
	cfg := idtSetup(t)
	test := append(slices.Clone(discoveryPanel(t, "held")), cfg.Panel.Transfer...)
	training := discoveryPanel(t, "training")
	seen := discoveryPanel(t, "observed-anchors")
	meters := discoveryPanel(t, "interventions")
	all := append(slices.Clone(test), seen...)
	all = append(all, meters...)
	// Repeat the matched historical inference order with its verified input WAL.
	archived := uncaLoad(t, cfg.Parent)
	rows := append(slices.Clone(discoveryPanel(t, "held")), seen...)
	rows = append(rows, meters...)
	historical := discoveryReadPanel(t, archived, rows, archived.nowLocked().Add(2*time.Second))
	s1Write(t, filepath.Join(cfg.Out, "historical-discovery-reproduction.json"), map[string]any{
		"score": discoveryScoreRows(historical, cfg.Panel.ThermalTolerance), "traces": historical,
	})

	for _, education := range []bool{false, true} {
		// Start from the pre-Discovery bcbfad6 checkpoint for the matched
		// historical control. The education comparison starts from the IDT
		// controls below, which share the same Phase I factual checkpoint.
		path := cfg.Parent
		if education {
			path = idtPath(cfg, "C")
		}
		for _, flat := range []bool{true, false} {
			name := fmt.Sprintf("education-%t-flat-%t", education, flat)
			t.Run(name, func(t *testing.T) {
				dir := filepath.Join(cfg.Out, "transfer", name)
				r := uncaLoad(t, path)
				walPath := filepath.Join(dir, "experience.wal")
				wal := creditOpen(t, walPath, r)
				at := r.nowLocked().Add(time.Second)
				first := 0
				for _, count := range []int{10, 25, 50, 100, 200, 400} {
					for i, row := range training[first:count] {
						// Prefix sample IDs to distinguish re-exposure from the
						// already journaled Phase I factual observations.
						row.ID = fmt.Sprintf("return-%03d", first+i)
						idtObservation(t, r, idtThermalFrame(row, at, false, flat))
						idtObservation(t, r, idtThermalFrame(row, at.Add(idtStep), true, flat))
						at = at.Add(2 * time.Second)
					}
					final := filepath.Join(dir, "final.json")
					discoveryCheckpoint(t, r, final, at)
					if count < 400 {
						dev := idtThermalPanel(t, uncaLoad(t, final), discoveryPanel(t, "development"), flat)
						idtWritePanel(t, filepath.Join(dir, fmt.Sprintf("development-%03d.json", count)), dev, cfg.Panel.ThermalTolerance, false)
					} else {
						r.SetEventLog(nil)
						s1Check(t, wal.Close())
						s1Write(t, filepath.Join(dir, "wal-replay.json"), phase2Replay(t, path, final, walPath))
						result := idtThermalPanel(t, uncaLoad(t, final), all, flat)
						idtWritePanel(t, filepath.Join(dir, "held.json"), result, cfg.Panel.ThermalTolerance, false)
					}
					first = count
				}
			})
		}
	}
}

func TestHorizonInformationHistoricalReaders(t *testing.T) {
	cfg := idtSetup(t)
	fixtures := os.Getenv("HORIZON_IDT_HISTORICAL_FIXTURES")
	if fixtures == "" {
		t.Skip("requires authenticated historic numerical reader fixtures")
	}
	for _, item := range []struct {
		label, path string
	}{{"bcbfad6", cfg.DiscoveryStart}, {"10c7ae5", cfg.Parent}, {"guided", idtPath(cfg, "C")}} {
		r := uncaLoad(t, item.path)
		spec := dcHistoricalSpec(t, r, fixtures)
		e := thoughtEnv{s: spec, z: longZeroMask(t, spec, r)}
		rows := odMeasureRead(t, e, r, odStates(8372017, 32))
		order, distance := 0, 0
		for _, row := range rows {
			if math.Signbit(row.O) == math.Signbit(row.WantO) {
				order++
			}
			if math.Abs(row.D-row.WantD) <= .025 {
				distance++
			}
		}
		var visits NumericalExecution
		for _, reader := range []int{6, 4} {
			r.numericalRelationLocked(numericalInvocationLandmark, spec.Q[reader], r.nowLocked().Add(time.Second), &visits)
		}
		s1Write(t, filepath.Join(cfg.Out, "readers-"+item.label+".json"), map[string]any{
			"ordering": order, "distance": distance, "total": len(rows), "traces": rows,
			"phase3_invocation_bindings": visits.Relationships,
		})
	}
}

func TestHorizonInformationReproduce(t *testing.T) {
	cfg := idtSetup(t)
	evidence := os.Getenv("HORIZON_IDT_EVIDENCE")
	if evidence == "" {
		t.Skip("requires independently restored source and prior result")
	}
	after := filepath.Join(evidence, "C", "final.json")
	log := filepath.Join(evidence, "C", "education.wal")
	recovered := phase2Replay(t, cfg.Parent, after, log)

	var prior struct{ Traces []idtProbe }
	phase2Read(t, filepath.Join(evidence, "held-C.json"), &prior)
	next := idtReadPanel(t, uncaLoad(t, after), cfg.Panel.Held, "C", false)
	for i := range prior.Traces {
		prior.Traces[i].LatencyNS = 0
	}
	for i := range next {
		next[i].LatencyNS = 0
	}
	want, got := k.NativeDigest(prior.Traces), k.NativeDigest(next)
	if want != got {
		t.Fatalf("held release/representation traces differ: %s != %s", want, got)
	}
	s1Write(t, filepath.Join(cfg.Out, "reproduced.json"), map[string]any{
		"cases": len(next), "trace_sha256": want, "wal_replay": recovered,
	})
}

const idtContextOutput = "context-relay"

func idtContextFrame(id string, at time.Time, goal int, color, volume float64, demo bool) SensorObservation {
	s := idtSensor(id, at)
	if goal != 0 {
		s.Fields = append(s.Fields, idtField("operator-request", "operator-request", .82*float64(goal)))
	}
	if !demo || goal < 0 {
		s.Fields = append(s.Fields, idtField("reflectance", "reflectance/sample-1", color))
	}
	if !demo || goal > 0 {
		s.Fields = append(s.Fields, idtField("volume", "volume/sample-1", volume))
	}
	return s
}

func TestHorizonInformationContext(t *testing.T) {
	cfg := idtSetup(t)
	base := idtPath(cfg, "C")
	dir := filepath.Join(cfg.Out, "context-education")
	walPath := filepath.Join(dir, "education.wal")
	r := uncaLoad(t, base)
	wal := creditOpen(t, walPath, r)
	at := r.nowLocked().Add(time.Second)
	trace := phase3Trace(t, filepath.Join(dir, "education.jsonl"))
	for i := 0; i < 32; i++ {
		goal := []int{-1, 1}[i%2]
		value := []float64{-.72, .72}[(i/2)%2]
		id := fmt.Sprintf("context-demonstration-%02d", i)
		frame := idtContextFrame(id, at, goal, value, value, true)
		answer := idtObservation(t, r, frame)
		out := idtSensor(id+"/outcome", at.Add(idtStep))
		out.Source, out.SessionID = frame.Source, frame.SessionID
		out.Fields = []SensorField{idtField("context-relay", idtContextOutput, math.Copysign(.83, value))}
		observed := idtObservation(t, r, out)
		_, err := r.LearnExperience(learning.Experience{
			NeuralSequence: [][]k.NodeID{idtPopulation(answer), idtPopulation(observed)},
			ExperienceID:   id, EpisodeID: id, IndependenceGroup: id,
			Source: "virtual-operator-demonstration", Weight: .8, Confidence: .8, Reliability: 1,
		}, out.Timestamp)
		s1Check(t, err)
		s1Check(t, trace.Encode(map[string]any{"request": frame, "observation": out}))
		at = at.Add(2 * idtStep)
	}
	final := filepath.Join(dir, "final.json")
	discoveryCheckpoint(t, r, final, at)
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	s1Write(t, filepath.Join(dir, "replay.json"), phase2Replay(t, base, final, walPath))
	for _, state := range []struct{ label, path string }{{"parent", base}, {"educated", final}} {
		probe := uncaLoad(t, state.path)
		measured := idtReadout(probe, idtContextOutput, false)
		stamp := probe.nowLocked().Add(time.Second)
		var records []idtProbe
		correctPairs := 0
		for i := 0; i < 96; i++ {
			// Frozen pair: same two raw measurements under different instructions.
			color := math.Copysign(.61+.002*float64(i%32), float64(2*(i%2)-1))
			volume := -color
			correct := 0
			goals := []int{-1, 1}
			if i >= 32 {
				goals = []int{0}
			}
			for _, goal := range goals {
				id := fmt.Sprintf("context-case-%02d-%d", i, goal)
				observation := idtContextFrame(id, stamp, goal, color, volume, false)
				row := idtProbeSensor(t, probe, observation, measured)
				row.Split = "goal-switch"
				if goal < 0 {
					row.Expected = math.Copysign(.83, color)
				} else if goal > 0 {
					row.Expected = math.Copysign(.83, volume)
				} else {
					row.Split = "missing-goal"
				}
				if row.Predicted != nil && *row.Predicted*row.Expected > 0 {
					correct++
				}
				records = append(records, row)
				stamp = stamp.Add(time.Second)
			}
			if correct == 2 {
				correctPairs++
			}
		}
		s1Write(t, filepath.Join(dir, state.label+".json"), map[string]any{
			"both_correct": correctPairs, "pairs": 32, "summary": idtSummarize(records, 0, true), "traces": records,
		})
	}
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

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

const discoveryStep = 100 * time.Millisecond

type discoveryRow struct {
	ID, Group     string
	Before, After []float64
}

type discoveryProtocol struct {
	Stages       []int
	Tolerance    float64
	MinimumHeld  float64 `json:"minimum_held_accuracy"`
	MinAdvantage float64 `json:"minimum_accuracy_advantage"`
	MinDrop      float64 `json:"minimum_ablation_drop"`
	MinResponse  float64 `json:"minimum_relevant_response"`
	MinInvariant float64 `json:"minimum_meter_invariance"`
}

type discoveryData struct {
	dir, parent string
	protocol    discoveryProtocol
}

func discoverySetup(t *testing.T) discoveryData {
	t.Helper()
	out, base := os.Getenv("HORIZON_DISCOVERY_OUT"), os.Getenv("HORIZON_DISCOVERY_BASE")
	if out == "" || base == "" {
		t.Skip("requires a verified bcbfad6 raw or edge checkpoint")
	}
	s1Check(t, os.MkdirAll(out, 0700))
	d := discoveryData{dir: out, parent: base}
	phase2Read(t, filepath.Join(os.Getenv("HORIZON_DISCOVERY_PROTOCOL"), "protocol.json"), &d.protocol)
	return d
}

func discoveryPanel(t *testing.T, name string) []discoveryRow {
	t.Helper()
	var rows []discoveryRow
	phase2Read(t, filepath.Join(os.Getenv("HORIZON_DISCOVERY_PROTOCOL"), name+".json"), &rows)
	return rows
}

func discoverySensor(id, episode string, channels []float64, at time.Time) SensorObservation {
	return SensorObservation{
		ChannelStates: channels, Confidence: 1, SampleID: id, SessionID: episode,
		Source: "two-reservoir-exchange", Modality: "simulator", Timestamp: at,
		Provenance: SensorProvenance{Adapter: "reservoir-instrument-frame-v1"},
	}
}

func discoveryObserve(t *testing.T, r *BrainRuntime, row discoveryRow, donor discoveryRow, at time.Time, ordered bool) (CognitiveInterpretation, CognitiveInterpretation) {
	t.Helper()
	before, err := r.ProcessSensorObservation(discoverySensor(row.ID+"/before", row.ID, row.Before, at))
	s1Check(t, err)
	afterAt := at.Add(discoveryStep)
	after, err := r.ProcessSensorObservation(discoverySensor(row.ID+"/after", row.ID, donor.After, afterAt))
	s1Check(t, err)
	if ordered {
		// Diagnostic only: submit the complete empirical sequence to L1.
		// Neither population has a supplied semantic meaning or sensor mask.
		_, err = r.LearnExperience(learning.Experience{
			NeuralSequence: [][]k.NodeID{before.GroundedRepresentations[0].Population, after.GroundedRepresentations[0].Population},
			ExperienceID:   row.ID, EpisodeID: row.ID, IndependenceGroup: row.ID,
			Source: "paired-instrument-frames", Weight: .8, Confidence: .8, Reliability: 1,
		}, afterAt)
		s1Check(t, err)
	}
	return before, after
}

type discoveryPrediction struct {
	ID, Group            string
	Expected             float64
	Predicted            *float64
	Cue, Result          []k.NodeID
	CognitiveCycles      int
	RevisionDelta        uint64
	Microsteps           uint64
	AssociationWitnesses int
	LatencyNS            int64
	AllocatedBytes       uint64
	V6ReadCalls          int
	Source               string
	PredictionError      float64
	Confidence, Unknown  float64
	V6                   *k.CompositionReadout
	Assessment           *k.PredictionAssessment
}

type discoveryScore struct {
	Total, Released, Correct         int
	MeanAbsoluteError                *float64
	MeanUnknown                      float64
	MeanAllocatedBytes, MedianMicros float64
	ByGroup                          map[string][3]int
}

func discoveryScoreRows(rows []discoveryPrediction, tolerance float64) discoveryScore {
	s := discoveryScore{Total: len(rows), ByGroup: map[string][3]int{}}
	times := make([]int64, 0, len(rows))
	absError := 0.0
	for _, p := range rows {
		group := s.ByGroup[p.Group]
		group[0]++
		s.MeanUnknown += p.Unknown
		s.MeanAllocatedBytes += float64(p.AllocatedBytes)
		times = append(times, p.LatencyNS)
		if p.Predicted != nil {
			s.Released++
			group[1]++
			e := math.Abs(*p.Predicted - p.Expected)
			absError += e
			if e <= tolerance {
				s.Correct++
				group[2]++
			}
		}
		s.ByGroup[p.Group] = group
	}
	if s.Released > 0 {
		value := absError / float64(s.Released)
		s.MeanAbsoluteError = &value
	}
	if s.Total > 0 {
		s.MeanUnknown /= float64(s.Total)
		s.MeanAllocatedBytes /= float64(s.Total)
		slices.Sort(times)
		s.MedianMicros = float64(times[len(times)/2]) / 1000
	}
	return s
}

func discoveryKey(ids []k.NodeID) string {
	ids = slices.Clone(ids)
	slices.Sort(ids)
	return fmt.Sprint(ids)
}

func discoveryMeasuredPopulations(r *BrainRuntime) map[string]float64 {
	out := make(map[string]float64)
	for _, p := range r.brain.ProjectionPopulations {
		// The existing flat codec stores a 8-value vector for a one-channel
		// meter frame. Recover that coordinate only from a selected population.
		// The evaluator never compares cue variables or reranks results.
		if p.Scope != nil || p.Domain != "" || len(p.Prototype) != 8 || p.Prototype[1] != 1.0/64 {
			continue
		}
		ids := make([]k.NodeID, 0, len(p.Units))
		for _, u := range p.Units {
			ids = append(ids, u.NodeID)
		}
		out[discoveryKey(ids)] = p.Prototype[2]
	}
	return out
}

func discoveryReadPanel(t *testing.T, r *BrainRuntime, rows []discoveryRow, at time.Time) []discoveryPrediction {
	t.Helper()
	measured := discoveryMeasuredPopulations(r)
	predictions := make([]discoveryPrediction, 0, len(rows))
	for i, row := range rows {
		stamp := at.Add(time.Duration(i) * 2 * time.Second)
		sensor := discoverySensor(row.ID, row.ID, row.Before, stamp)
		raw, err := sensor.NeuralVector()
		s1Check(t, err)
		// This is the same native projection as the flat sensor adapter.
		// Evaluation sends only the cue. No after frame enters cognition.
		projection, err := r.brain.ProjectVectorPopulationWithDynamicsAt(raw, GroundingThreshold, 4, stamp, r.dynamicsEncoding, nil)
		s1Check(t, err)
		ids := make([]k.NodeID, 0, len(projection.Units))
		for _, unit := range projection.Units {
			ids = append(ids, unit.NodeID)
		}
		previous := r.LastSequence()
		steps := r.activation.Microsteps()
		start := time.Now()
		bytes := propAlloc()
		result, err := r.CognitiveProcess(Event{ID: "probe/" + row.ID, EpisodeID: row.ID, Cycles: 1, ResetContext: true,
			Timestamp: stamp, Source: sensor.Source, Modality: sensor.Modality,
			StimulusNodeIDs: ids})
		ns, alloc := time.Since(start).Nanoseconds(), propAlloc()-bytes
		s1Check(t, err)
		a := result.PredictionAssessment
		entry := discoveryPrediction{ID: row.ID, Group: row.Group, Expected: row.After[0],
			Cue: ids, CognitiveCycles: 1, RevisionDelta: result.Sequence - previous, Microsteps: r.activation.Microsteps() - steps,
			LatencyNS: ns, AllocatedBytes: alloc, PredictionError: result.PredictionError, Unknown: 1,
			Assessment: a, V6: result.Composition}
		if result.Composition != nil {
			entry.V6ReadCalls = 1
		}
		if witness := r.activation.SnapshotState().ObservationPrediction; witness != nil {
			entry.AssociationWitnesses = len(witness.Patterns)
		}
		if a != nil {
			entry.Result, entry.Confidence, entry.Unknown = a.NodeIDs, a.Confidence, a.UnknownProbability
			if v, ok := measured[discoveryKey(a.NodeIDs)]; ok {
				entry.Predicted = &v
				entry.Source = "native-assessment-meter-population"
			}
		}
		predictions = append(predictions, entry)
	}
	return predictions
}

func discoveryInventory(r *BrainRuntime, path string) map[string]any {
	nodes := r.brain.Registry.Nodes()
	synapses := 0
	for _, n := range nodes {
		synapses += len(n.OutboundAll())
	}
	st, err := os.Stat(path)
	if err != nil {
		panic(err)
	}
	v6 := r.brain.BrainState.NResolution
	return map[string]any{"units": len(nodes), "synapses": synapses, "patterns": len(r.brain.Patterns.All()),
		"heads": len(v6.Heads), "features": len(v6.Features), "bytes": st.Size(), "revision": r.LastSequence(),
		"v6_topology_sha256": k.NativeDigest(v6), "projection_populations": len(r.brain.ProjectionPopulations)}
}

func discoveryCheckpoint(t *testing.T, r *BrainRuntime, path string, at time.Time) {
	t.Helper()
	wal := r.eventLog
	r.SetEventLog(nil)
	heatCheckpoint(t, r, path, at)
	r.SetEventLog(wal)
}

func discoveryStagePath(d discoveryData, arm string, stage int) string {
	return filepath.Join(d.dir, arm, fmt.Sprintf("stage-%03d.json", stage))
}

func discoveryArm(t *testing.T, d discoveryData, training, dev, anchors []discoveryRow, arm string) int {
	t.Helper()
	r := uncaLoad(t, d.parent)
	base := r.nowLocked()
	dir := filepath.Join(d.dir, arm)
	wal := creditOpen(t, filepath.Join(dir, "education.wal"), r)
	trace := phase3Trace(t, filepath.Join(dir, "education.jsonl"))
	metrics := make(map[int]any)
	stageIndex := 0
	learnNS := int64(0)
	learnBytes := uint64(0)
	last := d.protocol.Stages[len(d.protocol.Stages)-1]
	reached := 0
	for n := 0; n <= last; n++ {
		at := base.Add(time.Duration(2*n+1) * time.Second)
		if n > 0 {
			row := training[n-1]
			donor := row
			if arm == "D" {
				// Every stage boundary is a multiple of five. Each block
				// preserves the exact outcome marginal at every scored stage.
				start := (n - 1) / 5 * 5
				donor = training[start+(n-1-start+3)%5]
			}
			begin, allocation := time.Now(), propAlloc()
			p, q := discoveryObserve(t, r, row, donor, at, arm == "L1")
			learnNS += time.Since(begin).Nanoseconds()
			learnBytes += propAlloc() - allocation
			s1Check(t, trace.Encode(map[string]any{"id": row.ID, "outcome_donor": donor.ID, "cue": p.GroundedRepresentations,
				"outcome": q.GroundedRepresentations, "before_answer": p.Answer, "before_error": p.State.PredictionError,
				"after_error": q.State.PredictionError, "after_unknown": q.Answer.Uncertainty.Level}))
		}
		if n != d.protocol.Stages[stageIndex] {
			continue
		}
		stageTime := at.Add(discoveryStep)
		path := discoveryStagePath(d, arm, n)
		discoveryCheckpoint(t, r, path, stageTime)
		exposed := path
		if arm == "B" {
			// Full input exposure is executed and journaled on a disposable
			// runtime. Its learned state is excluded from evaluation.
			exposed = d.parent
		}
		got := discoveryReadPanel(t, uncaLoad(t, exposed), append(slices.Clone(dev), anchors...), stageTime.Add(time.Second))
		score := discoveryScoreRows(got, d.protocol.Tolerance)
		metrics[n] = map[string]any{"inventory": discoveryInventory(r, path), "training_ns_cumulative": learnNS,
			"allocated_bytes_cumulative": learnBytes, "development_and_anchors": score}
		s1Write(t, filepath.Join(dir, fmt.Sprintf("development-%03d.json", n)), got)
		s1Write(t, filepath.Join(dir, "learning.json"), metrics)
		reached = n
		t.Logf("arm=%s stage=%d development=%v", arm, n, score.ByGroup)
		stageIndex++
		if arm == "C" && float64(score.ByGroup["development"][2])/float64(len(dev)) >= d.protocol.MinimumHeld {
			break
		}
		if n < last {
			uncaCompress(t, path)
		}
	}
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	if reached > 0 {
		s1Write(t, filepath.Join(dir, "replay.json"), phase2Replay(t, d.parent, discoveryStagePath(d, arm, reached), filepath.Join(dir, "education.wal")))
	}
	return reached
}

func discoveryCut(r *BrainRuntime, justOne bool) int {
	outcomeNodes := make(map[k.NodeID]bool)
	for _, p := range r.brain.ProjectionPopulations {
		if p.Scope == nil && p.Domain == "" && len(p.Prototype) == 8 && p.Prototype[1] == 1.0/64 {
			for _, u := range p.Units {
				outcomeNodes[u.NodeID] = true
			}
		}
	}
	count := 0
	for _, p := range r.brain.ProjectionPopulations {
		if p.Scope != nil || p.Domain != "" || len(p.Prototype) != 13 || p.Prototype[1] != 6.0/64 {
			continue
		}
		for _, u := range p.Units {
			for _, syn := range r.brain.Registry.GetByID(u.NodeID).OutboundAll() {
				if !syn.Inhibitory && outcomeNodes[syn.TargetID] && syn.Dynamic.Weight > 0 {
					syn.Dynamic.Weight, syn.Weight = 0, 0
					count++
					if justOne {
						return count
					}
				}
			}
		}
	}
	return count
}

func TestAutonomousKnowledgeDiscovery(t *testing.T) {
	d := discoverySetup(t)
	training := discoveryPanel(t, "training")
	dev, anchors := discoveryPanel(t, "development"), discoveryPanel(t, "observed-anchors")
	stages := map[string]int{}
	stages["C"] = discoveryArm(t, d, training, dev, anchors, "C")
	d.protocol.Stages = slices.DeleteFunc(d.protocol.Stages, func(n int) bool { return n > stages["C"] })
	for _, arm := range []string{"B", "D", "L1"} {
		stages[arm] = discoveryArm(t, d, training, dev, anchors, arm)
	}
	s1Write(t, filepath.Join(d.dir, "selected-stages.json"), stages)
}

func TestAutonomousKnowledgeDiscoveryReproduce(t *testing.T) {
	d := discoverySetup(t)
	stage := discoveryArm(t, d, discoveryPanel(t, "training"), discoveryPanel(t, "development"),
		discoveryPanel(t, "observed-anchors"), "C")
	factual := uncaLoad(t, discoveryStagePath(d, "C", stage))
	rows := append(discoveryPanel(t, "held"), discoveryPanel(t, "observed-anchors")...)
	// Reproduce the same inference order as the primary record.
	rows = append(rows, discoveryPanel(t, "interventions")...)
	out := discoveryReadPanel(t, factual, rows, factual.nowLocked().Add(2*time.Second))
	s1Write(t, filepath.Join(d.dir, "evaluation-C.json"), out)
}

func TestAutonomousKnowledgeDiscoveryMatchedControl(t *testing.T) {
	d := discoverySetup(t)
	var stages map[string]int
	phase2Read(t, filepath.Join(d.dir, "selected-stages.json"), &stages)
	d.protocol.Stages = slices.DeleteFunc(d.protocol.Stages, func(n int) bool { return n > stages["C"] })
	discoveryArm(t, d, discoveryPanel(t, "training"), discoveryPanel(t, "development"), discoveryPanel(t, "observed-anchors"), "D")
}

func TestAutonomousKnowledgeDiscoveryHeld(t *testing.T) {
	d := discoverySetup(t)
	var stages map[string]int
	phase2Read(t, filepath.Join(d.dir, "selected-stages.json"), &stages)
	held := discoveryPanel(t, "held")
	anchors := discoveryPanel(t, "observed-anchors")
	interventions := discoveryPanel(t, "interventions")
	cases := append(append(slices.Clone(held), anchors...), interventions...)
	factual := discoveryStagePath(d, "C", stages["C"])
	stamp := uncaLoad(t, factual).nowLocked().Add(2 * time.Second)
	scores := map[string]any{}
	parentTime := uncaLoad(t, d.parent).nowLocked()
	for _, arm := range []string{"A", "B", "C", "D", "L1", "F-one", "F-all", "F-recall"} {
		path := d.parent
		switch arm {
		case "C", "D", "L1":
			path = discoveryStagePath(d, arm, stages[arm])
		case "F-one", "F-all", "F-recall":
			path = factual
		}
		probe := uncaLoad(t, path)
		cuts := 0
		if arm == "F-one" || arm == "F-all" {
			cuts = discoveryCut(probe, arm == "F-one")
		}
		removedTraces := 0
		if arm == "F-recall" {
			// Diagnostic on the clone: remove only the learned input/output
			// trace of this experiment, retaining native weights and V6.
			traces := probe.brain.BrainState.ExperienceTraces
			probe.brain.BrainState.ExperienceTraces = slices.DeleteFunc(traces, func(trace k.ExperienceTrace) bool {
				return trace.PreviousAt.After(parentTime)
			})
			removedTraces = len(traces) - len(probe.brain.BrainState.ExperienceTraces)
		}
		predictions := discoveryReadPanel(t, probe, cases, stamp)
		score := discoveryScoreRows(predictions, d.protocol.Tolerance)
		scores[arm] = map[string]any{"score": score, "cut_weights": cuts, "removed_traces": removedTraces}
		s1Write(t, filepath.Join(d.dir, "evaluation-"+arm+".json"), predictions)
		t.Logf("%s %v (%d weights cut)", arm, score.ByGroup, cuts)
	}
	s1Write(t, filepath.Join(d.dir, "held-summary.json"), scores)
}

func TestAutonomousKnowledgeDiscoveryNovelEvidence(t *testing.T) {
	d := discoverySetup(t)
	var stages map[string]int
	phase2Read(t, filepath.Join(d.dir, "selected-stages.json"), &stages)
	base := discoveryStagePath(d, "C", stages["C"])
	r := uncaLoad(t, base)
	path := filepath.Join(d.dir, "reversal")
	s1Check(t, os.MkdirAll(path, 0700))
	wal := creditOpen(t, filepath.Join(path, "experience.wal"), r)
	rows := discoveryPanel(t, "reversal")
	stamp := r.nowLocked()
	scores := map[string]any{}
	for n, row := range rows {
		if n%8 == 0 {
			cp := filepath.Join(path, fmt.Sprintf("stage-%03d.json", n))
			discoveryCheckpoint(t, r, cp, stamp.Add(time.Second))
			scores[fmt.Sprintf("before-%d", n)] = discoveryReadPanel(t, uncaLoad(t, cp), rows[:8], stamp.Add(2*time.Second))
			uncaCompress(t, cp)
		}
		stamp = stamp.Add(2 * time.Second)
		before, after := discoveryObserve(t, r, row, row, stamp, false)
		scores[row.ID] = map[string]any{"prior_answer": before.Answer, "outcome_error": after.State.PredictionError}
	}
	cp := filepath.Join(path, "stage-024.json")
	discoveryCheckpoint(t, r, cp, stamp.Add(time.Second))
	scores["after-24"] = discoveryReadPanel(t, uncaLoad(t, cp), rows[:8], stamp.Add(2*time.Second))
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	scores["replay"] = phase2Replay(t, base, cp, filepath.Join(path, "experience.wal"))
	s1Write(t, filepath.Join(path, "results.json"), scores)
}

var discoveryTaughtDomain = NumericalDomain{ID: 49157, StateDimensions: 2, StepNS: int64(discoveryStep)}

func discoveryTaughtFrame(row discoveryRow, at time.Time) NumericalFrame {
	// Positive control only. Human chooses the gradient and aperture and
	// declares the output meter. The plant's coefficient is never supplied.
	return NumericalFrame{Values: []float64{(row.Before[0] - row.Before[1]) / 2, row.Before[2]}, At: at}
}

func discoveryPositivePanel(t *testing.T, r *BrainRuntime, rows []discoveryRow, at time.Time, tolerance float64) []discoveryPrediction {
	t.Helper()
	out := make([]discoveryPrediction, 0, len(rows))
	for i, row := range rows {
		stamp := at.Add(time.Duration(i) * time.Second)
		in := numericalTransitionInput(discoveryTaughtDomain, 0, discoveryTaughtFrame(row, stamp), nil, nil, &tolerance)
		_, err := r.ObserveCompositionInput(CompositionPerception{ID: "positive/" + row.ID, Source: "explicit-gradient-aperture", Input: in}, stamp)
		s1Check(t, err)
		prior := r.LastSequence()
		steps := r.activation.Microsteps()
		begin, alloc := time.Now(), propAlloc()
		result, err := r.CognitiveProcess(Event{ID: "positive-probe/" + row.ID, Timestamp: stamp, EpisodeID: row.ID,
			Cycles: 1, ResetContext: true})
		ns, bytes := time.Since(begin).Nanoseconds(), propAlloc()-alloc
		s1Check(t, err)
		p := discoveryPrediction{ID: row.ID, Group: row.Group, Expected: row.After[0],
			CognitiveCycles: 1, RevisionDelta: result.Sequence - prior, Microsteps: r.activation.Microsteps() - steps, Unknown: 1, LatencyNS: ns, AllocatedBytes: bytes,
			V6ReadCalls: 1, V6: result.Composition, PredictionError: result.PredictionError, Source: "explicit-query-v6"}
		if result.Composition != nil && result.Composition.Accepted && result.Composition.NResolution != nil {
			p.Predicted = &result.Composition.NResolution.Value
			p.Confidence = result.Composition.Confidence
			// V6 yields a numeric error envelope, not L1 unknown mass.
		}
		out = append(out, p)
	}
	return out
}

func TestAutonomousKnowledgeDiscoveryPositiveTrain(t *testing.T) {
	d := discoverySetup(t)
	var stages map[string]int
	phase2Read(t, filepath.Join(d.dir, "selected-stages.json"), &stages)
	training, dev := discoveryPanel(t, "training"), discoveryPanel(t, "development")
	r := uncaLoad(t, d.parent)
	at := r.nowLocked()
	dir := filepath.Join(d.dir, "E")
	wal := creditOpen(t, filepath.Join(dir, "education.wal"), r)
	stats := make(map[int]any)
	commits := 0
	var final string
	fitRole := make(map[[2]float64]bool)
	for i, row := range training {
		keys := discoveryTaughtFrame(row, at).Values
		key := [2]float64{keys[0], keys[1]}
		if _, seen := fitRole[key]; !seen {
			fitRole[key] = i%5 < 3
		}
	}
	for _, n := range d.protocol.Stages {
		if n > stages["C"] {
			break
		}
		metrics := map[string]any{}
		if n > 0 {
			lesson := NumericalTransitionLesson{ID: fmt.Sprintf("discovery-positive-%03d", n),
				Domain: discoveryTaughtDomain, Output: 0, RequiredPrecision: &d.protocol.Tolerance}
			// V6 has a per-transaction bound. Use disjoint evidence roles and
			// the latest at most 100 episodes at each cumulative stage.
			seen := make(map[[2]float64]bool)
			for i := max(0, n-100); i < n; i++ {
				row := training[i]
				start := at.Add(time.Duration(i+1) * 2 * time.Second)
				before := discoveryTaughtFrame(row, start)
				key := [2]float64{before.Values[0], before.Values[1]}
				if seen[key] {
					continue
				}
				seen[key] = true
				obs := NumericalTransition{EpisodeID: row.ID, Before: before,
					After: NumericalFrame{Values: []float64{row.After[0], row.Before[2]}, At: start.Add(discoveryStep)}}
				if fitRole[key] {
					lesson.Fit = append(lesson.Fit, obs)
				} else {
					lesson.Check = append(lesson.Check, obs)
				}
			}
			stamp := at.Add(time.Duration(n+1) * 2 * time.Second)
			metrics["fit_rows"], metrics["check_rows"] = len(lesson.Fit), len(lesson.Check)
			exp, err := CompileNumericalTransitionTarget(lesson, stamp)
			s1Check(t, err)
			exp.TrainingOnly = true
			exp.Resolution.Proposal = &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: k.NSparsePrecisionResearchV1, PreserveShared: true}
			begin, alloc := time.Now(), propAlloc()
			_, receipt, err := r.LearnCompositionWithDiagnosis(exp, stamp)
			metrics["fit_ns"], metrics["allocated_bytes"] = time.Since(begin).Nanoseconds(), propAlloc()-alloc
			if err != nil {
				metrics["error"] = err.Error()
			} else {
				metrics["receipt"] = receipt
				if receipt != nil && receipt.Diagnosis.Committed {
					commits++
				}
			}
		}
		stamp := at.Add(time.Duration(n+1) * 2 * time.Second)
		final = discoveryStagePath(d, "E", n)
		discoveryCheckpoint(t, r, final, stamp)
		metrics["inventory"] = discoveryInventory(r, final)
		preview := discoveryPositivePanel(t, uncaLoad(t, final), dev, stamp.Add(time.Second), d.protocol.Tolerance)
		metrics["development"] = discoveryScoreRows(preview, d.protocol.Tolerance)
		stats[n] = metrics
		t.Logf("E stage=%d development=%v error=%v", n, metrics["development"], metrics["error"])
		if n != stages["C"] {
			uncaCompress(t, final)
		}
	}
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	report := map[string]any{"stages": stats, "committed_updates": commits, "final": filepath.Base(final)}
	if r.LastSequence() > uncaLoad(t, d.parent).LastSequence() {
		report["replay"] = phase2Replay(t, d.parent, final, filepath.Join(dir, "education.wal"))
	}
	s1Write(t, filepath.Join(dir, "positive.json"), report)
}

func TestAutonomousKnowledgeDiscoveryPositiveHeld(t *testing.T) {
	d := discoverySetup(t)
	var final struct{ Final string }
	phase2Read(t, filepath.Join(d.dir, "E", "positive.json"), &final)
	r := uncaLoad(t, filepath.Join(d.dir, "E", final.Final))
	held := discoveryPanel(t, "held")
	predictions := discoveryPositivePanel(t, r, held, r.nowLocked().Add(time.Second), d.protocol.Tolerance)
	s1Write(t, filepath.Join(d.dir, "E", "held.json"), predictions)
	score := discoveryScoreRows(predictions, d.protocol.Tolerance)
	s1Write(t, filepath.Join(d.dir, "E", "held-summary.json"), score)
	t.Logf("explicit score=%v", score)
}

func TestAutonomousKnowledgeDiscoveryRetention(t *testing.T) {
	d := discoverySetup(t)
	u := uncaNumericalSetup(t)
	probeMode := os.Getenv("HORIZON_DISCOVERY_RETENTION_MODE")
	var spec creditProtocol
	var rows []creditCase
	creditInputs(t, "protocol", &spec)
	creditInputs(t, "held", &rows)
	check := func(label, path string) {
		t.Helper()
		r := uncaLoad(t, path)
		dir := filepath.Join(d.dir, "retention", label)
		s1Check(t, os.MkdirAll(dir, 0700))
		probe := u
		probe.study.p.out = dir
		stamp := r.nowLocked().Add(time.Second)
		dcHistoricalLoaded(t, r, u.study.historical, dir)
		pop := s1Pop(t, u.study.historical)
		pure := uncaLoad(t, path)
		metrics := map[string]any{
			"capability":        uncaRetentionAt(t, probe, path, "numeric", stamp),
			"ae":                map[string]any{"ad": e1Retention(t, path, pop), "e1": e1Measure(t, path, pop)},
			"heat_compensation": uncaNumericalScoreAt(t, u, path, u.rows(t, "held"), "discovery-retention", "compensation", stamp, nil),
			"credit_selection":  creditEval(t, u, pure, rows, spec.Tolerance, true, false, nil, spec.Tie),
		}
		s1Write(t, filepath.Join(dir, "retention.json"), metrics)
	}
	if probeMode == "baseline" {
		check("baseline", d.parent)
		return
	}
	var stages map[string]int
	phase2Read(t, filepath.Join(d.dir, "selected-stages.json"), &stages)
	base := discoveryStagePath(d, "C", stages["C"])
	check("immediate", base)
	r := uncaLoad(t, base)
	at := r.nowLocked()
	dir := filepath.Join(d.dir, "retention")
	wal := creditOpen(t, filepath.Join(dir, "context.wal"), r)
	phase2Advance(t, r, u.study.p.ports, "discovery-context-switch", at.Add(time.Second))
	context := filepath.Join(dir, "context.json")
	discoveryCheckpoint(t, r, context, at.Add(time.Second))
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	check("context", context)
	wal = creditOpen(t, filepath.Join(dir, "delay.wal"), r)
	phase2Advance(t, r, u.study.p.ports, "discovery-native-day-later", at.Add(24*time.Hour+time.Second))
	delayed := filepath.Join(dir, "delayed.json")
	discoveryCheckpoint(t, r, delayed, at.Add(24*time.Hour+time.Second))
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	check("delayed", delayed)
	s1Write(t, filepath.Join(dir, "replay.json"), map[string]any{
		"context": phase2Replay(t, base, context, filepath.Join(dir, "context.wal")),
		"delayed": phase2Replay(t, context, delayed, filepath.Join(dir, "delay.wal")),
	})
}

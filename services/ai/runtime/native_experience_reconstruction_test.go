//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

type reconstructionEdge struct {
	Source, Target     k.NodeID
	Weight, Confidence float64
	Frequency          int64
}

func reconstructionEdges(r *BrainRuntime) map[[2]k.NodeID]reconstructionEdge {
	edges := map[[2]k.NodeID]reconstructionEdge{}
	for _, unit := range r.brain.Registry.Nodes() {
		for _, synapse := range unit.OutboundAll() {
			if synapse != nil && !synapse.Inhibitory && synapse.Kind == "" {
				edges[[2]k.NodeID{unit.ID, synapse.TargetID}] = reconstructionEdge{unit.ID, synapse.TargetID, synapse.Weight, synapse.Confidence, synapse.Frequency}
			}
		}
	}
	return edges
}

func reconstructionDelta(r *BrainRuntime, before map[[2]k.NodeID]reconstructionEdge, old map[k.NodeID]bool) map[string]any {
	var added, crossing, changed []reconstructionEdge
	for key, edge := range reconstructionEdges(r) {
		if earlier, existed := before[key]; !existed {
			added = append(added, edge)
			if old[key[0]] != old[key[1]] {
				crossing = append(crossing, edge)
			}
		} else if earlier != edge {
			changed = append(changed, edge)
		}
	}
	order := func(a, b reconstructionEdge) int {
		if a.Source != b.Source {
			return int(a.Source - b.Source)
		}
		return int(a.Target - b.Target)
	}
	slices.SortFunc(added, order)
	slices.SortFunc(crossing, order)
	slices.SortFunc(changed, order)
	var nodes []k.NodeID
	for _, unit := range r.brain.Registry.Nodes() {
		if !old[unit.ID] {
			nodes = append(nodes, unit.ID)
		}
	}
	slices.Sort(nodes)
	return map[string]any{"nodes": nodes, "new_edges": added, "historical_crossings": crossing, "changed_edges": changed}
}

func reconstructionObserve(t *testing.T, r *BrainRuntime, id, field string, value float64, stamp time.Time) []k.NodeID {
	f := ctFrame(id, id, stamp, gapField(field, value))
	return idtPopulation(idtObservation(t, r, f))
}

func reconstructionLearn(t *testing.T, r *BrainRuntime, id, group string, cue, context, outcome []k.NodeID, at time.Time) {
	t.Helper()
	exp := learning.Experience{ExperienceID: id, Source: "calibrated-micro-panel", Modality: ctModality, ContradictionSet: group,
		IndependenceGroup: id, Reliability: 1, Weight: .8, Confidence: .8, NeuralSequence: [][]k.NodeID{cue, outcome}}
	if len(context) > 0 {
		exp.NeuralContext = [][]k.NodeID{context}
	}
	_, err := r.LearnExperience(exp, at)
	s1Check(t, err)
}

func reconstructionProbe(t *testing.T, r *BrainRuntime, id string, at time.Time, cue, context []k.NodeID) *k.PredictionAssessment {
	trace := &k.ObservationTrace{Stimulus: [][]k.NodeID{cue}}
	if len(context) > 0 {
		trace.Context = [][]k.NodeID{context}
	}
	out, err := r.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: at, Cycles: 1, ResetContext: true, NeuralTrace: trace})
	s1Check(t, err)
	return out.PredictionAssessment
}

func reconstructionReceipt(t *testing.T, r *BrainRuntime, id string, at time.Time, attach bool) map[string]any {
	t.Helper()
	row := continuityLessons[0]
	cue, actual := continuityFrames(row, id, "D", at)
	cue.TrackContribution, cue.LearnVerifiedConsequence = "forecast", true
	actual.Fields = []SensorField{idtField("new-output", "verified-contact-resistance/sample-1", .79)}
	read := idtObservation(t, r, cue)
	pending := r.activation.SnapshotState().Pending[id]
	if attach && len(pending.Output) > 0 && slices.Equal(pending.Output, read.Answer.NodeIDs) {
		actual.ObservedFeedbackTo, actual.ConsumedPopulation, actual.LearnVerifiedConsequence = id, slices.Clone(pending.Output), true
	}
	result := idtObservation(t, r, actual)
	next := r.activation.SnapshotState().ObservationPrediction
	return map[string]any{"cue": idtPopulation(read), "active": read.State.ActiveNodeIDs, "assessment": read.Answer.PredictionAssessment,
		"pending": pending, "received": actual.ObservedFeedbackTo != "", "actual": idtPopulation(result),
		"outcome_prediction": next}
}

func TestHorizonReconstruction(t *testing.T) {
	parent, dir := continuityPaths(t)
	r := uncaLoad(t, parent)
	before := reconstructionEdges(r)
	old := map[k.NodeID]bool{}
	for _, node := range r.brain.Registry.Nodes() {
		old[node.ID] = true
	}
	walPath := filepath.Join(dir, "education.wal")
	wal := creditOpen(t, walPath, r)
	at := r.nowLocked().Add(time.Second)
	stamp := func() time.Time { at = at.Add(time.Second); return at }

	receipt := reconstructionReceipt(t, r, "verified-contact", stamp(), true)
	// A wholly new object and trajectory. The adapter supplies its measurements.
	cue := reconstructionObserve(t, r, "object", "object", .73, stamp())
	left := reconstructionObserve(t, r, "context-left", "space-time-condition", .76, stamp())
	right := reconstructionObserve(t, r, "context-right", "space-time-condition", -.76, stamp())
	positive := reconstructionObserve(t, r, "consequence-plus", "object-consequence", .78, stamp())
	negative := reconstructionObserve(t, r, "consequence-minus", "object-consequence", -.78, stamp())
	complement := reconstructionObserve(t, r, "complement", "object-quantity", .57, stamp())
	related := reconstructionObserve(t, r, "property", "object-property", .64, stamp())
	for i := 0; i < 3; i++ {
		reconstructionLearn(t, r, fmt.Sprintf("quantity-%d", i), "", cue, nil, complement, stamp())
		reconstructionLearn(t, r, fmt.Sprintf("property-%d", i), "", cue, nil, related, stamp())
		reconstructionLearn(t, r, fmt.Sprintf("left-%d", i), "device-condition", cue, left, positive, stamp())
		reconstructionLearn(t, r, fmt.Sprintf("right-%d", i), "device-condition", cue, right, negative, stamp())
	}
	deltaBefore := reconstructionDelta(r, before, old)
	beforeCorrection := filepath.Join(dir, "before-correction.json")
	discoveryCheckpoint(t, r, beforeCorrection, at)
	readings := func(path, prefix string, when time.Time) map[string]any {
		results := map[string]any{}
		for _, trial := range []struct {
			name              string
			stimulus, context []k.NodeID
		}{
			{"left", cue, left}, {"right", cue, right}, {"object", cue, nil},
			{"novel-combination", append(slices.Clone(cue), related...), left},
		} {
			copy := uncaLoad(t, path)
			results[trial.name] = reconstructionProbe(t, copy, prefix+"-"+trial.name, when, trial.stimulus, trial.context)
			results[trial.name+"-forecast"] = copy.activation.PredictionSnapshot()
		}
		return results
	}
	pre := readings(beforeCorrection, "before", at.Add(time.Second))
	// Independent evidence in the same state contradicts the earlier positive.
	for i := 0; i < 6; i++ {
		reconstructionLearn(t, r, fmt.Sprintf("correction-%d", i), "device-condition", cue, left, negative, stamp())
	}
	final := filepath.Join(dir, "final.json")
	discoveryCheckpoint(t, r, final, at)
	r.SetEventLog(nil)
	s1Check(t, wal.Close())

	baseProbe := uncaLoad(t, parent)
	baselineReceipt := reconstructionReceipt(t, baseProbe, "receipt-diagnostic", baseProbe.nowLocked().Add(time.Second), true)
	encoded, err := json.Marshal(baselineReceipt["pending"])
	s1Check(t, err)
	var witness struct{ Group k.ContributionGroup }
	s1Check(t, json.Unmarshal(encoded, &witness))
	cut := uncaLoad(t, parent)
	for _, pattern := range cut.brain.Patterns.All() {
		if slices.Contains(witness.Group.Patterns, pattern.ID) {
			pattern.Weight = 0
		}
	}
	cutReceipt := reconstructionReceipt(t, cut, "receipt-diagnostic", cut.nowLocked().Add(time.Second), true)
	detached := uncaLoad(t, parent)
	unbound := reconstructionReceipt(t, detached, "receipt-diagnostic", detached.nowLocked().Add(time.Second), false)
	s1Write(t, filepath.Join(dir, "results.json"), map[string]any{
		"receipt": receipt, "before_correction": pre, "after_correction": readings(final, "after", at.Add(time.Second)),
		"labels":                  map[string][]k.NodeID{"cue": cue, "positive": positive, "negative": negative, "property": related, "complement": complement},
		"delta_before_correction": deltaBefore, "delta_final": reconstructionDelta(r, before, old),
		"causal": map[string]any{
			"patterns_cut": witness.Group.Patterns,
			"intact":       baselineReceipt, "intact_delta": reconstructionDelta(baseProbe, before, old),
			"cut": cutReceipt, "cut_delta": reconstructionDelta(cut, before, old),
			"unbound": unbound, "unbound_delta": reconstructionDelta(detached, before, old),
		},
		"replay": phase2Replay(t, parent, final, walPath),
	})
}

func BenchmarkHorizonReconstructionLearn(b *testing.B) {
	path := os.Getenv("HORIZON_CONTINUITY_PARENT")
	if path == "" {
		b.Skip("requires authentic Brain")
	}
	r := uncaLoad(b, path)
	var eligible [][]k.NodeID
	for _, pop := range r.brain.ProjectionPopulations {
		if pop.Scope != nil && len(pop.Units) == 4 {
			ids := make([]k.NodeID, 0, 4)
			for _, unit := range pop.Units {
				ids = append(ids, unit.NodeID)
			}
			eligible = append(eligible, ids)
			if len(eligible) == 2 {
				break
			}
		}
	}
	if len(eligible) < 2 {
		b.Fatal("no projected populations")
	}
	at := r.nowLocked().Add(time.Second)
	exp := learning.Experience{NeuralSequence: eligible, ExperienceID: "benchmark", Weight: .8, Confidence: .8}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := r.LearnExperience(exp, at); err != nil {
			b.Fatal(err)
		}
	}
}

// Read all qualitative historical panels from independent copies of the exact
// same checkpoint used by the numeric retention runner.
func TestHorizonReconstructionHistorical(t *testing.T) {
	path, out := continuityPaths(t)
	ctGoalPanel(t, uncaLoad(t, path), filepath.Join(out, "goal.json"))
	var first gapPanel
	s1Read(t, os.Getenv("HORIZON_GAP_PANEL"), &first)
	s1Write(t, filepath.Join(out, "inquiry-one.json"), gapReadPanel(t, path, first.Held))
	var second struct{ Held []stateInquiryRow }
	s1Read(t, os.Getenv("HORIZON_INQUIRY_HELD"), &second)
	s1Write(t, filepath.Join(out, "inquiry-two.json"), stateInquiryPanelAt(t, uncaLoad(t, path), second.Held))
}

func TestHorizonReconstructionBridgeAblation(t *testing.T) {
	parent, out := continuityPaths(t)
	final := os.Getenv("HORIZON_RECONSTRUCTION_FINAL")
	if final == "" {
		t.Skip("needs educated checkpoint")
	}
	var record struct {
		Receipt struct {
			Actual  []k.NodeID
			Cue     []k.NodeID
			Pending struct {
				Output []k.NodeID
				Group  k.ContributionGroup
			}
		}
	}
	s1Read(t, filepath.Join(filepath.Dir(final), "results.json"), &record)
	cueCase := continuityLessons[0]
	scores := map[string]any{}
	for _, variant := range []string{"parent", "intact", "patterns-cut", "historical-lane-cut", "bridges-cut"} {
		path := final
		if variant == "parent" {
			path = parent
		}
		r := uncaLoad(t, path)
		stamp := r.nowLocked().Add(time.Second)
		if variant == "patterns-cut" || variant == "historical-lane-cut" {
			for _, pattern := range r.brain.Patterns.All() {
				if slices.Contains(record.Receipt.Pending.Group.Patterns, pattern.ID) {
					pattern.Weight = 0
				}
			}
		}
		if variant == "historical-lane-cut" {
			for _, from := range record.Receipt.Cue {
				for _, to := range record.Receipt.Pending.Output {
					if syn := r.brain.Registry.GetByID(from).FindDynamicSynapse(to, false); syn != nil {
						syn.Weight, syn.Dynamic.Weight = 0, 0
					}
				}
			}
		}
		if variant == "bridges-cut" {
			for _, from := range record.Receipt.Pending.Output {
				for _, to := range record.Receipt.Actual {
					if syn := r.brain.Registry.GetByID(from).Synapses[to].FindDynamic(false); syn != nil {
						syn.Weight, syn.Dynamic.Weight = 0, 0
					}
				}
			}
		}
		cue, _ := continuityFrames(cueCase, "bridge-diagnostic-"+variant, "D", stamp)
		result := idtObservation(t, r, cue)
		pred := r.activation.PredictionSnapshot()
		mean := 0.0
		activation := 0.0
		for _, id := range record.Receipt.Actual {
			mean += pred.State[id]
			activation += result.State.Activations[id]
		}
		scores[variant] = map[string]any{"forecast": result.Answer, "measured_population_prediction_mean": mean / float64(len(record.Receipt.Actual)),
			"measured_population_activation_mean": activation / float64(len(record.Receipt.Actual))}
		r.SetClock(NewFixedClock(stamp.Add(100 * time.Millisecond)))
		thought, err := r.CognitiveThink(4)
		s1Check(t, err)
		scores[variant].(map[string]any)["detached_thought_assessment"] = thought.PredictionAssessment

	}
	s1Write(t, filepath.Join(out, "bridge-ablation.json"), scores)
}

// Use the same physical scene with two actually observed instrument goals.
// Held values are scored from the external panel after the native readout.
func TestHorizonReconstructionBroadExperience(t *testing.T) {
	parent, out := continuityPaths(t)
	r := uncaLoad(t, parent)
	at := r.nowLocked().Add(time.Second)
	stamp := func() time.Time {
		at = at.Add(time.Second)
		return at
	}
	scene := func(id string, when time.Time, shift float64) SensorObservation {
		return ctFrame(id, id, when,
			gapField("broad/object", .72),
			gapField("broad/surface", .63+shift),
			gapField("broad/separation", -.73+shift),
			gapField("broad/quantity", .44+shift),
			gapField("broad/spatial-position", -.41+shift),
			gapField("broad/elapsed-time", .58+shift),
			gapField("broad/state", -.62),
			gapField("broad/event", .70))
	}
	walPath := filepath.Join(out, "education.wal")
	wal := creditOpen(t, walPath, r)
	observed := func(prefix string, i int, values ...float64) [][]k.NodeID {
		result := make([][]k.NodeID, 0, len(values))
		for _, value := range values {
			id := fmt.Sprintf("%s/%d/%g", prefix, i, value)
			result = append(result, reconstructionObserve(t, r, id, prefix, value, stamp()))
		}
		return result
	}
	var targets [][]k.NodeID
	for i, shift := range []float64{-.028, 0, .032} {
		for j, value := range []float64{-.81, .81} {
			id := fmt.Sprintf("broad-scene/%d/%d", i, j)
			cue := idtPopulation(idtObservation(t, r, scene(id, stamp(), shift)))
			goal := observed("broad/goal", i, value)[0]
			actual := observed("broad/verified-consequence", i, -value)[0]
			reconstructionLearn(t, r, id+"/measured", "", cue, goal, actual, stamp())
			if i == 0 {
				targets = append(targets, actual)
			}
		}
	}
	final := filepath.Join(out, "final.json")
	discoveryCheckpoint(t, r, final, at)
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	var rows []map[string]any
	matches := 0
	for i, shift := range []float64{-.075, -.055, .059, .077, .24, -.27} {
		for j, value := range []float64{-.81, .81} {
			copy := uncaLoad(t, final)
			id := fmt.Sprintf("held/%d/%d", i, j)
			cue := idtPopulation(idtObservation(t, copy, scene(id, stamp(), shift)))
			goal := reconstructionObserve(t, copy, id+"/goal", "broad/goal", value, stamp())
			pred := reconstructionProbe(t, copy, id+"/probe", stamp(), cue, goal)
			actual := pred.NodeIDs
			hit := slices.Equal(actual, targets[j])
			if hit {
				matches++
			}
			rows = append(rows, map[string]any{"id": id, "shift": shift, "goal": value,
				"expected": targets[j], "selected": actual, "confidence": pred.Confidence, "correct": hit})
		}
	}
	s1Write(t, filepath.Join(out, "results.json"), map[string]any{"education": 6, "correct": matches, "held": rows,
		"replay": phase2Replay(t, parent, final, walPath)})
}

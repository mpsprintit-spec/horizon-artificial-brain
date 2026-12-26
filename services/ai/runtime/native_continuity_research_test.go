//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

type continuityCase struct {
	Name, Field    string
	Value, Outcome float64
	Mixed          bool
}

var continuityLessons = []continuityCase{
	{"familiar", "reflectance/sample-1", .72, .83, false},
	{"preserved-negative", "volume/sample-1", -.72, -.83, false},
	{"new", "device-current/sample-1", .72, -.83, false},
	{"mixed", "reflectance/sample-1", .72, .83, true},
	{"correction", "elapsed-time/sample-1", .72, -.83, false},
}

func continuityFrames(row continuityCase, id, arm string, at time.Time) (SensorObservation, SensorObservation) {
	cue := idtSensor(id, at)
	cue.Source, cue.Provenance.Adapter = "replacement-instrument", "device-monitor-v2"
	cue.Fields = []SensorField{idtField("primary", row.Field, row.Value)}
	if row.Mixed {
		cue.Fields = append(cue.Fields, idtField("auxiliary-current", "device-current/sample-1", -.72))
	}
	result := idtSensor(id+"/contact", at.Add(100*time.Millisecond))
	result.SessionID, result.Source, result.Provenance.Adapter = cue.SessionID, cue.Source, cue.Provenance.Adapter
	result.Fields = []SensorField{idtField("relay", idtOutcome, row.Outcome)}
	if arm == "A" {
		cue.Modality, result.Modality = gapModality, gapModality
	}
	return cue, result
}

func continuityRead(r *BrainRuntime, cue SensorObservation) map[string]float64 {
	values := map[string]float64{}
	for _, pop := range r.brain.ProjectionPopulations {
		if pop.Scope == nil || pop.Scope.Modality != cue.Modality || pop.Scope.Field != idtOutcome {
			continue
		}
		var ids []k.NodeID
		for _, unit := range pop.Units {
			ids = append(ids, unit.NodeID)
		}
		values[discoveryKey(ids)] = pop.Prototype[0]
	}
	return values
}

func continuityProbe(t *testing.T, r *BrainRuntime, row continuityCase, id, arm string, at time.Time) idtProbe {
	cue, _ := continuityFrames(row, id, arm, at)
	result := idtProbeSensor(t, r, cue, continuityRead(r, cue))
	result.Expected = row.Outcome
	return result
}

func continuityObserve(t *testing.T, r *BrainRuntime, cue, result SensorObservation, track, bind bool) map[string]any {
	t.Helper()
	if track {
		cue.TrackContribution = "forecast"
	}
	prediction := idtObservation(t, r, cue)
	state := r.activation.SnapshotState()
	pending, valid := state.Pending[cue.SampleID]
	// The simulated receiver displays the complete forecast only when it
	// can read it as a relay population. The meter reads actual device
	// state independently and the prediction never sets the meter value.
	_, readable := continuityRead(r, cue)[discoveryKey(prediction.Answer.NodeIDs)]
	accepted := valid && readable && slices.Equal(pending.Output, prediction.Answer.NodeIDs)
	if accepted && bind {
		result.ObservedFeedbackTo = cue.SampleID
		result.ConsumedPopulation = slices.Clone(prediction.Answer.NodeIDs)
	}
	prior := creditPatterns(r)
	outcome := idtObservation(t, r, result)
	changed := map[k.PatternID][2]creditAuditPattern{}
	for id, now := range creditPatterns(r) {
		previous := prior[id]
		if previous != now {
			changed[id] = [2]creditAuditPattern{previous, now}
		}
	}
	newBindings := map[k.PatternID][]k.ObservationBinding{}
	for _, pattern := range r.brain.Patterns.All() {
		if _, existed := prior[pattern.ID]; !existed && len(pattern.Bindings) > 0 {
			newBindings[pattern.ID] = pattern.Bindings
		}
	}
	return map[string]any{
		"cue": cue, "meter": result, "thought": prediction, "outcome": outcome,
		"forecast": state.ObservationPrediction, "pending": pending, "readable_receipt": accepted,
		"feedback_attached": accepted && bind, "changed_patterns": changed, "new_bindings": newBindings,
	}
}

func continuityCut(r *BrainRuntime, old map[k.PatternID]bool, group string) int {
	count := 0
	for _, pattern := range r.brain.Patterns.All() {
		cut := (group == "old" && old[pattern.ID]) ||
			(group == "new" && !old[pattern.ID]) ||
			(group == "receipt" && len(pattern.Bindings) > 0 && !old[pattern.ID])
		if cut && pattern.Weight > 0 {
			pattern.Weight = 0
			count++
		}
	}
	return count
}

func continuityOldPatterns(r *BrainRuntime) map[k.PatternID]bool {
	result := map[k.PatternID]bool{}
	for _, pattern := range r.brain.Patterns.All() {
		result[pattern.ID] = true
	}
	return result
}

func continuityPaths(t *testing.T) (string, string) {
	t.Helper()
	parent, dir := os.Getenv("HORIZON_CONTINUITY_PARENT"), os.Getenv("HORIZON_CONTINUITY_OUT")
	if parent == "" || dir == "" {
		t.Skip("requires restored authentic parent and an output directory")
	}
	s1Check(t, os.MkdirAll(dir, 0700))
	return parent, dir
}

func TestHorizonContinuityEducation(t *testing.T) {
	parent, dir := continuityPaths(t)
	old := continuityOldPatterns(uncaLoad(t, parent))
	for _, arm := range []string{"A", "B", "C", "D", "E"} {
		t.Run(arm, func(t *testing.T) {
			r := uncaLoad(t, parent)
			out := filepath.Join(dir, arm)
			s1Check(t, os.MkdirAll(out, 0700))
			walPath := filepath.Join(out, "education.wal")
			wal := creditOpen(t, walPath, r)
			log := phase3Trace(t, filepath.Join(out, "education.jsonl"))
			at := r.nowLocked().Add(time.Second)
			for i := 0; i < 4; i++ {
				for _, row := range continuityLessons {
					id := fmt.Sprintf("continuity/%s/%d", row.Name, i)
					cue, result := continuityFrames(row, id, arm, at)
					record := continuityObserve(t, r, cue, result, arm == "D", arm == "D")
					if arm != "E" {
						gapLearn(t, r, id+"/demonstration", id, record["thought"].(CognitiveInterpretation), record["outcome"].(CognitiveInterpretation), result.Timestamp)
					}
					s1Check(t, log.Encode(record))
					at = at.Add(121 * time.Second)
				}
			}
			final := filepath.Join(out, "final.json")
			discoveryCheckpoint(t, r, final, at)
			s1Write(t, filepath.Join(out, "inventory.json"), discoveryInventory(r, final))
			r.SetEventLog(nil)
			s1Check(t, wal.Close())
			s1Write(t, filepath.Join(out, "replay.json"), phase2Replay(t, parent, final, walPath))
			controls := map[string]any{}
			for _, label := range []string{"parent", "intact", "old", "new", "receipt"} {
				if arm != "D" && label != "parent" && label != "intact" {
					continue
				}
				path := final
				if label == "parent" {
					path = parent
				}
				copy := uncaLoad(t, path)
				probeAt := at.Add(time.Second)
				cut := continuityCut(copy, old, label)
				var panel []idtProbe
				for i, row := range continuityLessons {
					for _, value := range []float64{row.Value, row.Value * .77, row.Value * .41} {
						row.Value = value
						id := fmt.Sprintf("continuity-probe/%s/%d/%g", row.Name, i, value)
						panel = append(panel, continuityProbe(t, copy, row, id, arm, probeAt))
						probeAt = probeAt.Add(time.Second)
					}
				}
				controls[label] = map[string]any{"patterns_cut": cut, "panel": panel}
			}
			s1Write(t, filepath.Join(out, "panels.json"), controls)
		})
	}
}

func TestHorizonContinuityCognition(t *testing.T) {
	parent, dir := continuityPaths(t)
	results := map[string]any{}
	row := continuityLessons[len(continuityLessons)-1]
	for _, variant := range []string{"intact", "detached-receipt", "cut-forecast", "internal-thought"} {
		r := uncaLoad(t, parent)
		at := r.nowLocked().Add(time.Second)
		cue, result := continuityFrames(row, "continuity-feedback", "D", at)
		if variant == "cut-forecast" {
			probe := uncaLoad(t, parent)
			prediction := continuityProbe(t, probe, row, cue.SampleID, "D", at)
			credit := probe.activation.SnapshotState().ObservationPrediction.Patterns
			for _, pattern := range r.brain.Patterns.All() {
				if credit[pattern.ID] > 0 && slices.Contains(prediction.Output, pattern.Result) {
					pattern.Weight = 0
				}
			}
		}
		if variant == "internal-thought" {
			cue.TrackContribution = "forecast"
			prediction := idtObservation(t, r, cue)
			state := r.activation.SnapshotState()
			r.SetClock(NewFixedClock(at.Add(50 * time.Millisecond)))
			thought, err := r.CognitiveThink(1)
			s1Check(t, err)
			after := r.activation.SnapshotState()
			actual := idtObservation(t, r, result)
			results[variant] = map[string]any{"cue": prediction.Answer, "thought": thought,
				"observational_forecast_preserved": k.NativeDigest(state.ObservationPrediction) == k.NativeDigest(after.ObservationPrediction),
				"prediction_error":                 actual.State.PredictionError}
			continue
		}
		results[variant] = continuityObserve(t, r, cue, result, true, variant != "detached-receipt")
	}
	s1Write(t, filepath.Join(dir, "thought-feedback-controls.json"), results)
}

func TestHorizonContinuityArchivedComposition(t *testing.T) {
	parent, dir := continuityPaths(t)
	results := map[string]any{}
	for _, variant := range []string{"stale", "missing", "current"} {
		r := uncaLoad(t, parent)
		at := r.nowLocked().Add(time.Second)
		config, err := r.CompositionStatus()
		s1Check(t, err)
		// Repeat the actual simulator pose at the current time. The existing
		// written instruction and sequence remain exactly as recovered.
		scene := *config.Scene
		scene.ObservedAt = at
		if variant == "missing" {
			r.composition.Scene = nil
		}
		frame := SensorObservation{
			SampleID: "continuity-scene", SessionID: "continuity-scene", Source: "physics-simulator",
			Modality: "simulator", Timestamp: at, Confidence: 1,
			Fields: []SensorField{{FieldID: "patch-0", GroupID: "patch-0", Kind: "physical-patch-v1", Values: scene.Patches[0].Values, Coordinates: scene.Patches[0].XY}},
		}
		if variant == "current" {
			frame.CompositionScene = &scene
		}
		out := idtObservation(t, r, frame)
		boost, err := r.brain.CompositionActivation(*out.Composition)
		s1Check(t, err)
		results[variant] = map[string]any{"readout": out.Composition, "activation_context": boost, "answer": out.Answer,
			"activation": out.State.Activations, "frame": frame}
	}
	s1Write(t, filepath.Join(dir, "composition-controls.json"), results)
}

func TestHorizonContinuityFeedbackOnly(t *testing.T) {
	parent, dir := continuityPaths(t)
	row := continuityLessons[len(continuityLessons)-1]
	table := map[string]any{}
	for _, arm := range []string{"consumed", "detached", "unchanged"} {
		r := uncaLoad(t, parent)
		at := r.nowLocked().Add(time.Second)
		var exposures []map[string]any
		row.Outcome = -.83
		if arm == "unchanged" {
			row.Outcome = .83
		}
		for i := 0; i < 4; i++ {
			id := fmt.Sprintf("continuity-feedback-only/%d", i)
			cue, result := continuityFrames(row, id, "D", at)
			exposures = append(exposures, continuityObserve(t, r, cue, result, true, arm != "detached"))
			at = at.Add(121 * time.Second)
		}
		path := filepath.Join(dir, "feedback-only-"+arm+".json")
		discoveryCheckpoint(t, r, path, at)
		groups := map[string]any{}
		for _, intervention := range []string{"intact", "detach-conductance"} {
			branch := uncaLoad(t, path)
			cut := 0
			if intervention == "detach-conductance" {
				receipt := map[k.PatternID]bool{}
				for _, pattern := range branch.brain.Patterns.All() {
					if len(pattern.Bindings) > 0 && pattern.ID > 0 {
						for _, evidence := range pattern.Evidence {
							if evidence.Modality == "observed-consequence" && strings.HasPrefix(evidence.ExperienceID, "continuity-feedback-only/") {
								receipt[pattern.ID] = true
							}
						}
					}
				}
				for _, pattern := range branch.brain.Patterns.All() {
					if pattern.Conductance == nil {
						continue
					}
					before := len(pattern.Conductance.Refs)
					pattern.Conductance.Refs = slices.DeleteFunc(pattern.Conductance.Refs, func(ref k.ConductanceRef) bool {
						return receipt[ref.Outcome]
					})
					cut += before - len(pattern.Conductance.Refs)
				}
			}
			probe := continuityProbe(t, branch, row, "continuity-feedback-only/probe", "D", at.Add(time.Second))
			groups[intervention] = map[string]any{"removed_refs": cut, "probe": probe}
		}
		table[arm] = map[string]any{"exposures": exposures, "results": groups}
	}
	s1Write(t, filepath.Join(dir, "feedback-only-controls.json"), table)
}

// The interaction uses twelve education scenes. The simulator returns existing
// measurements only on addresses that the Brain actually emitted.
func TestHorizonContinuityInquiryPilot(t *testing.T) {
	parent, dir := continuityPaths(t)
	var panel stateInquiryPanel
	s1Read(t, os.Getenv("HORIZON_CONTINUITY_INQUIRY"), &panel)
	for _, arm := range []string{"detached", "bound"} {
		r := uncaLoad(t, parent)
		at := r.nowLocked().Add(time.Second)
		out := filepath.Join(dir, arm)
		s1Check(t, os.MkdirAll(out, 0700))
		walPath := filepath.Join(out, "inquiry.wal")
		wal := creditOpen(t, walPath, r)
		var episodes []map[string]any
		for i, row := range panel.Training[:12] {
			id := fmt.Sprintf("continuity-inquiry/%02d/%s", i, row.ID)
			frame := stateInquiryFrame(id, id, at, row.Scene)
			frame.TrackContribution = "forecast"
			before := idtObservation(t, r, frame)
			questions := gapDecode(r, before.Answer.NodeIDs)
			pending, hasReceipt := r.activation.SnapshotState().Pending[id]
			var answers []stateReading
			for _, reading := range row.Answers {
				if slices.Contains(questions, gapQuestion{reading.Relation, row.Scene.Entity}) {
					answers = append(answers, reading)
				}
			}
			response := stateInquiryFrame(id+"/answer", id, at.Add(time.Second), stateWithFacts(row.Scene, answers))
			// An exact output receipt requires all forecasted populations to
			// have been received. A partial simulator reply carries no receipt.
			accepted := len(answers) > 0 && len(answers) == len(questions) &&
				hasReceipt && slices.Equal(pending.Output, before.Answer.NodeIDs)
			if arm == "bound" && accepted {
				response.ObservedFeedbackTo = id
				response.ConsumedPopulation = slices.Clone(before.Answer.NodeIDs)
			}
			withAnswer := idtObservation(t, r, response)
			stateInquiryObserve(t, r, id+"/context-switch", inquiryState{Family: 10, Goal: 3, Entity: 99}, at.Add(3*time.Second))
			revisit := stateInquiryObserve(t, r, id+"/revisit", row.Scene, at.Add(5*time.Second))
			answerTrace := stateInquiryTrace{Bindings: withAnswer.SensorBindings}
			var recalled, repeated int
			for _, reading := range answers {
				if stateInquiryMatches(revisit.Selected, stateInquiryAnswerPopulation(answerTrace, reading)) {
					recalled++
				}
				if slices.Contains(revisit.Questions, gapQuestion{reading.Relation, row.Scene.Entity}) {
					repeated++
				}
			}
			episodes = append(episodes, map[string]any{
				"id": id, "before": before, "questions": questions, "answers": answers,
				"receipt": accepted, "feedback_bound": response.ObservedFeedbackTo != "",
				"immediate_followup": gapDecode(r, withAnswer.Answer.NodeIDs), "revisit": revisit,
				"recalled": recalled, "repeated": repeated, "followup_reference": row.Follow,
			})
			at = at.Add(121 * time.Second)
		}
		final := filepath.Join(out, "final.json")
		discoveryCheckpoint(t, r, final, at)
		r.SetEventLog(nil)
		s1Check(t, wal.Close())
		s1Write(t, filepath.Join(out, "interactions.json"), episodes)
		s1Write(t, filepath.Join(out, "replay.json"), phase2Replay(t, parent, final, walPath))
	}
}

func TestHorizonContinuityInterference(t *testing.T) {
	parent, dir := continuityPaths(t)
	demonstration := os.Getenv("HORIZON_CONTINUITY_DEMONSTRATION")
	educated := os.Getenv("HORIZON_CONTINUITY_EDUCATED")
	if demonstration == "" || educated == "" {
		t.Skip("requires C and D checkpoints")
	}
	reports := map[string]any{}
	ancestor := uncaLoad(t, parent)
	historical := continuityOldPatterns(ancestor)
	parentWeights := creditPatterns(ancestor)
	for _, condition := range []string{"demonstration", "integrated", "cut-relay-demonstrations", "restore-historical-patterns"} {
		path := educated
		if condition == "demonstration" {
			path = demonstration
		}
		r := uncaLoad(t, path)
		var cut, restored []k.PatternID
		if condition == "restore-historical-patterns" {
			for _, pattern := range r.brain.Patterns.All() {
				prior, exists := parentWeights[pattern.ID]
				if exists && (pattern.Weight != prior.Weight || pattern.Confidence != prior.Confidence) {
					restored = append(restored, pattern.ID)
					pattern.Weight, pattern.Confidence = prior.Weight, prior.Confidence
				}
			}
		}
		if condition == "cut-relay-demonstrations" {
			for _, pattern := range r.brain.Patterns.All() {
				for _, evidence := range pattern.Evidence {
					if strings.HasPrefix(evidence.ExperienceID, "continuity/") && strings.HasSuffix(evidence.ExperienceID, "/demonstration") {
						if !slices.Contains(cut, pattern.ID) && !historical[pattern.ID] {
							cut = append(cut, pattern.ID)
							pattern.Weight = 0
						}
					}
				}
			}
		}
		measured := idtReadout(r, idtContextOutput, false)
		at := r.nowLocked().Add(time.Second)
		var traces []idtProbe
		pairs := 0
		for i := 0; i < 32; i++ {
			color := math.Copysign(.61+.002*float64(i), float64(2*(i%2)-1))
			correct := 0
			for _, goal := range []int{-1, 1} {
				id := fmt.Sprintf("continuity-interference/%02d/%d", i, goal)
				probe := idtProbeSensor(t, r, idtContextFrame(id, at, goal, color, -color, false), measured)
				probe.Expected = math.Copysign(.83, -float64(goal)*color)
				if probe.Predicted != nil && *probe.Predicted*probe.Expected > 0 {
					correct++
				}
				traces = append(traces, probe)
				at = at.Add(time.Second)
			}
			if correct == 2 {
				pairs++
			}
		}
		reports[condition] = map[string]any{"pairs_correct": pairs, "patterns_cut": cut, "patterns_restored": restored, "traces": traces}
	}
	s1Write(t, filepath.Join(dir, "goal-interference.json"), reports)
}

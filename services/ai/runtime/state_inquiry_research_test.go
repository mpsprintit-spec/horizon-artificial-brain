//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"maps"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

type stateReading struct {
	Relation int
	Raw      float64
	Unit     string
	Value    float64
	Meter    string
}

type inquiryState struct {
	Family, Goal, Entity int
	Observed             []stateReading
}

type stateInquiryRow struct {
	ID, Group                     string
	Scene                         inquiryState
	Expected, Follow, OtherFollow []int
	Answers, OtherAnswers         []stateReading
	Words, FollowWords            []string
}

type stateInquiryPanel struct {
	Training, Development, Adaptation []stateInquiryRow
	Stages                            []int
}

type stateInquiryTrace struct {
	ID, Group                                    string
	Scene                                        inquiryState
	Expected                                     []int
	Questions                                    []gapQuestion
	Words                                        []string
	Selected                                     []k.NodeID
	Bindings                                     []k.SensoryFieldBinding
	Assessment                                   *k.PredictionAssessment
	Forecast                                     map[k.PatternID]float64
	ExternalCycles, Microsteps, LatencyNS        uint64
	CompositionReads, Facts, MatchedAssociations int
	Sequence                                     uint64
}

func stateInquiryConfig(t *testing.T) (root, out, parent, arm string) {
	t.Helper()
	root, out, parent, arm = os.Getenv("HORIZON_STATE_INQUIRY_PROTOCOL"), os.Getenv("HORIZON_STATE_INQUIRY_OUT"), os.Getenv("HORIZON_STATE_INQUIRY_PARENT"), os.Getenv("HORIZON_STATE_INQUIRY_ARM")
	if root == "" || out == "" || parent == "" || arm == "" {
		t.Skip("state inquiry reproduction needs protocol, output, parent and arm")
	}
	s1Check(t, os.MkdirAll(out, 0700))
	return
}

func stateInquiryFrame(id, episode string, at time.Time, scene inquiryState) SensorObservation {
	fields := []SensorField{
		gapField(fmt.Sprintf("environment/%d", scene.Family), .8),
		gapField(fmt.Sprintf("entity/%d", scene.Entity), .8),
		gapField(fmt.Sprintf("observed-goal/%d", scene.Goal), .8),
	}
	for _, reading := range scene.Observed {
		field := gapField(fmt.Sprintf("reading/%d", reading.Relation), reading.Value)
		if reading.Meter != "" {
			field.FieldID += "/" + reading.Meter
		}
		fields = append(fields, field)
	}
	frame := gapFrame(id, episode, at, fields)
	frame.Provenance.Adapter = "virtual-state-instruments-v2"
	return frame
}

func stateInquiryDemonstration(id, episode string, at time.Time, entity int, relations []int, words []string) SensorObservation {
	frame := gapQuestionFrame(id, episode, at, entity, relations)
	for _, form := range words {
		frame.Fields = append(frame.Fields, gapField("utterance/"+form, .8))
	}
	return frame
}

func stateInquiryWords(r *BrainRuntime, selected []k.NodeID) []string {
	var forms []string
	if len(selected) == 0 {
		return forms
	}
	for _, p := range r.brain.ProjectionPopulations {
		if p.Scope == nil || p.Scope.Modality != gapModality || !strings.HasPrefix(p.Scope.Field, "utterance/") || len(p.Units) == 0 {
			continue
		}
		if !slices.ContainsFunc(p.Units, func(u k.PopulationUnit) bool { return !slices.Contains(selected, u.NodeID) }) {
			forms = append(forms, strings.TrimPrefix(p.Scope.Field, "utterance/"))
		}
	}
	slices.Sort(forms)
	return slices.Compact(forms)
}

func stateWithFacts(scene inquiryState, facts []stateReading) inquiryState {
	scene.Observed = append(slices.Clone(scene.Observed), facts...)
	return scene
}

func stateInquiryEducate(t *testing.T, r *BrainRuntime, row stateInquiryRow, arm string, at time.Time) map[string]any {
	t.Helper()
	id := row.ID
	answered := stateWithFacts(row.Scene, row.Answers)
	var words, followWords []string
	if arm == "F" {
		words, followWords = row.Words, row.FollowWords
	}
	first := stateInquiryFrame(id+"/state", id, at, row.Scene)
	request := stateInquiryDemonstration(id+"/request", id, at.Add(time.Second), row.Scene.Entity, row.Expected, words)
	response := stateInquiryFrame(id+"/measurement", id, at.Add(2*time.Second), answered)
	follow := stateInquiryDemonstration(id+"/follow", id, at.Add(3*time.Second), row.Scene.Entity, row.Follow, followWords)
	if arm == "B" {
		request = stateInquiryFrame(id+"/request", id, request.Timestamp, row.Scene)
		follow = stateInquiryFrame(id+"/follow", id, follow.Timestamp, answered)
	}
	frames := []SensorObservation{first, request, response, follow}
	states := make([]CognitiveInterpretation, len(frames))
	bindings := make([][]k.SensoryFieldBinding, len(frames))
	for i, frame := range frames {
		states[i] = idtObservation(t, r, frame)
		bindings[i] = states[i].SensorBindings
	}
	var pairs [][2]int
	switch arm {
	case "D", "G":
		pairs = [][2]int{{0, 1}, {1, 1}, {2, 3}}
	case "E", "F":
		pairs = [][2]int{{0, 1}, {1, 2}, {2, 3}}
	}
	for i, pair := range pairs {
		gapLearn(t, r, fmt.Sprintf("%s/pair-%d", id, i+1), id, states[pair[0]], states[pair[1]], follow.Timestamp)
	}
	return map[string]any{"row": row, "frames": frames, "bindings": bindings, "explicit_pairs": pairs}
}

func stateInquiryObserve(t *testing.T, r *BrainRuntime, id string, scene inquiryState, at time.Time) stateInquiryTrace {
	t.Helper()
	frame := stateInquiryFrame(id, id, at, scene)
	sequence, steps := r.LastSequence(), r.activation.Microsteps()
	begin := time.Now()
	out := idtObservation(t, r, frame)
	latency := uint64(time.Since(begin).Nanoseconds())
	trace := stateInquiryTrace{ID: id, Scene: scene, Facts: len(scene.Observed), ExternalCycles: r.LastSequence() - sequence,
		Microsteps: r.activation.Microsteps() - steps, LatencyNS: latency, Sequence: r.LastSequence(),
		Questions: gapDecode(r, out.Answer.NodeIDs), Words: stateInquiryWords(r, out.Answer.NodeIDs),
		Selected: out.Answer.NodeIDs, Bindings: out.SensorBindings, Assessment: out.Answer.PredictionAssessment}
	if trace.ExternalCycles != 1 {
		t.Fatalf("%s used %d external cycles", id, trace.ExternalCycles)
	}
	if p := r.activation.SnapshotState().ObservationPrediction; p != nil {
		trace.Forecast = maps.Clone(p.Patterns)
		trace.MatchedAssociations = len(p.Patterns)
	}
	if out.Composition != nil {
		trace.CompositionReads = 1
	}
	return trace
}

func stateInquiryProbe(t *testing.T, r *BrainRuntime, row stateInquiryRow, at time.Time) stateInquiryTrace {
	t.Helper()
	trace := stateInquiryObserve(t, r, row.ID, row.Scene, at)
	trace.Expected, trace.Group = row.Expected, row.Group
	return trace
}

func stateInquiryPanelAt(t *testing.T, r *BrainRuntime, rows []stateInquiryRow) []stateInquiryTrace {
	t.Helper()
	at := r.nowLocked().Add(time.Second)
	probes := make([]stateInquiryTrace, 0, len(rows))
	for _, row := range rows {
		probes = append(probes, stateInquiryProbe(t, r, row, at))
		at = at.Add(time.Second)
	}
	return probes
}

func TestHorizonStateInquiryEducation(t *testing.T) {
	root, out, parent, arm := stateInquiryConfig(t)
	var panel stateInquiryPanel
	s1Read(t, filepath.Join(root, "education.json"), &panel)
	var narrow gapPanel
	if arm == "C" {
		s1Read(t, os.Getenv("HORIZON_GAP_PANEL"), &narrow)
	}
	s1Write(t, filepath.Join(out, "development-000.json"), stateInquiryPanelAt(t, uncaLoad(t, parent), panel.Development))
	if arm == "A" {
		return
	}
	r := uncaLoad(t, parent)
	journal := creditOpen(t, filepath.Join(out, "education.wal"), r)
	history := phase3Trace(t, filepath.Join(out, "education.jsonl"))
	at := r.nowLocked().Add(time.Second)
	start := 0
	for _, stage := range panel.Stages[1:] {
		timer := time.Now()
		for i := start; i < stage; i++ {
			var record map[string]any
			if arm == "C" {
				record = gapEducate(t, r, narrow.Training[i], "C", at)
			} else {
				row := panel.Training[i]
				if arm == "G" {
					row = panel.Training[i%32]
					if i >= 32 {
						row.ID = fmt.Sprintf("%s/repeat-%d", row.ID, i/32)
					}
				}
				record = stateInquiryEducate(t, r, row, arm, at)
			}
			s1Check(t, history.Encode(record))
			at = at.Add(4 * time.Second)
		}
		path := filepath.Join(out, fmt.Sprintf("stage-%03d.json", stage))
		discoveryCheckpoint(t, r, path, at)
		s1Write(t, filepath.Join(out, fmt.Sprintf("inventory-%03d.json", stage)), map[string]any{
			"inventory": discoveryInventory(r, path), "education_ns": time.Since(timer).Nanoseconds(),
		})
		s1Write(t, filepath.Join(out, fmt.Sprintf("development-%03d.json", stage)), stateInquiryPanelAt(t, uncaLoad(t, path), panel.Development))
		if stage != panel.Stages[len(panel.Stages)-1] {
			s1Check(t, exec.Command("zstd", "-q", "-3", "--rm", path).Run())
		}
		start = stage
		t.Logf("%s %d experiences", arm, stage)
	}
	r.SetEventLog(nil)
	s1Check(t, journal.Close())
}

func stateInquiryCandidate(out, parent, arm string) string {
	if path := os.Getenv("HORIZON_STATE_INQUIRY_CANDIDATE"); path != "" {
		return path
	}
	if arm == "A" {
		return parent
	}
	return filepath.Join(out, "stage-256.json")
}

func TestHorizonStateInquiryHeld(t *testing.T) {
	root, out, parent, arm := stateInquiryConfig(t)
	var panel struct{ Held, Adapted []stateInquiryRow }
	s1Read(t, filepath.Join(root, "held.json"), &panel)
	path := stateInquiryCandidate(out, parent, arm)
	s1Write(t, filepath.Join(out, "held.json"), stateInquiryPanelAt(t, uncaLoad(t, path), panel.Held))
	var phaseOne gapPanel
	s1Read(t, os.Getenv("HORIZON_GAP_PANEL"), &phaseOne)
	s1Write(t, filepath.Join(out, "phase-one-held.json"), gapReadPanel(t, path, phaseOne.Held))
}

func TestHorizonStateInquiryReplay(t *testing.T) {
	_, out, parent, arm := stateInquiryConfig(t)
	if arm != "A" {
		s1Write(t, filepath.Join(out, "replay.json"), phase2Replay(t, parent,
			stateInquiryCandidate(out, parent, arm), filepath.Join(out, "education.wal")))
	}
}

func stateInquiryAnswerPopulation(visible stateInquiryTrace, reading stateReading) []k.NodeID {
	kind := fmt.Sprintf("reading/%d", reading.Relation)
	for _, binding := range visible.Bindings {
		if binding.Kind == kind && len(binding.Values) == 1 && binding.Values[0] == reading.Value {
			return binding.Population
		}
	}
	return nil
}

func stateInquiryMatches(selected, expected []k.NodeID) bool {
	return len(expected) > 0 && !slices.ContainsFunc(expected, func(id k.NodeID) bool { return !slices.Contains(selected, id) })
}

func stateInquiryCognitiveRecall(t *testing.T, r *BrainRuntime, id string, at time.Time, stimulus []k.NodeID) CognitiveOutput {
	t.Helper()
	out, err := r.CognitiveProcess(Event{ID: id, Timestamp: at, Source: "state-inquiry-diagnostic",
		Modality: gapModality, Cycles: 1, StimulusNodeIDs: stimulus})
	s1Check(t, err)
	return out
}

func TestHorizonStateInquiryAnswers(t *testing.T) {
	root, out, parent, arm := stateInquiryConfig(t)
	var panel struct{ Held []stateInquiryRow }
	s1Read(t, filepath.Join(root, "held.json"), &panel)
	start := stateInquiryCandidate(out, parent, arm)
	for _, mode := range []string{"native", "no-answer", "observed-a", "observed-b", "conflict"} {
		r := uncaLoad(t, start)
		at := r.nowLocked().Add(time.Second)
		journalPath := filepath.Join(out, "answers-"+mode+".wal")
		journal := creditOpen(t, journalPath, r)
		var records []map[string]any
		for _, row := range panel.Held {
			if row.Group != "answer" {
				continue
			}
			id := row.ID + "/" + mode
			before := stateInquiryObserve(t, r, id+"/prior", row.Scene, at)
			target := gapQuestion{row.Expected[0], row.Scene.Entity}
			with := row.Answers
			follow := row.Follow
			switch mode {
			case "native":
				if !slices.Contains(before.Questions, target) {
					with = nil
				}
			case "no-answer":
				with = nil
			case "observed-b":
				with, follow = row.OtherAnswers, row.OtherFollow
			case "conflict":
				a, b := row.Answers[0], row.OtherAnswers[0]
				a.Meter, b.Meter = "first-meter", "second-meter"
				with, follow = []stateReading{a, b}, nil
			}
			if len(with) == 0 {
				follow = nil
			}
			after := stateInquiryObserve(t, r, id+"/response", stateWithFacts(row.Scene, with), at.Add(time.Second))
			interrupt := inquiryState{Family: 10, Goal: 3, Entity: 99}
			stateInquiryObserve(t, r, id+"/interruption", interrupt, at.Add(3*time.Second))
			revisit := stateInquiryObserve(t, r, id+"/revisit", row.Scene, at.Add(5*time.Second))
			entry := map[string]any{"id": row.ID, "target": target, "before": before, "delivered": with,
				"after": after, "expected_follow": follow, "revisit": revisit}
			if len(with) == 1 {
				expected := stateInquiryAnswerPopulation(after, with[0])
				entry["population"], entry["natural_recall"] = expected, stateInquiryMatches(revisit.Selected, expected)
			}
			records = append(records, entry)
			at = at.Add(9 * time.Second)
		}
		s1Write(t, filepath.Join(out, "answers-"+mode+".json"), records)
		r.SetEventLog(nil)
		s1Check(t, journal.Close())
		if mode == "native" {
			final := filepath.Join(out, "answers-final.json")
			discoveryCheckpoint(t, r, final, at)
			s1Write(t, filepath.Join(out, "answers-replay.json"), phase2Replay(t, start, final, journalPath))
			s1Check(t, os.Remove(final))
		}
	}
}

func TestHorizonStateInquiryDiagnostic(t *testing.T) {
	root, out, parent, arm := stateInquiryConfig(t)
	var panel struct{ Held []stateInquiryRow }
	s1Read(t, filepath.Join(root, "held.json"), &panel)
	start := stateInquiryCandidate(out, parent, arm)
	var rows []stateInquiryRow
	for _, row := range panel.Held {
		if row.Group == "answer" {
			rows = append(rows, row)
		}
	}
	original := stateInquiryPanelAt(t, uncaLoad(t, start), rows)
	cutBrain := uncaLoad(t, start)
	cut := gapCut(cutBrain, uncaLoad(t, parent))
	ablated := stateInquiryPanelAt(t, cutBrain, rows)
	conditions := map[string][]stateInquiryTrace{}
	for _, edit := range []string{"add", "remove", "value", "entity", "context", "goal"} {
		r := uncaLoad(t, start)
		at := r.nowLocked().Add(time.Second)
		for _, row := range rows {
			scene := row.Scene
			switch edit {
			case "add":
				scene = stateWithFacts(scene, row.Answers)
			case "remove":
				scene.Observed = scene.Observed[1:]
			case "value":
				scene.Observed = slices.Clone(scene.Observed)
				scene.Observed[0].Value = -scene.Observed[0].Value
			case "entity":
				scene.Entity += 4
			case "context":
				scene.Family = 9
			case "goal":
				scene.Goal ^= 1
			}
			conditions[edit] = append(conditions[edit], stateInquiryObserve(t, r, row.ID+"/"+edit, scene, at))
			at = at.Add(time.Second)
		}
	}
	var recall []map[string]any
	for _, row := range rows {
		r := uncaLoad(t, start)
		at := r.nowLocked().Add(time.Second)
		before := stateInquiryObserve(t, r, row.ID+"/recall/prior", row.Scene, at)
		answer := stateInquiryObserve(t, r, row.ID+"/recall/answer", stateWithFacts(row.Scene, row.Answers), at.Add(time.Second))
		stateInquiryObserve(t, r, row.ID+"/recall/interruption", inquiryState{Family: 10, Goal: 3, Entity: 99}, at.Add(2*time.Second))
		population := stateInquiryAnswerPopulation(answer, row.Answers[0])
		// Positive reactivation, request-only and unrelated cue use a separate
		// clone of the same state and never feed the main inference.
		check := filepath.Join(out, "recall-candidate.tmp.json")
		discoveryCheckpoint(t, r, check, at.Add(3*time.Second))
		entry := map[string]any{"id": row.ID, "answer_population": population, "initial": before.Questions}
		for _, condition := range []string{"request", "fact", "unrelated"} {
			b := uncaLoad(t, check)
			stimulus := population
			if condition == "request" {
				stimulus = before.Selected
			} else if condition == "unrelated" {
				stimulus = answer.Bindings[0].Population
			}
			p := stateInquiryCognitiveRecall(t, b, row.ID+"/"+condition, at.Add(4*time.Second), stimulus)
			var selected []k.NodeID
			if p.PredictionAssessment != nil {
				selected = p.PredictionAssessment.NodeIDs
			}
			revisit := stateInquiryObserve(t, b, row.ID+"/"+condition+"/revisit", row.Scene, at.Add(5*time.Second))
			entry[condition] = map[string]any{"assessment": p.PredictionAssessment, "recalled": stateInquiryMatches(selected, population),
				"revisit": revisit.Questions, "selected": selected}
		}
		s1Check(t, os.Remove(check))
		recall = append(recall, entry)
	}
	agenda := uncaLoad(t, start)
	at := agenda.nowLocked().Add(time.Second)
	var plans []map[string]any
	for _, row := range rows[:16] {
		probe := stateInquiryProbe(t, agenda, row, at)
		uncertainty := 1.
		if probe.Assessment != nil {
			uncertainty = probe.Assessment.UnknownProbability
		}
		plan, err := agenda.PlanInquiry(uncertainty, at)
		s1Check(t, err)
		request, err := agenda.BuildInquiryRequest(plan)
		s1Check(t, err)
		plans = append(plans, map[string]any{"agenda": plan, "request": request})
		at = at.Add(time.Second)
	}
	s1Write(t, filepath.Join(out, "diagnostic.json"), map[string]any{"before": original, "after_cut": ablated, "cut": cut,
		"changes": conditions, "recall": recall, "agenda": plans})
}

func TestHorizonStateInquiryAdaptation(t *testing.T) {
	root, out, parent, arm := stateInquiryConfig(t)
	var panel stateInquiryPanel
	s1Read(t, filepath.Join(root, "education.json"), &panel)
	var held struct{ Adapted []stateInquiryRow }
	s1Read(t, filepath.Join(root, "held.json"), &held)
	start := stateInquiryCandidate(out, parent, arm)
	unseen := stateInquiryPanelAt(t, uncaLoad(t, start), held.Adapted)
	r := uncaLoad(t, start)
	at := r.nowLocked().Add(time.Second)
	for _, row := range panel.Adaptation {
		intro := inquiryState{Family: row.Scene.Family, Goal: row.Scene.Goal, Entity: row.Scene.Entity}
		stateInquiryObserve(t, r, row.ID+"/introduction", intro, at)
		at = at.Add(time.Second)
	}
	introduced := filepath.Join(out, "introduced.json")
	discoveryCheckpoint(t, r, introduced, at)
	identity := stateInquiryPanelAt(t, uncaLoad(t, introduced), held.Adapted)
	wal := creditOpen(t, filepath.Join(out, "adaptation.wal"), r)
	trace := phase3Trace(t, filepath.Join(out, "adaptation.jsonl"))
	for _, row := range panel.Adaptation {
		s1Check(t, trace.Encode(stateInquiryEducate(t, r, row, arm, at)))
		at = at.Add(4 * time.Second)
	}
	final := filepath.Join(out, "adapted.json")
	discoveryCheckpoint(t, r, final, at)
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	s1Write(t, filepath.Join(out, "adaptation-replay.json"), phase2Replay(t, introduced, final, filepath.Join(out, "adaptation.wal")))
	s1Write(t, filepath.Join(out, "adaptation.json"), map[string]any{"unseen": unseen, "identity": identity,
		"adapted": stateInquiryPanelAt(t, uncaLoad(t, final), held.Adapted)})
}

func TestHorizonStateInquiryRetention(t *testing.T) {
	root, out, parent, arm := stateInquiryConfig(t)
	var panel struct{ Held []stateInquiryRow }
	s1Read(t, filepath.Join(root, "held.json"), &panel)
	path := stateInquiryCandidate(out, parent, arm)
	r := uncaLoad(t, path)
	at := r.nowLocked().Add(time.Second)
	for i := 0; i < 8; i++ {
		stateInquiryObserve(t, r, "retention/interruption/"+strconv.Itoa(i),
			inquiryState{Family: 10, Goal: 3, Entity: 95 + i}, at)
		at = at.Add(time.Second)
	}
	shifted := filepath.Join(out, "retention-context.json")
	discoveryCheckpoint(t, r, shifted, at)
	journalPath := filepath.Join(out, "retention-delay.wal")
	journal := creditOpen(t, journalPath, r)
	at = at.Add(24 * time.Hour)
	stateInquiryObserve(t, r, "retention/delay", inquiryState{Family: 10, Goal: 3, Entity: 99}, at)
	delayed := filepath.Join(out, "retention-delay.json")
	discoveryCheckpoint(t, r, delayed, at)
	r.SetEventLog(nil)
	s1Check(t, journal.Close())
	s1Write(t, filepath.Join(out, "retention-delay-replay.json"), phase2Replay(t, shifted, delayed, journalPath))
	var phaseOne gapPanel
	s1Read(t, os.Getenv("HORIZON_GAP_PANEL"), &phaseOne)
	for name, candidate := range map[string]string{"immediate": path, "context": shifted, "24h": delayed} {
		s1Write(t, filepath.Join(out, "retained-"+name+".json"), stateInquiryPanelAt(t, uncaLoad(t, candidate), panel.Held))
		s1Write(t, filepath.Join(out, "retained-phase-one-"+name+".json"), gapReadPanel(t, candidate, phaseOne.Held))
	}
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

const gapModality = "virtual-question-lab"

type gapReading struct {
	Relation int
	Value    float64
}

type gapScene struct {
	Family   int
	Entity   int
	Observed []gapReading
}

type gapRow struct {
	ID, Group       string
	Scene, Answer   gapScene
	DonorAnswer     gapScene `json:"donor_answer"`
	Expected, Donor []int
	FollowUp        []int `json:"follow_up"`
}

type gapPanel struct {
	Training, Development, Held []gapRow
	Stages                      []int
}

type gapQuestion struct {
	Relation, Entity int
}

type gapProbe struct {
	ID, Group                                                           string
	Observed                                                            gapScene
	Expected                                                            []int
	Questions                                                           []gapQuestion
	Selected                                                            []k.NodeID
	Bindings                                                            []k.SensoryFieldBinding
	Assessment                                                          *k.PredictionAssessment
	ExternalCycles, Microsteps, MatchedAssociations, V6Reads, LatencyNS uint64
	Sequence                                                            uint64
}

func gapSetup(t *testing.T) (string, string, gapPanel) {
	t.Helper()
	parent, out, file := os.Getenv("HORIZON_GAP_PARENT"), os.Getenv("HORIZON_GAP_OUT"), os.Getenv("HORIZON_GAP_PANEL")
	if parent == "" || out == "" || file == "" {
		t.Skip("needs authenticated checkpoint, output directory and frozen panel")
	}
	var panel gapPanel
	s1Read(t, file, &panel)
	s1Check(t, os.MkdirAll(out, 0700))
	return parent, out, panel
}

func gapFrame(id, episode string, at time.Time, fields []SensorField) SensorObservation {
	return SensorObservation{
		SampleID: id, Source: "virtual-question-lab", SessionID: episode,
		Modality: gapModality, Timestamp: at, Confidence: 1,
		Fields: fields, Provenance: SensorProvenance{Adapter: "physical-frame-v1"},
	}
}

func gapField(kind string, value float64) SensorField {
	return SensorField{FieldID: kind, Kind: kind, GroupID: "virtual-lab", Values: []float64{value}}
}

func gapSceneFrame(id, episode string, at time.Time, scene gapScene) SensorObservation {
	fields := []SensorField{
		gapField(fmt.Sprintf("environment/%d", scene.Family), .8),
		gapField(fmt.Sprintf("entity/%d", scene.Entity), .8),
	}
	for _, reading := range scene.Observed {
		fields = append(fields, gapField(fmt.Sprintf("reading/%d", reading.Relation), reading.Value))
	}
	return gapFrame(id, episode, at, fields)
}

// Request channels describe the output mechanics of the simulator. The readout
// only decodes a complete population actually selected by the canonical runtime.
func gapQuestionFrame(id, episode string, at time.Time, entity int, relations []int) SensorObservation {
	fields := make([]SensorField, 0, max(1, len(relations)))
	if len(relations) == 0 {
		fields = append(fields, gapField("channel-idle", .8))
	}
	for _, relation := range relations {
		fields = append(fields, gapField(fmt.Sprintf("request/%d/%d", relation, entity), .8))
	}
	return gapFrame(id, episode, at, fields)
}

func gapDecode(r *BrainRuntime, selected []k.NodeID) []gapQuestion {
	if len(selected) == 0 {
		return nil
	}
	var output []gapQuestion
	for _, p := range r.brain.ProjectionPopulations {
		if p.Scope == nil || p.Scope.Modality != gapModality || len(p.Units) == 0 {
			continue
		}
		parts := strings.Split(p.Scope.Field, "/")
		if len(parts) != 3 || parts[0] != "request" {
			continue
		}
		if !slices.ContainsFunc(p.Units, func(u k.PopulationUnit) bool { return !slices.Contains(selected, u.NodeID) }) {
			relation, e1 := strconv.Atoi(parts[1])
			entity, e2 := strconv.Atoi(parts[2])
			if e1 == nil && e2 == nil {
				output = append(output, gapQuestion{relation, entity})
			}
		}
	}
	slices.SortFunc(output, func(a, b gapQuestion) int {
		if a.Entity != b.Entity {
			return a.Entity - b.Entity
		}
		return a.Relation - b.Relation
	})
	return slices.Compact(output)
}

func gapLearn(t *testing.T, r *BrainRuntime, id, episode string, a, b CognitiveInterpretation, at time.Time) {
	t.Helper()
	_, err := r.LearnExperience(learning.Experience{
		NeuralSequence: [][]k.NodeID{idtPopulation(a), idtPopulation(b)},
		ExperienceID:   id, EpisodeID: episode, IndependenceGroup: episode,
		Source: "question-lab-demonstration", Weight: .8, Confidence: .8, Reliability: 1,
	}, at)
	s1Check(t, err)
}

func gapEducate(t *testing.T, r *BrainRuntime, row gapRow, arm string, at time.Time) map[string]any {
	t.Helper()
	id := row.ID
	scene := gapSceneFrame(id+"/scene", id, at, row.Scene)
	answer, questions := row.Answer, row.Expected
	if arm == "F" {
		answer, questions = row.DonorAnswer, row.Donor
	}
	request := gapQuestionFrame(id+"/request", id, at.Add(time.Second), row.Scene.Entity, questions)
	fact := gapSceneFrame(id+"/fact", id, at.Add(2*time.Second), answer)
	next := gapQuestionFrame(id+"/next", id, at.Add(3*time.Second), answer.Entity, row.FollowUp)
	switch arm {
	case "B", "E":
		request = gapSceneFrame(id+"/request", id, at.Add(time.Second), row.Scene)
		next = gapSceneFrame(id+"/next", id, at.Add(3*time.Second), answer)
	case "C":
		fact = gapQuestionFrame(id+"/fact", id, at.Add(2*time.Second), row.Scene.Entity, questions)
		next = gapQuestionFrame(id+"/next", id, at.Add(3*time.Second), row.Scene.Entity, nil)
	}
	seen := idtObservation(t, r, scene)
	first := idtObservation(t, r, request)
	second := idtObservation(t, r, fact)
	last := idtObservation(t, r, next)
	updates := 0
	if arm != "B" {
		gapLearn(t, r, id+"/pair-1", id, seen, first, next.Timestamp)
		gapLearn(t, r, id+"/pair-2", id, first, second, next.Timestamp)
		gapLearn(t, r, id+"/pair-3", id, second, last, next.Timestamp)
		updates = 3
	}
	return map[string]any{"observations": []SensorObservation{scene, request, fact, next},
		"bindings":         [][]k.SensoryFieldBinding{seen.SensorBindings, first.SensorBindings, second.SensorBindings, last.SensorBindings},
		"explicit_updates": updates,
	}
}

func gapObserve(t *testing.T, r *BrainRuntime, row gapRow, at time.Time) gapProbe {
	t.Helper()
	frame := gapSceneFrame(row.ID, row.ID, at, row.Scene)
	before, micros := r.LastSequence(), r.activation.Microsteps()
	begin := time.Now()
	result := idtObservation(t, r, frame)
	elapsed := uint64(time.Since(begin).Nanoseconds())
	ticks := r.LastSequence() - before
	if ticks != 1 {
		t.Fatalf("%s produced %d external cycles", row.ID, ticks)
	}
	matches := 0
	if witness := r.activation.SnapshotState().ObservationPrediction; witness != nil {
		matches = len(witness.Patterns)
	}
	v6Reads := uint64(0)
	if result.Composition != nil {
		v6Reads = 1
	}
	return gapProbe{ID: row.ID, Group: row.Group, Observed: row.Scene,
		Expected: row.Expected, Questions: gapDecode(r, result.Answer.NodeIDs),
		Selected: result.Answer.NodeIDs, Bindings: result.SensorBindings, Assessment: result.Answer.PredictionAssessment,
		ExternalCycles: ticks, Microsteps: r.activation.Microsteps() - micros,
		MatchedAssociations: uint64(matches), V6Reads: v6Reads, LatencyNS: elapsed, Sequence: r.LastSequence()}
}

func gapReadPanel(t *testing.T, path string, rows []gapRow) []gapProbe {
	r := uncaLoad(t, path)
	at := r.nowLocked().Add(time.Second)
	probes := make([]gapProbe, 0, len(rows))
	for _, row := range rows {
		probes = append(probes, gapObserve(t, r, row, at))
		at = at.Add(time.Second)
	}
	return probes
}

func gapPath(out, arm string, n int) string {
	return filepath.Join(out, arm, fmt.Sprintf("stage-%03d.json", n))
}

func gapStageFile(parent, out, arm string, stage int) string {
	if stage == 0 || arm == "A" || arm == "B" {
		return parent
	}
	return gapPath(out, arm, stage)
}

func gapArms() []string {
	selected := os.Getenv("HORIZON_GAP_ARM")
	if selected != "" {
		return []string{selected}
	}
	return []string{"A", "B", "C", "D", "E", "F"}
}

func TestHorizonKnowledgeGapEducation(t *testing.T) {
	parent, out, panel := gapSetup(t)
	for _, arm := range gapArms() {
		t.Run(arm, func(t *testing.T) {
			r := uncaLoad(t, parent)
			dir := filepath.Join(out, arm)
			s1Check(t, os.MkdirAll(dir, 0700))
			if arm == "A" {
				s1Write(t, filepath.Join(dir, "development-000.json"), gapReadPanel(t, parent, panel.Development))
				return
			}
			wal := creditOpen(t, filepath.Join(dir, "education.wal"), r)
			trace := phase3Trace(t, filepath.Join(dir, "education.jsonl"))
			at := r.nowLocked().Add(time.Second)
			start := 0
			for _, stage := range panel.Stages {
				begin := time.Now()
				for _, row := range panel.Training[start:stage] {
					s1Check(t, trace.Encode(gapEducate(t, r, row, arm, at)))
					at = at.Add(4 * time.Second)
				}
				path := gapPath(out, arm, stage)
				discoveryCheckpoint(t, r, path, at)
				s1Write(t, filepath.Join(dir, fmt.Sprintf("inventory-%03d.json", stage)), map[string]any{
					"inventory": discoveryInventory(r, path), "elapsed_ns": time.Since(begin).Nanoseconds(),
				})
				if arm != "B" || stage == 0 {
					probes := gapReadPanel(t, gapStageFile(parent, out, arm, stage), panel.Development)
					s1Write(t, filepath.Join(dir, fmt.Sprintf("development-%03d.json", stage)), probes)
				}
				start = stage
				t.Logf("arm %s %d experiences", arm, stage)
			}
			r.SetEventLog(nil)
			s1Check(t, wal.Close())
		})
	}
}

func TestHorizonKnowledgeGapHeld(t *testing.T) {
	parent, out, panel := gapSetup(t)
	last := panel.Stages[len(panel.Stages)-1]
	for _, arm := range gapArms() {
		t.Run(arm, func(t *testing.T) {
			probes := gapReadPanel(t, gapStageFile(parent, out, arm, last), panel.Held)
			s1Write(t, filepath.Join(out, arm, "held.json"), probes)
		})
	}
}

func TestHorizonKnowledgeGapAnswer(t *testing.T) {
	parent, out, panel := gapSetup(t)
	arm := "D"
	start := gapStageFile(parent, out, arm, panel.Stages[len(panel.Stages)-1])
	r := uncaLoad(t, start)
	dir := filepath.Join(out, arm)
	r.SetEventLog(nil)
	walPath := filepath.Join(dir, "answer.wal")
	wal := creditOpen(t, walPath, r)
	at := r.nowLocked().Add(time.Second)
	var records []map[string]any
	for _, row := range panel.Held {
		if row.Group != "answer-loop" {
			continue
		}
		row.ID += "/interactive"
		prior := gapObserve(t, r, row, at)
		entry := map[string]any{"before": prior, "expected_follow_up": row.FollowUp}
		facts := gapScene{Family: row.Scene.Family, Entity: row.Scene.Entity, Observed: slices.Clone(row.Scene.Observed)}
		var delivered []gapReading
		for _, reading := range row.Answer.Observed {
			if slices.Contains(prior.Questions, gapQuestion{reading.Relation, row.Scene.Entity}) &&
				!slices.ContainsFunc(facts.Observed, func(f gapReading) bool { return f.Relation == reading.Relation }) {
				delivered = append(delivered, reading)
				facts.Observed = append(facts.Observed, reading)
			}
		}
		if len(delivered) > 0 {
			entry["delivered"] = delivered
			after := gapRow{ID: row.ID + "/answer", Group: row.Group, Scene: facts, Expected: row.FollowUp}
			entry["after"] = gapObserve(t, r, after, at.Add(time.Second))
			entry["revisit"] = gapObserve(t, r, gapRow{ID: row.ID + "/revisit", Group: row.Group, Scene: row.Scene}, at.Add(6*time.Second))
		}
		records = append(records, entry)
		at = at.Add(8 * time.Second)
	}
	final := filepath.Join(dir, "answer-final.json")
	discoveryCheckpoint(t, r, final, at)
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	s1Write(t, filepath.Join(dir, "answer-loop.json"), records)
	s1Write(t, filepath.Join(dir, "answer-replay.json"), phase2Replay(t, start, final, walPath))
}

func TestHorizonKnowledgeGapReplay(t *testing.T) {
	parent, out, panel := gapSetup(t)
	last := panel.Stages[len(panel.Stages)-1]
	for _, arm := range gapArms() {
		if arm == "A" {
			continue
		}
		t.Run(arm, func(t *testing.T) {
			dir := filepath.Join(out, arm)
			s1Write(t, filepath.Join(dir, "replay.json"),
				phase2Replay(t, parent, gapPath(out, arm, last), filepath.Join(dir, "education.wal")))
		})
	}
}

func TestHorizonKnowledgeGapLineage(t *testing.T) {
	parent, out, _ := gapSetup(t)
	base, wal := os.Getenv("HORIZON_GAP_C_PARENT"), os.Getenv("HORIZON_GAP_GOAL_WAL")
	if base == "" || wal == "" {
		t.Fatal("missing pre-goal checkpoint or WAL")
	}
	s1Write(t, filepath.Join(out, "lineage.json"), phase2Replay(t, base, parent, wal))
}

func TestHorizonKnowledgeGapHistorical(t *testing.T) {
	parent, out, panel := gapSetup(t)
	history := idtSetup(t).Panel
	for _, stage := range panel.Stages {
		t.Run(fmt.Sprint(stage), func(t *testing.T) {
			path := gapStageFile(parent, out, "D", stage)
			r := uncaLoad(t, path)
			relays := idtReadout(r, idtOutcome, false)
			context := idtReadout(r, idtContextOutput, false)
			stamp := r.nowLocked().Add(time.Second)
			var combinations, goals []idtProbe
			pairs := 0
			for _, row := range history.Held {
				if row.Split != "recombination" && row.Split != "new-combination" {
					continue
				}
				p := idtProbeSensor(t, r, idtCue(row, stamp, "gap-historical/"+row.ID, false, false), relays)
				p.Expected, p.Split = row.Expected, row.Split
				combinations = append(combinations, p)
				stamp = stamp.Add(time.Second)
			}
			if len(combinations) != 64 {
				t.Fatalf("historical combination panel size %d", len(combinations))
			}
			for i := 0; i < 32; i++ {
				color := math.Copysign(.61+.002*float64(i), float64(2*(i%2)-1))
				correct := 0
				for _, goal := range []int{-1, 1} {
					id := fmt.Sprintf("gap-historical-goal-%02d-%d", i, goal)
					frame := idtContextFrame(id, stamp, goal, color, -color, false)
					p := idtProbeSensor(t, r, frame, context)
					p.Expected, p.Split = math.Copysign(.83, -float64(goal)*color), "goal-switch"
					if p.Predicted != nil && *p.Predicted*p.Expected > 0 {
						correct++
					}
					goals = append(goals, p)
					stamp = stamp.Add(time.Second)
				}
				if correct == 2 {
					pairs++
				}
			}
			s1Write(t, filepath.Join(out, fmt.Sprintf("historical-%03d.json", stage)), map[string]any{
				"checkpoint": discoveryInventory(r, path), "combinations": idtSummarize(combinations, 0, true),
				"goal_pairs_correct": pairs, "goals": idtSummarize(goals, 0, true),
				"combination_trace": combinations, "goal_trace": goals,
			})
		})
	}
}

func gapCut(r, parent *BrainRuntime) [2]int {
	parents := make(map[k.PatternID]bool)
	for _, p := range parent.brain.Patterns.All() {
		parents[p.ID] = true
	}
	requests := make(map[k.NodeID]bool)
	for _, p := range r.brain.ProjectionPopulations {
		if p.Scope != nil && p.Scope.Modality == gapModality && strings.HasPrefix(p.Scope.Field, "request/") {
			for _, unit := range p.Units {
				requests[unit.NodeID] = true
			}
		}
	}
	var cut [2]int
	for _, p := range r.brain.Patterns.All() {
		if !parents[p.ID] && requests[p.Result] && p.Weight > 0 {
			p.Weight, p.Confidence = 0, 0
			cut[0]++
		}
	}
	for _, node := range r.brain.Registry.Nodes() {
		for _, edge := range node.OutboundAll() {
			if requests[edge.TargetID] && !edge.Inhibitory && edge.Dynamic.Weight > 0 {
				edge.Weight, edge.Dynamic.Weight = 0, 0
				cut[1]++
			}
		}
	}
	return cut
}

func TestHorizonKnowledgeGapDiagnostics(t *testing.T) {
	parent, out, panel := gapSetup(t)
	base := gapStageFile(parent, out, "D", panel.Stages[len(panel.Stages)-1])
	var rows []gapRow
	for _, row := range panel.Held {
		if row.Group == "answer-loop" {
			rows = append(rows, row)
		}
	}
	original := gapReadPanel(t, base, rows)
	cutBrain := uncaLoad(t, base)
	cut := gapCut(cutBrain, uncaLoad(t, parent))
	at := cutBrain.nowLocked().Add(time.Second)
	var afterCut []gapProbe
	for _, row := range rows {
		afterCut = append(afterCut, gapObserve(t, cutBrain, row, at))
		at = at.Add(time.Second)
	}
	var interventions []map[string]any
	for _, change := range []string{"add", "remove", "entity", "context"} {
		altered := make([]gapRow, 0, len(rows))
		for _, row := range rows {
			row.ID += "/" + change
			switch change {
			case "add":
				row.Scene, row.Expected = row.Answer, nil
			case "remove":
				row.Scene.Observed = nil
				roles := []int{row.Scene.Family * 2, row.Scene.Family*2 + 1}
				row.Expected = roles
			case "entity":
				row.Scene.Entity ^= 1
			case "context":
				row.Scene.Family, row.Expected = 8, nil
			}
			altered = append(altered, row)
		}
		observed := gapReadPanel(t, base, altered)
		interventions = append(interventions, map[string]any{"change": change, "traces": observed})
	}
	legacy := uncaLoad(t, parent)
	at = legacy.nowLocked().Add(time.Second)
	var agenda []map[string]any
	for _, row := range rows[:16] {
		p := gapObserve(t, legacy, row, at)
		uncertainty := 1.
		if p.Assessment != nil {
			uncertainty = p.Assessment.UnknownProbability
		}
		plan, err := legacy.PlanInquiry(uncertainty, at)
		s1Check(t, err)
		request, err := legacy.BuildInquiryRequest(plan)
		s1Check(t, err)
		agenda = append(agenda, map[string]any{"probe": p, "agenda": plan, "request": request})
		at = at.Add(time.Second)
	}
	s1Write(t, filepath.Join(out, "diagnostics.json"), map[string]any{
		"cut_patterns": cut[0], "cut_synapses": cut[1], "original": original,
		"after_cut": afterCut, "interventions": interventions, "legacy_inquiry": agenda,
	})
}

// Supplemental checks use response forms as physical measurements. The
// variation is applied only after the runtime has emitted a request.
func TestHorizonKnowledgeGapAnswerQuality(t *testing.T) {
	parent, out, panel := gapSetup(t)
	path := gapStageFile(parent, out, "D", panel.Stages[len(panel.Stages)-1])
	report := map[string][]map[string]any{}
	for _, mode := range []string{"complete", "partial-range", "ambiguous", "irrelevant", "contradictory", "no-reading", "changed"} {
		r := uncaLoad(t, path)
		at := r.nowLocked().Add(time.Second)
		for _, row := range panel.Held {
			if row.Group != "answer-loop" {
				continue
			}
			row.ID += "/" + mode
			before := gapObserve(t, r, row, at)
			entry := map[string]any{"before": before}
			target := row.Expected[0]
			if !slices.Contains(before.Questions, gapQuestion{target, row.Scene.Entity}) {
				report[mode] = append(report[mode], entry)
				at = at.Add(10 * time.Second)
				continue
			}
			var actual float64
			for _, measurement := range row.Answer.Observed {
				if measurement.Relation == target {
					actual = measurement.Value
				}
			}
			frame := gapSceneFrame(row.ID+"/response", row.ID, at.Add(time.Second), row.Scene)
			instrument := func(name, kind string, first float64, other ...float64) SensorField {
				field := gapField(kind, first)
				field.FieldID = name
				field.Values = append(field.Values, other...)
				return field
			}
			kind := fmt.Sprintf("reading/%d", target)
			switch mode {
			case "complete":
				frame.Fields = append(frame.Fields, gapField(kind, actual))
			case "partial-range":
				frame.Fields = append(frame.Fields, instrument("interval-meter", kind+"/interval", actual-.12, actual+.12))
			case "ambiguous":
				frame.Fields = append(frame.Fields, instrument("coarse-meter", kind+"/candidates", actual, -actual))
			case "irrelevant":
				frame.Fields = append(frame.Fields, gapField(fmt.Sprintf("reading/%d", 16+row.Scene.Family), .19))
			case "contradictory":
				frame.Fields = append(frame.Fields, instrument("meter-one", kind, actual), instrument("meter-two", kind, -actual))
			case "changed":
				frame.Fields = append(frame.Fields, gapField(kind, actual))
				idtObservation(t, r, frame)
				frame.SampleID += "/changed"
				frame.Timestamp = at.Add(2 * time.Second)
				actual = -actual
				frame.Fields[len(frame.Fields)-1].Values = []float64{actual}
			}
			after := idtObservation(t, r, frame)
			entry["frame"], entry["bindings"] = frame, after.SensorBindings
			entry["after"] = gapDecode(r, after.Answer.NodeIDs)
			entry["assessment"] = after.Answer.PredictionAssessment
			if mode == "complete" || mode == "changed" {
				for _, binding := range after.SensorBindings {
					if binding.FieldID == kind {
						entry["delivered"] = actual
						entry["answer_population"] = binding.Population
					}
				}
				gapObserve(t, r, gapRow{ID: row.ID + "/interruption", Group: "interruption",
					Scene: gapScene{Family: 8, Entity: 3}}, at.Add(3*time.Second))
				probe, err := r.CognitiveProcess(Event{
					ID: row.ID + "/recalled-request", Timestamp: at.Add(4 * time.Second),
					Source: "cognition-diagnostic", Modality: gapModality, Cycles: 1,
					StimulusNodeIDs: before.Selected,
				})
				s1Check(t, err)
				entry["recall_assessment"] = probe.PredictionAssessment
				if probe.PredictionAssessment != nil {
					selected := probe.PredictionAssessment.NodeIDs
					if ids, ok := entry["answer_population"].([]k.NodeID); ok && len(ids) > 0 {
						entry["recall_includes_answer_population"] = !slices.ContainsFunc(ids, func(id k.NodeID) bool {
							return !slices.Contains(selected, id)
						})
					}
				}
			}
			report[mode] = append(report[mode], entry)
			at = at.Add(10 * time.Second)
		}
	}
	s1Write(t, filepath.Join(out, "answer-quality.json"), report)
}

func TestHorizonKnowledgeGapHistoricalFull(t *testing.T) {
	_, out, _ := gapSetup(t)
	cfg := idtSetup(t)
	r := uncaLoad(t, cfg.Parent)
	traces := idtReadPanel(t, r, cfg.Panel.Held, "archived-panel-order", false)
	idtWritePanel(t, filepath.Join(out, "historical-full-"+os.Getenv("HORIZON_GAP_LABEL")+".json"), traces, 0, true)
}

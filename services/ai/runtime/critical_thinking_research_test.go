//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"github.com/project-horizon/horizon-core/services/ai/learning"
)

const ctModality = "virtual-comparison-instruments"
const ctCadence = 9 * time.Second

type ctField struct {
	Name  string
	Value float64
}

func (f *ctField) UnmarshalJSON(data []byte) error {
	var fields []json.RawMessage
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	if len(fields) != 2 {
		return fmt.Errorf("expected name and measurement")
	}
	if err := json.Unmarshal(fields[0], &f.Name); err != nil {
		return err
	}
	return json.Unmarshal(fields[1], &f.Value)
}

type ctScene struct {
	ID, Family   string
	Basic, Extra []ctField
	Fact         *float64
}

type ctDemonstration struct{ Verdict, Request, Follow string }

func ctSettings(t *testing.T) (string, string, string, string) {
	t.Helper()
	root, out, parent, arm := os.Getenv("CT_PROTOCOL"), os.Getenv("CT_OUT"), os.Getenv("CT_PARENT"), os.Getenv("CT_ARM")
	if root == "" || out == "" || parent == "" {
		t.Skip("requires an authenticated checkpoint and frozen fixtures")
	}
	s1Check(t, os.MkdirAll(out, 0700))
	return root, out, parent, arm
}

func ctFrame(id, session string, at time.Time, fields ...SensorField) SensorObservation {
	return SensorObservation{
		SampleID: id, SessionID: session, Source: "comparison-lab", Modality: ctModality,
		Timestamp: at, Fields: fields, Confidence: 1,
		Provenance: SensorProvenance{Adapter: "simulated-instrument-record"},
	}
}

func ctCue(scene ctScene, id string, at time.Time, rich, verify bool) SensorObservation {
	fields := make([]SensorField, 0, len(scene.Basic)+len(scene.Extra)+1)
	for _, v := range scene.Basic {
		fields = append(fields, gapField(v.Name, v.Value))
	}
	if rich {
		for _, v := range scene.Extra {
			fields = append(fields, gapField(v.Name, v.Value))
		}
	}
	if verify {
		fields = append(fields, gapField("instrument-mode", .8))
	}
	return ctFrame(id, scene.ID, at, fields...)
}

func ctTeacher(demo ctDemonstration, id, session string, at time.Time) SensorObservation {
	fields := []SensorField{gapField("verdict/"+demo.Verdict, .8)}
	if demo.Request != "" {
		fields = append(fields, gapField("request/"+demo.Request, .8))
	}
	return ctFrame(id, session, at, fields...)
}

func ctMeter(id, session, family string, at time.Time, value *float64, corrupted bool) SensorObservation {
	if value == nil {
		return ctFrame(id, session, at, gapField("meter-status", -.8))
	}
	measured := *value
	if corrupted {
		measured = -measured
	}
	return ctFrame(id, session, at, gapField("meter/"+family, measured))
}

func ctLearn(t *testing.T, r *BrainRuntime, id, session string, a, b CognitiveInterpretation, at time.Time) {
	t.Helper()
	_, err := r.LearnExperience(learning.Experience{
		NeuralSequence: [][]k.NodeID{idtPopulation(a), idtPopulation(b)}, ExperienceID: id,
		EpisodeID: session, IndependenceGroup: session, Source: "comparison-lab-educator",
		Weight: .8, Confidence: .8, Reliability: 1,
	}, at)
	s1Check(t, err)
}

type ctDecoded struct {
	Verdicts []string
	Requests []string
	Values   map[string][]float64
}

func ctDecode(r *BrainRuntime, released []k.NodeID) ctDecoded {
	readout := ctDecoded{Values: map[string][]float64{}}
	if len(released) == 0 {
		return readout
	}
	for _, p := range r.brain.ProjectionPopulations {
		if p.Scope == nil || p.Scope.Modality != ctModality || len(p.Units) != 4 {
			continue
		}
		if slices.ContainsFunc(p.Units, func(u k.PopulationUnit) bool { return !slices.Contains(released, u.NodeID) }) {
			continue
		}
		port, name, ok := strings.Cut(p.Scope.Field, "/")
		if !ok {
			continue
		}
		switch port {
		case "verdict":
			readout.Verdicts = append(readout.Verdicts, name)
		case "request":
			readout.Requests = append(readout.Requests, name)
		case "meter":
			readout.Values[name] = append(readout.Values[name], p.Prototype[0])
		}
	}
	slices.Sort(readout.Verdicts)
	slices.Sort(readout.Requests)
	for _, values := range readout.Values {
		slices.Sort(values)
	}
	return readout
}

type ctTrace struct {
	Sensor                      SensorObservation
	Selected, Active            []k.NodeID
	Bindings                    []k.SensoryFieldBinding
	Decoded                     ctDecoded
	Assessment                  *k.PredictionAssessment
	Agenda                      *InquiryAgenda
	Composition                 bool
	PredictionError, Confidence float64
	PatternCredit               map[k.PatternID]float64
	LatencyNS                   int64
	Sequence, Microsteps        uint64
}

func ctObserve(t *testing.T, r *BrainRuntime, frame SensorObservation) (CognitiveInterpretation, ctTrace) {
	t.Helper()
	micros, seq := r.activation.Microsteps(), r.LastSequence()
	start := time.Now()
	out := idtObservation(t, r, frame)
	elapsed := time.Since(start)
	if r.LastSequence() != seq+1 {
		t.Fatalf("%s: expected one sensor transaction", frame.SampleID)
	}
	trace := ctTrace{
		Sensor: frame, Selected: out.Answer.NodeIDs, Active: out.State.ActiveNodeIDs, Decoded: ctDecode(r, out.Answer.NodeIDs),
		Bindings: out.SensorBindings, Assessment: out.Answer.PredictionAssessment, Agenda: out.InquiryAgenda,
		Composition: out.Composition != nil, PredictionError: out.State.PredictionError, Confidence: out.Answer.Confidence,
		Sequence: r.LastSequence(), LatencyNS: elapsed.Nanoseconds(), Microsteps: r.activation.Microsteps() - micros,
	}
	if witness := r.activation.SnapshotState().ObservationPrediction; witness != nil {
		trace.PatternCredit = witness.Patterns
	}
	return out, trace
}

func ctBind(r *BrainRuntime, prior ctTrace, meter *SensorObservation, channel string) bool {
	pending, exists := r.activation.SnapshotState().Pending[prior.Sensor.SampleID]
	if !exists || !slices.Equal(pending.Output, prior.Selected) || len(prior.Selected) == 0 {
		return false
	}
	if channel == "request" && !slices.Contains(prior.Decoded.Requests, "measure") {
		return false
	}
	if channel == "verify" && len(prior.Decoded.Values) == 0 {
		return false
	}
	meter.ObservedFeedbackTo, meter.ConsumedPopulation = prior.Sensor.SampleID, slices.Clone(prior.Selected)
	return true
}

func TestHorizonCriticalBaseline(t *testing.T) {
	_, out, parent, _ := ctSettings(t)
	history := os.Getenv("CT_HISTORY")
	old := uncaLoad(t, filepath.Join(history, "parent.json"))
	r := uncaLoad(t, parent)
	replay := phase2Replay(t, filepath.Join(history, "parent.json"), parent, filepath.Join(history, "results-v2/D/education.wal"))
	s1Write(t, filepath.Join(out, "integrity.json"), map[string]any{
		"previous": discoveryInventory(old, filepath.Join(history, "parent.json")), "actual": discoveryInventory(r, parent), "replay": replay,
	})
	for _, item := range []struct{ name, file string }{
		{"actual", parent}, {"pre-relay", filepath.Join(history, "parent.json")}, {"ec8295a-E", filepath.Join(history, "archive-E.json")},
	} {
		dir := filepath.Join(out, item.name)
		s1Check(t, os.MkdirAll(dir, 0700))
		ctGoalPanel(t, uncaLoad(t, item.file), filepath.Join(dir, "goal.json"))
	}
}

func ctGoalPanel(t *testing.T, r *BrainRuntime, path string) {
	measured := idtReadout(r, idtContextOutput, false)
	stamp := r.nowLocked().Add(time.Second)
	rows := make([]idtProbe, 0, 64)
	count := 0
	for i := 0; i < 32; i++ {
		color := math.Copysign(.61+.002*float64(i), float64(2*(i%2)-1))
		correct := 0
		for _, goal := range []int{-1, 1} {
			sensor := idtContextFrame(fmt.Sprintf("ct-retention-goal-%d-%d", i, goal), stamp, goal, color, -color, false)
			row := idtProbeSensor(t, r, sensor, measured)
			row.Expected = math.Copysign(.83, -float64(goal)*color)
			if row.Predicted != nil && *row.Predicted*row.Expected > 0 {
				correct++
			}
			rows = append(rows, row)
			stamp = stamp.Add(time.Second)
		}
		if correct == 2 {
			count++
		}
	}
	s1Write(t, path, map[string]any{"both_correct": count, "pairs": 32, "traces": rows})
}

func TestHorizonCriticalEducation(t *testing.T) {
	root, out, parent, arm := ctSettings(t)
	if !slices.Contains([]string{"B", "C", "D", "E", "F"}, arm) {
		t.Fatal("invalid educational arm")
	}
	var scenes []ctScene
	var demos map[string]ctDemonstration
	s1Read(t, filepath.Join(root, "training.json"), &scenes)
	s1Read(t, filepath.Join(root, "demonstrations.json"), &demos)
	if len(scenes) != 200 || len(demos) != 200 {
		t.Fatal("changed curriculum")
	}
	r := uncaLoad(t, parent)
	walPath := filepath.Join(out, "education.wal")
	wal := creditOpen(t, walPath, r)
	log := phase3Trace(t, filepath.Join(out, "education.jsonl"))
	at := r.nowLocked().Add(time.Second)
	for i, scene := range scenes {
		rich, factual := arm != "C", arm == "E" || arm == "F"
		cue := ctCue(scene, scene.ID+"/cue", at, rich, false)
		if factual {
			cue.TrackContribution = "forecast"
		}
		first, firstTrace := ctObserve(t, r, cue)
		output := ctTeacher(demos[scene.ID], scene.ID+"/output", scene.ID, at.Add(time.Second))
		if arm == "B" {
			output = ctCue(scene, output.SampleID, output.Timestamp, true, false)
		}
		shown, shownTrace := ctObserve(t, r, output)
		if arm != "B" {
			ctLearn(t, r, scene.ID+"/operator", scene.ID, first, shown, output.Timestamp)
		}

		verified := ctCue(scene, scene.ID+"/verify", at.Add(2*time.Second), rich, true)
		if factual {
			verified.TrackContribution = "forecast"
		}
		verify, verifyTrace := ctObserve(t, r, verified)
		meter := ctMeter(scene.ID+"/meter", scene.ID, scene.Family, at.Add(3*time.Second), scene.Fact, arm == "F")
		accepted := factual && scene.Fact != nil && ctBind(r, verifyTrace, &meter, "verify")
		knownBefore := len(r.brain.Patterns.All())
		fact, factTrace := ctObserve(t, r, meter)
		answered := ctCue(scene, scene.ID+"/answered", at.Add(4*time.Second), rich, false)
		answered.Fields = append(answered.Fields, meter.Fields...)
		seenAnswer, answeredTrace := ctObserve(t, r, answered)
		boundDelta := len(r.brain.Patterns.All()) - knownBefore
		if arm != "B" {
			from, to := first, shown
			if factual && scene.Fact != nil {
				from, to = verify, fact
			}
			ctLearn(t, r, scene.ID+"/evidence", scene.ID, from, to, answered.Timestamp)
			if factual && scene.Fact != nil {
				ctLearn(t, r, scene.ID+"/recall", scene.ID, first, fact, answered.Timestamp)
			} else {
				ctLearn(t, r, scene.ID+"/recall-control", scene.ID, first, shown, answered.Timestamp)
			}
		}
		follow := ctTeacher(ctDemonstration{Verdict: demos[scene.ID].Verdict, Request: demos[scene.ID].Follow}, scene.ID+"/follow", scene.ID, at.Add(5*time.Second))
		if arm == "B" {
			follow = ctCue(scene, follow.SampleID, follow.Timestamp, true, false)
		}
		shownFollow, followTrace := ctObserve(t, r, follow)
		if arm != "B" {
			ctLearn(t, r, scene.ID+"/follow", scene.ID, seenAnswer, shownFollow, follow.Timestamp)
		}
		s1Check(t, log.Encode(map[string]any{
			"id": scene.ID, "cue": firstTrace, "teacher": shownTrace, "forecast": verifyTrace,
			"meter": factTrace, "answered": answeredTrace, "follow": followTrace, "receipt": accepted, "patterns_during_receipt": boundDelta,
		}))
		at = at.Add(ctCadence)
		if i == 39 || i == 99 || i == len(scenes)-1 {
			stage := filepath.Join(out, fmt.Sprintf("stage-%03d.json", i+1))
			discoveryCheckpoint(t, r, stage, at)
			s1Write(t, stage+".inventory", discoveryInventory(r, stage))
		}
	}
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	s1Write(t, filepath.Join(out, "replay.json"), phase2Replay(t, parent, filepath.Join(out, "stage-200.json"), walPath))
}

func TestHorizonCriticalReplay(t *testing.T) {
	_, out, parent, _ := ctSettings(t)
	s1Write(t, filepath.Join(out, "replay.json"),
		phase2Replay(t, parent, filepath.Join(out, "stage-200.json"), filepath.Join(out, "education.wal")))
}

func ctContext(id, session string, stamp time.Time) SensorObservation {
	return ctFrame(id, session, stamp, gapField("other-instrument", .72))
}

func ctEvalAt(t *testing.T, parent string) time.Time {
	t.Helper()
	return uncaLoad(t, parent).nowLocked().Add(1*time.Second + 200*ctCadence + time.Second)
}

// ctCutMeterPatterns is applied only to a restored diagnostic copy.
func ctCutMeterPatterns(r *BrainRuntime, historical map[k.PatternID]bool) int {
	meter := make(map[k.NodeID]bool)
	for _, population := range r.brain.ProjectionPopulations {
		if population.Scope == nil || population.Scope.Modality != ctModality ||
			!strings.HasPrefix(population.Scope.Field, "meter/") {
			continue
		}
		for _, unit := range population.Units {
			meter[unit.NodeID] = true
		}
	}
	count := 0
	for _, pattern := range r.brain.Patterns.All() {
		if !historical[pattern.ID] && meter[pattern.Result] && pattern.Weight > 0 {
			pattern.Weight = 0
			count++
		}
	}
	return count
}

func TestHorizonCriticalPanel(t *testing.T) {
	root, out, parent, arm := ctSettings(t)
	var scenes []ctScene
	split := os.Getenv("CT_SPLIT")
	if split != "development" && split != "held" {
		t.Fatal("choose frozen evaluation split")
	}
	s1Read(t, filepath.Join(root, split+".json"), &scenes)
	path := os.Getenv("CT_CANDIDATE")
	if path == "" {
		path = parent
	}
	rich := os.Getenv("CT_VIEW") != "basic"
	mode := os.Getenv("CT_MODE")
	if mode == "" {
		mode = "cold"
	}
	cadence := ctCadence
	if os.Getenv("CT_LONG_GAP") == "1" {
		// Leave the existing receipt expiry window between independent episodes.
		cadence = 121 * time.Second
	}
	r := uncaLoad(t, path)
	stamp := ctEvalAt(t, parent)
	if r.nowLocked().After(stamp) {
		stamp = r.nowLocked().Add(time.Second)
	}
	cut := 0
	switch mode {
	case "ablated":
		cut = continuityCut(r, continuityOldPatterns(uncaLoad(t, parent)), "new")
	case "ablated-meter":
		cut = ctCutMeterPatterns(r, continuityOldPatterns(uncaLoad(t, parent)))
	}
	file := filepath.Join(out, split+"-"+mode+".jsonl")
	log := phase3Trace(t, file)
	for _, scene := range scenes {
		id := scene.ID + "/trial"
		cue := ctCue(scene, id, stamp, rich, mode == "verification" || mode == "unverified")
		if mode == "answered" || mode == "verification" {
			cue.TrackContribution = "forecast"
		}
		_, prior := ctObserve(t, r, cue)
		record := map[string]any{"id": scene.ID, "prior": prior}
		if mode != "cold" && !strings.HasPrefix(mode, "ablated") {
			value := scene.Fact
			if mode == "unverified" || mode == "no-answer" ||
				(mode == "answered" && !slices.Contains(prior.Decoded.Requests, "measure")) {
				value = nil
			}
			meter := ctMeter(id+"/reply", scene.ID, scene.Family, stamp.Add(time.Second), value, false)
			bound := false
			if value != nil && (mode == "answered" || mode == "verification") {
				channel := "request"
				if mode == "verification" {
					channel = "verify"
				}
				bound = ctBind(r, prior, &meter, channel)
			}
			_, heard := ctObserve(t, r, meter)
			visible := ctCue(scene, id+"/visible", stamp.Add(2*time.Second), rich, false)
			visible.Fields = append(visible.Fields, meter.Fields...)
			_, immediate := ctObserve(t, r, visible)
			record["visible"] = immediate
			_, context := ctObserve(t, r, ctContext(id+"/elsewhere", id+"/elsewhere", stamp.Add(3*time.Second)))
			next := ctCue(scene, id+"/return", stamp.Add(5*time.Second), rich, mode == "verification" || mode == "unverified")
			if mode == "answered" || mode == "no-answer" {
				for i, j := 0, len(next.Fields)-1; i < j; i, j = i+1, j-1 {
					next.Fields[i], next.Fields[j] = next.Fields[j], next.Fields[i]
				}
			}
			_, revisit := ctObserve(t, r, next)
			record["heard"], record["context"], record["revisit"], record["delivered"], record["bound"] = heard, context, revisit, value, bound
		}
		s1Check(t, log.Encode(record))
		stamp = stamp.Add(cadence)
	}
	s1Write(t, filepath.Join(out, split+"-"+mode+"-meta.json"), map[string]any{"arm": arm, "rows": len(scenes), "view": os.Getenv("CT_VIEW"), "cut_patterns": cut, "inter_episode_seconds": cadence.Seconds()})
}

func TestHorizonCriticalRetention(t *testing.T) {
	_, out, parent, _ := ctSettings(t)
	path := os.Getenv("CT_CANDIDATE")
	if path == "" {
		path = parent
	}
	r := uncaLoad(t, path)
	stamp := ctEvalAt(t, parent)
	if r.nowLocked().After(stamp) {
		stamp = r.nowLocked().Add(time.Second)
	}
	journalPath := filepath.Join(out, "retention.wal")
	wal := creditOpen(t, journalPath, r)
	for i := 0; i < 8; i++ {
		id := fmt.Sprintf("ct-shift/%d", i)
		ctObserve(t, r, ctContext(id, id, stamp))
		stamp = stamp.Add(time.Second)
	}
	shifted := filepath.Join(out, "context.json")
	discoveryCheckpoint(t, r, shifted, stamp)
	stamp = stamp.Add(24 * time.Hour)
	ctObserve(t, r, ctContext("ct-24h", "ct-24h", stamp))
	delayed := filepath.Join(out, "24h.json")
	discoveryCheckpoint(t, r, delayed, stamp)
	r.SetEventLog(nil)
	s1Check(t, wal.Close())
	s1Write(t, filepath.Join(out, "retention-replay.json"), phase2Replay(t, path, delayed, journalPath))
	for _, entry := range []struct{ slot, checkpoint string }{{"immediate", path}, {"context", shifted}, {"24h", delayed}} {
		ctGoalPanel(t, uncaLoad(t, entry.checkpoint), filepath.Join(out, "goal-"+entry.slot+".json"))
	}
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
	"github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// The legacy fixture loader rewinds to a common historical clock. For
// consequence experiments advance from the actual persisted checkpoint time.
func uncaLoad(t testing.TB, path string) *BrainRuntime {
	t.Helper()
	checkpoint, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var envelope struct{ Timestamp time.Time }
	if err := json.Unmarshal(checkpoint, &envelope); err != nil {
		t.Fatal(err)
	}
	if envelope.Timestamp.IsZero() {
		t.Fatal("checkpoint has no recorded runtime time")
	}
	r := NewBrainRuntime(knowledge.NewBrain())
	if err := r.RestoreCheckpoint(path); err != nil {
		t.Fatal(err)
	}
	r.SetClock(NewFixedClock(envelope.Timestamp))
	return r
}

type uncaNumericalDesign struct {
	Stages             []int   `json:"stages"`
	StageEnds          []int   `json:"curriculum_stage_ends"`
	Tolerance          float64 `json:"action_tolerance"`
	Release            float64 `json:"release_tolerance"`
	Historical         float64 `json:"historical_score_tolerance"`
	Epsilon            float64 `json:"numerical_change_tolerance"`
	MinAdvantage       float64 `json:"minimum_advantage_points"`
	MinPrecision       float64 `json:"minimum_precision"`
	MinRecall          float64 `json:"minimum_recall"`
	MaxWithoutLearning int     `json:"maximum_initial_episodes_without_learning"`
	AttributionCases   int     `json:"attribution_cases"`
}

type uncaNumericalStudy struct {
	study                  phase3Study
	base, protocol, output string
	design                 uncaNumericalDesign
}

func uncaNumericalSetup(t testing.TB) uncaNumericalStudy {
	t.Helper()
	u := uncaNumericalStudy{study: phase3StudyAt(t), base: os.Getenv("UNCA_SINGLE"),
		protocol: os.Getenv("UNCA_PROTOCOL"), output: os.Getenv("UNCA_BRAIN_OUT")}
	if u.base == "" || u.protocol == "" || u.output == "" {
		t.Skip("requires the authenticated single-cycle checkpoint and frozen numerical UNCA panels")
	}
	phase2Read(t, filepath.Join(u.protocol, "design.json"), &u.design)
	if u.design.Release != u.study.d.CoupledRead || u.design.Historical != u.study.d.CoupledScore {
		t.Fatal("historical numerical gates differ from Phase III")
	}
	return u
}

func (u uncaNumericalStudy) rows(t testing.TB, panel string) []phase2CoupledRow {
	t.Helper()
	var rows []phase2CoupledRow
	phase2Read(t, filepath.Join(u.protocol, panel+".json"), &rows)
	return rows
}

func (u uncaNumericalStudy) fixture(t testing.TB, r *BrainRuntime) (phase3Study, phase3Fixture) {
	t.Helper()
	s := u.study
	s.p2.Cue = r.brain.GroundedNumericalRelation(phase3FixtureVector(6))
	if len(s.p2.Cue) == 0 {
		t.Fatal("checkpoint does not contain the educated single-cycle selector")
	}
	return s, phase3SetupFixture(t, r, s, false)
}

func uncaNumericalPacket(s phase3Study, x phase3Fixture, r *BrainRuntime, row phase2SelectionRow, context string, at time.Time) NumericalExecutionRequest {
	req := phase3Packet(s, x, r, row, at)
	req.Selection, req.Steps = NumericalSingleCycle, 1
	req.ContextID = context
	for i := range req.Frames {
		req.Frames[i].ContextID = req.ContextID
	}
	return req
}

type uncaNumericalScore struct {
	Total, Actuated, Correct, HistoricalCorrect, Covered, Path, Transfer int
	MAE, MeanBound, MeanUseMS, MeanActionCost, Overrun                   float64
}

func uncaNumericalScoreAt(t *testing.T, u uncaNumericalStudy, path string, rows []phase2CoupledRow,
	label, context string, at time.Time, trace *json.Encoder) uncaNumericalScore {
	t.Helper()
	r := uncaLoad(t, path)
	if at.IsZero() {
		at = r.nowLocked().Add(time.Second)
	}
	s, x := u.fixture(t, r)
	return uncaNumericalReadPanel(t, u, r, s, x, rows, label, context, at, trace)
}

func uncaNumericalReadPanel(t *testing.T, u uncaNumericalStudy, r *BrainRuntime, s phase3Study, x phase3Fixture, rows []phase2CoupledRow,
	label, context string, at time.Time, trace *json.Encoder) uncaNumericalScore {
	t.Helper()
	var score uncaNumericalScore
	for i, row := range rows {
		req := uncaNumericalPacket(s, x, r, phase3CalRow(row), context, at.Add(time.Duration(i)*time.Millisecond))
		run, err := r.ExecuteLearnedNumerical(req)
		s1Check(t, err)
		out := phase3Conclusion(run, x.Readers[2])
		physical := phase2Calorimeter(row)
		effect := phase3Apply(out, physical)
		errAbs := math.Abs(effect.Residual)
		score.Total++
		score.MAE += errAbs
		score.MeanUseMS += 20 * float64(run.NumericalReads)
		score.MeanActionCost += math.Abs(effect.Applied)
		if run.CognitiveCycles == 1 && run.ExternalCalls == 1 && run.SelectionSteps == 0 && run.NumericalReads == 3 &&
			run.RelationshipReads == 7 && run.Microsteps == 24 {
			score.Path++
		}
		if phase3VerifyTransfer(req, run, x.Readers[2], s.p2.Query) {
			score.Transfer++
		}
		if effect.Actuated {
			score.Actuated++
			if errAbs <= u.design.Tolerance {
				score.Correct++
			}
			if errAbs <= u.design.Historical {
				score.HistoricalCorrect++
			}
			bound := *out.NResolution.EstimatedAbsError
			score.MeanBound += bound
			score.Overrun += max(0, errAbs-bound)
			if errAbs <= bound {
				score.Covered++
			}
		}
		if trace != nil {
			s1Check(t, trace.Encode(map[string]any{"panel": label, "case": row, "execution": run,
				"physical": physical, "action": effect, "abs_error": errAbs}))
		}
	}
	n := float64(score.Total)
	score.MAE /= n
	score.MeanUseMS /= n
	score.MeanActionCost /= n
	score.Overrun /= n
	if score.Actuated > 0 {
		score.MeanBound /= float64(score.Actuated)
	}
	return score
}

func uncaSelectionCollisions(t *testing.T, u uncaNumericalStudy, rows []phase2SelectionRow) map[string]int {
	t.Helper()
	counts := map[string]int{}
	trace := phase3Trace(t, filepath.Join(u.study.p.out, "selection-collisions.jsonl"))
	for _, row := range rows {
		if row.Group != "calibration-edge" {
			continue
		}
		far := row
		far.Goal[0] = math.Copysign(.46, row.Goal[0])
		r1, r2 := uncaLoad(t, u.base), uncaLoad(t, u.base)
		s, x := u.fixture(t, r1)
		at := r1.nowLocked().Add(time.Second)
		nearIn := uncaNumericalPacket(s, x, r1, row, "selection-pair", at)
		farIn := uncaNumericalPacket(s, x, r2, far, "selection-pair", at)
		y1, err := r1.ExecuteLearnedNumerical(nearIn)
		s1Check(t, err)
		y2, err := r2.ExecuteLearnedNumerical(farIn)
		s1Check(t, err)
		counts["pairs"]++
		if phase2Need(row) != phase2Need(far) {
			counts["different_needs"]++
		}
		if reflect.DeepEqual(nearIn, farIn) {
			counts["identical_packet"]++
		}
		if reflect.DeepEqual(y1.CognitiveForecasts, y2.CognitiveForecasts) {
			counts["identical_assessment"]++
		}
		if reflect.DeepEqual(y1.Invocations, y2.Invocations) {
			counts["identical_execution"]++
		}
		s1Check(t, trace.Encode(map[string]any{"near": row, "far": far, "requirements": []int{phase2Need(row), phase2Need(far)},
			"near_packet": nearIn, "far_packet": farIn, "near_run": y1, "far_run": y2}))
	}
	return counts
}

func uncaLegacyBindingProbe(t *testing.T, u uncaNumericalStudy, rows []phase2CoupledRow) []map[string]any {
	t.Helper()
	var samples []map[string]any
	for _, row := range rows[:4] {
		r := uncaLoad(t, u.base)
		s, x := u.fixture(t, r)
		at := r.nowLocked().Add(time.Second)
		req := uncaNumericalPacket(s, x, r, phase3CalRow(row), "legacy-credit", at)
		producer := fmt.Sprintf("numerical-execution/%s/0", row.ID)
		d := a.NewDCTrace(producer, false, nil)
		r.activation.DCCT = d
		session := ucNewNumerical(r)
		run, command, err := session.execute(req)
		s1Check(t, err)
		var recognized bool
		if command != nil {
			reader := run.Invocations[command.Conclusion].Reader
			recognized = r.activation.ConfirmedConsumption(producer, reader)
		}
		samples = append(samples, map[string]any{"id": row.ID, "pulses_last_preview": d.Count, "issues": d.Issues,
			"complete_last_preview": d.Complete, "legacy_consumption": recognized,
			"current_consumptions": run.ConsumedFacts, "native_reads": run.NumericalReads, "new_command": command != nil})
	}
	return samples
}

func TestUNCANumericalAudit(t *testing.T) {
	u := uncaNumericalSetup(t)
	var selection []phase2SelectionRow
	phase2Read(t, filepath.Join(u.study.protocol, "selection-held.json"), &selection)
	result := map[string]any{"selection": uncaSelectionCollisions(t, u, selection)}
	development, held := u.rows(t, "development"), u.rows(t, "held")
	trace := phase3Trace(t, filepath.Join(u.study.p.out, "baseline-composition.jsonl"))
	result["development"] = uncaNumericalScoreAt(t, u, u.base, development, "development", "reservoir-development", time.Time{}, trace)
	result["held"] = uncaNumericalScoreAt(t, u, u.base, held, "held", "reservoir-held", time.Time{}, trace)
	result["legacy_binding"] = uncaLegacyBindingProbe(t, u, development)
	t.Logf("UNCA learnability audit %v", result)
	s1Write(t, filepath.Join(u.study.p.out, "audit.json"), result)
}

package runtime

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	goruntime "runtime"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

type l1Row struct {
	ID       string
	Sequence [][]float64
	Outcome  float64
}

type l1Batch struct {
	Fit   []l1Row
	Check []l1Row
}

type l1Task struct {
	ID, Task, Law                 string
	Query                         []float64
	Classification                bool
	Rounds                        []l1Batch
	Normal, Shifted, Old, Changed []l1Row
}

type l1Band struct {
	ID, Description string
	Tasks           []l1Task
}

type l1Threshold struct {
	Normal       float64 `json:"normal_rmse"`
	Shifted      float64 `json:"shifted_rmse"`
	Coverage     float64 `json:"coverage_min"`
	Sign         float64 `json:"sign_accuracy_min_if_binary"`
	HistoricalAE float64 `json:"historical_A_E1"`
	HistoricalS1 float64 `json:"historical_S1_strict_delta"`
	HistoricalS2 float64 `json:"historical_S2_delta"`
}

type l1Request struct {
	Mode, Band, Output, Source, Parent, WAL, Historical, Oracle, Development, Benchmark, Curriculum string
	Previous                                                                                        map[string]l1Task
}

type l1Score struct {
	Cases, Available, Accepted                  int
	RMSE, MAE, Accuracy, SignAccuracy, Coverage float64
	ObservedUncertainty                         float64
	PriorFeaturesUsed, NewFeaturesUsed          int
}

type l1Scores struct {
	Normal, Shifted l1Score
	Old, Changed    *l1Score `json:",omitempty"`
}

type l1Lesson struct {
	ID, Task, Law                  string
	Round, Fit, Check, Experiences int
	SequenceBefore, SequenceAfter  uint64
	NativeDurationNS               int64
	AllocatedBytes                 uint64
	Before, After                  l1Scores
	Receipt                        *CompositionLearningReceipt
	Error                          string `json:",omitempty"`
}

type l1TaskResult struct {
	ID, Task, Law             string
	Entry, Exit               l1Scores
	Lessons                   []l1Lesson
	Mastered                  bool
	FirstSustainedExperiences *int
	TotalExperiences, Commits int
	AllocatedBytes            uint64
	NativeDurationNS          int64
}

type l1Shape struct {
	Sequence                                             uint64
	Neurons, Synapses, Features, ReadoutHeads, Witnesses int
	PolicyUpdates                                        uint64
	NativeChecksum                                       string
}

func l1Load(t *testing.T, file string) *BrainRuntime {
	r := orderedFixtureClone(t, file)
	r.SetClock(NewFixedClock(s1Base))
	return r
}

func l1Input(task l1Task, row l1Row, observed time.Time) k.CompositionInput {
	precision := .06
	return k.CompositionInput{
		Words: [][]float64{task.Query}, Sequence: row.Sequence,
		Scene: s1Scene(observed), RequiredPrecision: &precision,
	}
}

func l1Measure(t *testing.T, r *BrainRuntime, task l1Task, rows []l1Row) l1Score {
	t.Helper()
	score := l1Score{Cases: len(rows)}
	useOld, useNew := map[k.NodeID]bool{}, map[k.NodeID]bool{}
	for _, row := range rows {
		read, err := r.ReadComposition(l1Input(task, row, s1Base), s1Base)
		s1Check(t, err)
		value := 0.
		if read.NResolution != nil && len(read.NResolution.Units) > 0 {
			score.Available++
			value = read.NResolution.Value
			if read.NResolution.EstimatedAbsError != nil {
				score.ObservedUncertainty += *read.NResolution.EstimatedAbsError
			}
			for _, unit := range read.NResolution.Units {
				if math.Abs(unit.Contribution) > 1e-12 {
					if unit.Node <= 274 {
						useOld[unit.Node] = true
					} else {
						useNew[unit.Node] = true
					}
				}
			}
		}
		if read.Accepted {
			score.Accepted++
		}
		delta := math.Abs(value - row.Outcome)
		score.RMSE += delta * delta
		score.MAE += delta
		if delta <= .1 {
			score.Accuracy++
		}
		if value*row.Outcome > 0 {
			score.SignAccuracy++
		}
	}
	if score.Cases > 0 {
		n := float64(score.Cases)
		score.RMSE = math.Sqrt(score.RMSE / n)
		score.MAE /= n
		score.Accuracy /= n
		score.SignAccuracy /= n
		score.Coverage = float64(score.Available) / n
	}
	if score.Available > 0 {
		score.ObservedUncertainty /= float64(score.Available)
	}
	score.PriorFeaturesUsed, score.NewFeaturesUsed = len(useOld), len(useNew)
	return score
}

func l1MeasureTask(t *testing.T, r *BrainRuntime, task l1Task) l1Scores {
	s := l1Scores{Normal: l1Measure(t, r, task, task.Normal), Shifted: l1Measure(t, r, task, task.Shifted)}
	if len(task.Old) > 0 {
		old := l1Measure(t, r, task, task.Old)
		changed := l1Measure(t, r, task, task.Changed)
		s.Old, s.Changed = &old, &changed
	}
	return s
}

func l1Mastered(task l1Task, s l1Scores, limit l1Threshold) bool {
	sign := !task.Classification || (s.Normal.SignAccuracy >= limit.Sign && s.Shifted.SignAccuracy >= limit.Sign)
	return s.Normal.Coverage >= limit.Coverage && s.Shifted.Coverage >= limit.Coverage &&
		s.Normal.RMSE <= limit.Normal && s.Shifted.RMSE <= limit.Shifted && sign
}

func l1Teach(r *BrainRuntime, task l1Task, index int) (*CompositionLearningReceipt, error) {
	batch := task.Rounds[index]
	rows := &k.NResolutionLesson{Proposal: &k.NMetricProposalConfig{
		Protocol: k.NMetricBoundedV1, Strategy: "full-refit", PreserveShared: false,
	}}
	addEvidence := func(data []l1Row) []k.NObservation {
		result := make([]k.NObservation, 0, len(data))
		for i, row := range data {
			at := s1Base.Add(-time.Duration(len(data)-i) * time.Millisecond)
			result = append(result, k.NObservation{
				Input: l1Input(task, row, at), Outcome: row.Outcome,
				ObservedAt: at.Add(time.Microsecond), EpisodeID: row.ID,
			})
		}
		return result
	}
	rows.Fit, rows.Check = addEvidence(batch.Fit), addEvidence(batch.Check)
	id := fmt.Sprintf("horizon-l1-v1/%s/lesson-%02d", task.ID, index+1)
	_, receipt, err := r.LearnCompositionWithDiagnosis(k.CompositionExposure{
		ID: id, Source: "horizon-l1-observed-numerical-environment", EpisodeID: id,
		IndependenceGroup: id, CausalGroup: task.Task, Reliability: 1,
		Input: rows.Fit[0].Input, Motor: []float64{0, 0, 0, 0}, After: s1Scene(s1Base), Resolution: rows,
	}, s1Base)
	return receipt, err
}

func l1RunTask(t *testing.T, r *BrainRuntime, task l1Task, limit l1Threshold, fixedBudget bool, write func(l1Lesson)) l1TaskResult {
	t.Helper()
	start := l1MeasureTask(t, r, task)
	result := l1TaskResult{ID: task.ID, Task: task.Task, Law: task.Law, Entry: start, Exit: start}
	previousMastered := l1Mastered(task, start, limit)
	previousCount := 0
	for i, batch := range task.Rounds {
		record := l1Lesson{
			ID: task.ID, Task: task.Task, Law: task.Law, Round: i + 1,
			Fit: len(batch.Fit), Check: len(batch.Check), Before: result.Exit,
			SequenceBefore: r.LastSequence(),
		}
		record.Experiences = record.Fit + record.Check
		var before, after goruntime.MemStats
		goruntime.ReadMemStats(&before)
		at := time.Now()
		receipt, err := l1Teach(r, task, i)
		record.NativeDurationNS = time.Since(at).Nanoseconds()
		goruntime.ReadMemStats(&after)
		record.AllocatedBytes = after.TotalAlloc - before.TotalAlloc
		record.SequenceAfter = r.LastSequence()
		if err != nil {
			record.Error = err.Error()
			if record.SequenceAfter != record.SequenceBefore {
				t.Fatalf("failed command advanced native sequence: %v", err)
			}
		}
		record.Receipt = receipt
		record.After = l1MeasureTask(t, r, task)
		result.TotalExperiences += record.Experiences
		result.NativeDurationNS += record.NativeDurationNS
		result.AllocatedBytes += record.AllocatedBytes
		result.Exit = record.After
		result.Mastered = l1Mastered(task, result.Exit, limit)
		if result.Mastered && previousMastered && result.FirstSustainedExperiences == nil {
			reached := previousCount
			result.FirstSustainedExperiences = &reached
		}
		previousMastered, previousCount = result.Mastered, result.TotalExperiences
		if receipt != nil && receipt.Diagnosis.Committed {
			result.Commits++
		}
		result.Lessons = append(result.Lessons, record)
		if write != nil {
			write(record)
			cause := record.Error
			if receipt != nil {
				cause = receipt.Diagnosis.Cause
			}
			t.Logf("%s lesson %d, sequence %d, normal %.5f, shifted %.5f, %s", task.ID, i+1, record.SequenceAfter, record.After.Normal.RMSE, record.After.Shifted.RMSE, cause)
		}
		if result.Mastered && !fixedBudget {
			break
		}
	}
	return result
}

func l1Stats(t *testing.T, cp string) l1Shape {
	t.Helper()
	s := s1Snapshot(t, cp)
	var v struct {
		Neurons     []json.RawMessage `json:"neural_units"`
		Synapses    []json.RawMessage
		NResolution k.NResolutionState       `json:"n_resolution"`
		Policy      struct{ Updates uint64 } `json:"native_control"`
	}
	s1Check(t, json.Unmarshal(s.Brain, &v))
	sum, err := checkpointChecksumForSchema(s)
	s1Check(t, err)
	if sum != s.Checksum || s.BrainIdentity != BrainIdentity {
		t.Fatal("checkpoint identity or native checksum differs")
	}
	return l1Shape{s.Sequence, len(v.Neurons), len(v.Synapses), len(v.NResolution.Features), len(v.NResolution.Heads), len(v.NResolution.Witnesses), v.Policy.Updates, sum}
}

func l1MaxDelta(a, b []float64) float64 {
	result := 0.
	for i := range a {
		result = math.Max(result, math.Abs(a[i]-b[i]))
	}
	return result
}

func l1Retention(t *testing.T, req l1Request, candidate string, limits l1Threshold) map[string]any {
	t.Helper()
	pop := s1Pop(t, req.Oracle)
	base, trained := l1Load(t, req.Source), l1Load(t, candidate)
	var rows, original []s2Trial
	s1Read(t, filepath.Join(req.Historical, "s2r2", "holdout.json"), &rows)
	s1Read(t, filepath.Join(req.Historical, "source", "s2", "holdout.json"), &original)
	var p s2Protocol
	s1Read(t, filepath.Join(req.Historical, "s2r2", "METRIC_PROTOCOL.json"), &p)
	r2Before, r2After := s2Predictions(t, base, rows, pop), s2Predictions(t, trained, rows, pop)
	s2Before, s2After := s2Predictions(t, base, original, pop), s2Predictions(t, trained, original, pop)
	s1Rows := s2S1Rows(rows)
	s1Before, s1After := s1Predictions(t, base, s1Rows, pop), s1Predictions(t, trained, s1Rows, pop)
	s1Delta := s1AuditMax(s1AuditValue(t, s1Before), s1AuditValue(t, s1After))
	r2Delta, s2Delta := l1MaxDelta(r2Before, r2After), l1MaxDelta(s2Before, s2After)
	target := max(base.LastSequence(), trained.LastSequence()) + 6
	pair := []struct {
		runtime *BrainRuntime
		path    string
	}{
		{base, filepath.Join(t.TempDir(), "oracle-source.json")},
		{trained, filepath.Join(t.TempDir(), "oracle-candidate.json")},
	}
	for _, side := range pair {
		s2Advance(t, side.runtime, pop, target)
		s1Check(t, side.runtime.Checkpoint(side.path))
	}
	sourceAE, candidateAE := e1Retention(t, pair[0].path, pop), e1Retention(t, pair[1].path, pop)
	sourceE1, candidateE1 := e1Measure(t, pair[0].path, pop), e1Measure(t, pair[1].path, pop)
	aeDelta := s1AuditMax(s1AuditValue(t, sourceAE), s1AuditValue(t, candidateAE))
	eDelta := s1AuditMax(s1AuditValue(t, sourceE1), s1AuditValue(t, candidateE1))
	c := candidateAE["C"].(*flexPolicyMetrics)
	aePass := aeDelta <= limits.HistoricalAE && eDelta <= limits.HistoricalAE && c.Accuracy == 1 && candidateE1.Accuracy >= 35./36.
	s1Pass, s2Pass := s1Delta <= limits.HistoricalS1, r2Delta <= limits.HistoricalS2 && s2Delta <= limits.HistoricalS2
	return map[string]any{
		"pass": aePass && s1Pass && s2Pass, "matched_oracle_revision": target,
		"A_through_D_E1": map[string]any{"pass": aePass, "A_through_D_max_delta": aeDelta, "E1_max_delta": eDelta,
			"C_correct": int(math.Round(c.Accuracy * 6)), "E1_correct": int(math.Round(candidateE1.Accuracy * 36)),
			"source": sourceAE, "candidate": candidateAE, "source_E1": sourceE1, "candidate_E1": candidateE1},
		"S1": map[string]any{"pass": s1Pass, "coordinates": len(s1Rows) * 3, "maximum_drift": s1Delta,
			"historical_verdict": "PARTIAL with the original unmatched-time gate failure retained",
			"source":             s1MetricOf(s1Rows, s1Before), "candidate": s1MetricOf(s1Rows, s1After)},
		"S2": map[string]any{"pass": s2Pass, "original_cases": len(original), "R2_cases": len(rows),
			"R2_maximum_drift": r2Delta, "original_maximum_drift": s2Delta,
			"source_R2": s2MetricOf(rows, r2Before, p), "candidate_R2": s2MetricOf(rows, r2After, p),
			"source_original": s2MetricOf(original, s2Before, p), "candidate_original": s2MetricOf(original, s2After, p)},
	}
}

func l1Benchmark(t *testing.T, cp string, tasks []l1Task, limits l1Threshold) []l1TaskResult {
	t.Helper()
	results := make([]l1TaskResult, 0, len(tasks))
	for _, task := range tasks {
		result := l1RunTask(t, l1Load(t, cp), task, limits, true, nil)
		results = append(results, result)
		t.Logf("benchmark %s, %d admitted lessons, RMSE %.5f shifted %.5f", task.ID, result.Commits, result.Exit.Normal.RMSE, result.Exit.Shifted.RMSE)
	}
	return results
}

func l1Clamp(t *testing.T, r *BrainRuntime, task l1Task) map[string]any {
	t.Helper()
	known := l1Measure(t, r, task, task.Normal)
	if known.Available == 0 {
		return map[string]any{"readouts": 0}
	}
	before := continuationBytes(t, r)
	full, newClamped, allClamped := 0., 0., 0.
	seen := 0
	for _, row := range task.Normal {
		in := l1Input(task, row, s1Base)
		base, _, err := r.brain.S2R2Probe(in, 274, "")
		if err != nil {
			continue
		}
		newValue, _, err := r.brain.S2R2Probe(in, 274, "readout-clamp")
		s1Check(t, err)
		noValue, _, err := r.brain.S2R2Probe(in, 274, "all-readout-clamp")
		s1Check(t, err)
		full += math.Pow(row.Outcome-base, 2)
		newClamped += math.Pow(row.Outcome-newValue, 2)
		allClamped += math.Pow(row.Outcome-noValue, 2)
		seen++
	}
	if !bytes.Equal(before, continuationBytes(t, r)) {
		t.Fatal("read-only clamp mutated the Brain")
	}
	if seen == 0 {
		return map[string]any{"readouts": 0}
	}
	return map[string]any{"readouts": seen, "full_rmse": math.Sqrt(full / float64(seen)),
		"new_feature_readout_clamped_rmse": math.Sqrt(newClamped / float64(seen)),
		"all_readout_clamped_rmse":         math.Sqrt(allClamped / float64(seen))}
}

func TestHorizonL1Training(t *testing.T) {
	path := os.Getenv("HORIZON_L1_REQUEST")
	if path == "" {
		t.Skip("requires an isolated L1 work request")
	}
	var req l1Request
	s1Read(t, path, &req)
	var protocol struct{ Thresholds l1Threshold }
	s1Read(t, req.Curriculum, &protocol)
	limits := protocol.Thresholds
	s1Check(t, os.MkdirAll(req.Output, 0700))
	switch req.Mode {
	case "baseline", "final":
		var tasks []l1Task
		s1Read(t, req.Benchmark, &tasks)
		before := l1Benchmark(t, req.Source, tasks, limits)
		report := map[string]any{"before_L1": before}
		if req.Mode == "baseline" {
			report["source"] = l1Stats(t, req.Source)
			report["historical"] = l1Retention(t, req, req.Source, limits)
			var bands []l1Band
			s1Read(t, req.Development, &bands)
			r := l1Load(t, req.Source)
			dev := map[string]l1Scores{}
			for _, band := range bands {
				for _, task := range band.Tasks {
					dev[task.ID] = l1MeasureTask(t, r, task)
				}
				if band.ID == "L1.5" {
					report["transfer_before_L1"] = l1Benchmark(t, req.Source, band.Tasks, limits)
				}
			}
			report["development_initial"] = dev
		} else {
			report["after_L1"] = l1Benchmark(t, req.Parent, tasks, limits)
			r := l1Load(t, req.Parent)
			var bands []l1Band
			s1Read(t, req.Development, &bands)
			clamps := map[string]any{}
			for _, band := range bands {
				for _, task := range band.Tasks {
					clamps[task.ID] = l1Clamp(t, r, task)
				}
			}
			report["read_only_ablation"] = clamps
			report["post_L1_retention"] = l1Retention(t, req, req.Parent, limits)
		}
		s1Write(t, filepath.Join(req.Output, "results.json"), report)
	case "band":
		var band l1Band
		s1Read(t, req.Development, &band)
		r, log := s1Open(t, req.Parent, req.WAL)
		if r.LastSequence() != s1Snapshot(t, req.Parent).Sequence {
			t.Fatal("working checkpoint and journal are not paired")
		}
		ledger, err := os.OpenFile(filepath.Join(req.Output, "lesson-ledger.jsonl"), os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
		s1Check(t, err)
		defer ledger.Close()
		enc := json.NewEncoder(ledger)
		write := func(record l1Lesson) {
			s1Check(t, enc.Encode(record))
			s1Check(t, ledger.Sync())
		}
		results := make([]l1TaskResult, 0, len(band.Tasks))
		var periodic *l1Shape
		var periodicWALBytes int64
		for i, task := range band.Tasks {
			results = append(results, l1RunTask(t, r, task, limits, false, write))
			if i+1 == (len(band.Tasks)+1)/2 {
				path := filepath.Join(req.Output, "periodic.json")
				s1Check(t, r.Checkpoint(path))
				shape := l1Stats(t, path)
				periodic = &shape
				stat, err := os.Stat(req.WAL)
				s1Check(t, err)
				periodicWALBytes = stat.Size()
			}
		}
		path := filepath.Join(req.Output, "state.json")
		s1Check(t, r.Checkpoint(path))
		shape := l1Stats(t, path)
		s1Check(t, log.Close())
		state := continuationBytes(t, r)
		retained := map[string]l1Scores{}
		for id, task := range req.Previous {
			retained[id] = l1MeasureTask(t, r, task)
		}
		if !bytes.Equal(state, continuationBytes(t, r)) {
			t.Fatal("development evaluation mutated the Brain")
		}
		retention := l1Retention(t, req, path, limits)
		s1Write(t, filepath.Join(req.Output, "results.json"), map[string]any{
			"level": band.ID, "results": results, "periodic": periodic, "periodic_wal_bytes": periodicWALBytes,
			"shape": shape, "retain_L1_material": retained, "historical": retention,
		})
		t.Logf("%s saved sequence %d; historical retention %v", band.ID, shape.Sequence, retention["pass"])
	default:
		t.Fatal("unknown L1 phase", req.Mode)
	}
}

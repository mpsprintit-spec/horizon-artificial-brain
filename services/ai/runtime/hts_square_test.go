package runtime

import (
	"bufio"
	"compress/gzip"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	stdruntime "runtime"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

type htsResumeRequest struct {
	Mode, Output, Corpus, History, Populations, Initial, Canonical, Parent, WAL, Subject string
	First, End, Fold                                                                     int
	OlderBlocks                                                                          []htsSavedBoundary
}

type htsSavedBoundary struct {
	Name, Task, NativeChecksum, CheckpointSHA256, JournalSHA256 string
	Sequence                                                    uint64
	WALBytes                                                    int64
	First, End                                                  int
	Fold                                                        int
}

type htsResumeRow struct {
	Episode string    `json:"episode_id"`
	Before  time.Time `json:"timestamp_before"`
	After   time.Time `json:"timestamp_after"`
	Outcome float64   `json:"actual_outcome"`
	Encoded struct {
		Words, Sequence [][]float64
		Precision       float64 `json:"required_precision"`
	} `json:"encoded_observation"`
}

type htsResumeScore struct {
	N, Readouts, NativeAccepted                                            int
	RMSE, MAE, RelativeMAE, Coverage, Accuracy, Precision, Recall, MacroF1 float64
	EstimatedAbsErrorMean, EstimateCoverage                                float64
	Confusion                                                              [2][3]int
}

type htsResumeDev struct {
	Normal, Shifted  htsResumeScore
	Pass, LegacyPass bool
	Fold             int
}

type htsResumeLesson struct {
	ID, Outcome, Cause                           string
	First, End, Fit, NativeCheck                 int
	BeforeSequence, AfterSequence                uint64
	FitBefore, FitAfter, CheckBefore, CheckAfter htsResumeScore
	LearnerWallNS                                int64
	AllocationBytes, HeapBytes                   uint64
	Receipt                                      *CompositionLearningReceipt
}

func htsResumeLoad(t *testing.T, req htsResumeRequest, subject, split string, first, end int) []htsResumeRow {
	t.Helper()
	path := filepath.Join(req.Corpus, "data", subject, split+".jsonl.gz")
	in, err := os.Open(path)
	s1Check(t, err)
	defer in.Close()
	gz, err := gzip.NewReader(in)
	s1Check(t, err)
	defer gz.Close()
	sc := bufio.NewScanner(gz)
	sc.Buffer(make([]byte, 8192), 200000)
	out := make([]htsResumeRow, 0, end-first)
	for i := 0; sc.Scan(); i++ {
		if i >= end {
			break
		}
		if i < first {
			continue
		}
		var row htsResumeRow
		s1Check(t, json.Unmarshal(sc.Bytes(), &row))
		if row.Before.IsZero() || !row.After.After(row.Before) || row.After.After(s1Base) {
			t.Fatal("invalid observation chronology", row.Episode)
		}
		out = append(out, row)
	}
	s1Check(t, sc.Err())
	if len(out) != end-first {
		t.Fatal("incomplete dataset", path, len(out), first, end)
	}
	return out
}

func htsResumeInput(o htsResumeRow) k.CompositionInput {
	return k.CompositionInput{Words: o.Encoded.Words, Sequence: o.Encoded.Sequence, RequiredPrecision: &o.Encoded.Precision,
		Scene: s1Scene(o.Before)}
}

func htsResumeMeasure(t *testing.T, r *BrainRuntime, rows []htsResumeRow, ordering bool) (htsResumeScore, []float64) {
	t.Helper()
	res := htsResumeScore{N: len(rows)}
	predictions := make([]float64, 0, len(rows))
	var targetSum, estimates, within float64
	for _, o := range rows {
		p, err := r.ReadComposition(htsResumeInput(o), s1Base)
		s1Check(t, err)
		value := 0.
		known := p.NResolution != nil && len(p.NResolution.Units) > 0
		if known {
			res.Readouts++
			value = p.NResolution.Value
			if u := p.NResolution.EstimatedAbsError; u != nil {
				res.EstimatedAbsErrorMean += *u
				estimates++
				if math.Abs(value-o.Outcome) <= *u {
					within++
				}
			}
		}
		if p.Accepted {
			res.NativeAccepted++
		}
		if ordering {
			actual, pred := 0, 2
			if o.Outcome > 0 {
				actual = 1
			}
			if known && value != 0 {
				pred = 0
				if value > 0 {
					pred = 1
				}
			}
			res.Confusion[actual][pred]++
		}
		predictions = append(predictions, value)
		delta := value - o.Outcome
		res.RMSE += delta * delta
		res.MAE += math.Abs(delta)
		targetSum += math.Abs(o.Outcome)
	}
	n := float64(len(rows))
	res.RMSE = math.Sqrt(res.RMSE / n)
	res.MAE /= n
	res.Coverage = float64(res.Readouts) / n
	if targetSum > 0 {
		res.RelativeMAE = res.MAE / (targetSum / n)
	}
	if estimates > 0 {
		res.EstimatedAbsErrorMean /= estimates
		res.EstimateCoverage = within / estimates
	}
	if ordering {
		m := res.Confusion
		res.Accuracy = float64(m[0][0]+m[1][1]) / n
		for c := 0; c < 2; c++ {
			tp, fp, fn := m[c][c], m[1-c][c], m[c][1-c]+m[c][2]
			if tp+fp > 0 {
				res.Precision += float64(tp) / float64(tp+fp) / 2
			}
			if tp+fn > 0 {
				res.Recall += float64(tp) / float64(tp+fn) / 2
			}
			if 2*tp+fp+fn > 0 {
				res.MacroF1 += float64(tp) / float64(2*tp+fp+fn)
			}
		}
	}
	return res, predictions
}

func htsResumeMeasureFold(t *testing.T, r *BrainRuntime, req htsResumeRequest, subject string, fold int) htsResumeDev {
	t.Helper()
	order := subject == "ordering"
	normal, _ := htsResumeMeasure(t, r, htsResumeLoad(t, req, subject, fmt.Sprintf("dev%d-normal", fold), 0, 256), order)
	shift, _ := htsResumeMeasure(t, r, htsResumeLoad(t, req, subject, fmt.Sprintf("dev%d-shifted", fold), 0, 256), order)
	coverage := normal.Coverage >= .95 && shift.Coverage >= .95
	legacy := coverage && normal.RMSE <= .085 && shift.RMSE <= .115
	pass := legacy && normal.MAE <= .070
	if order {
		acc := normal.Accuracy >= .85 && shift.Accuracy >= .85
		legacy = legacy && acc
		pass = coverage && acc && normal.MacroF1 >= .83 && shift.MacroF1 >= .83
	}
	return htsResumeDev{Normal: normal, Shifted: shift, Pass: pass, LegacyPass: legacy, Fold: fold}
}

func htsResumeTeach(t *testing.T, r *BrainRuntime, req htsResumeRequest, first int) htsResumeLesson {
	t.Helper()
	task := req.Subject
	fit := htsResumeLoad(t, req, task, "fit", first, first+64)
	check := htsResumeLoad(t, req, task, "check", first/4, first/4+16)
	order := task == "ordering"
	rec := htsResumeLesson{ID: fmt.Sprintf("hts-v1/%s/lesson-%03d", task, first/64), First: first, End: first + 64,
		Fit: 64, NativeCheck: 16, BeforeSequence: r.LastSequence()}
	rec.FitBefore, _ = htsResumeMeasure(t, r, fit, order)
	rec.CheckBefore, _ = htsResumeMeasure(t, r, check, order)
	convert := func(rows []htsResumeRow) []k.NObservation {
		out := make([]k.NObservation, 0, len(rows))
		for _, row := range rows {
			out = append(out, k.NObservation{Input: htsResumeInput(row), Outcome: row.Outcome, ObservedAt: row.After,
				EpisodeID: row.Episode})
		}
		return out
	}
	strategy := "full-refit"
	if os.Getenv("HORIZON_MARGIN_RESEARCH") == "1" {
		strategy = k.NMetricMarginResearchV1
	}
	lesson := &k.NResolutionLesson{Fit: convert(fit), Check: convert(check), Proposal: &k.NMetricProposalConfig{
		Protocol: k.NMetricBoundedV1, Strategy: strategy, PreserveShared: true}}
	var m0, m1 stdruntime.MemStats
	stdruntime.ReadMemStats(&m0)
	at := time.Now()
	seq, receipt, err := r.LearnCompositionWithDiagnosis(k.CompositionExposure{ID: rec.ID,
		Source: "hts-v1-observed-simulator", EpisodeID: rec.ID, IndependenceGroup: rec.ID, CausalGroup: task,
		Reliability: 1, Input: lesson.Fit[0].Input, Motor: []float64{0, 0, 0, 0},
		After: s1Scene(s1Base), Resolution: lesson}, s1Base)
	rec.LearnerWallNS = time.Since(at).Nanoseconds()
	stdruntime.ReadMemStats(&m1)
	rec.AllocationBytes = m1.TotalAlloc - m0.TotalAlloc
	rec.HeapBytes = m1.HeapAlloc
	s1Check(t, err)
	if seq != rec.BeforeSequence+1 || receipt == nil {
		t.Fatal("missing durable receipt", rec.ID)
	}
	rec.AfterSequence, rec.Receipt, rec.Cause = seq, receipt, receipt.Diagnosis.Cause
	rec.Outcome = "rejected"
	if receipt.Diagnosis.Committed {
		rec.Outcome = "committed"
	}
	rec.FitAfter, _ = htsResumeMeasure(t, r, fit, order)
	rec.CheckAfter, _ = htsResumeMeasure(t, r, check, order)
	return rec
}

func htsResumeRetention(t *testing.T, req htsResumeRequest, cp string) map[string]any {
	t.Helper()
	result := l1Retention(t, l1Request{Source: req.Canonical, Historical: req.History, Oracle: req.Populations},
		cp, l1Threshold{HistoricalAE: 1e-7, HistoricalS1: 1e-12, HistoricalS2: 1e-7})
	old, latest := l1Load(t, req.Initial), l1Load(t, cp)
	changes := map[string]float64{}
	pass := true
	for _, subject := range []string{"mix", "level"} {
		for _, dir := range []string{"normal", "shifted"} {
			rows := htsResumeLoad(t, req, subject, "dev0-"+dir, 0, 256)
			_, a := htsResumeMeasure(t, old, rows, false)
			_, b := htsResumeMeasure(t, latest, rows, false)
			d := l1MaxDelta(a, b)
			changes[subject+"/"+dir] = d
			pass = pass && d <= 1e-12
		}
	}
	result["protected_L1_readouts"] = changes
	result["protected_L1_pass"] = pass
	result["pass"] = result["pass"].(bool) && pass
	return result
}

func htsResumeRestoreHistory(t *testing.T, req htsResumeRequest) {
	t.Helper()
	checkpoint := req.Parent
	for _, expected := range req.OlderBlocks {
		out := filepath.Join(req.Output, expected.Name)
		s1Check(t, os.MkdirAll(out, 0700))
		segment := filepath.Join(out, "temporary-prefix.jsonl")
		oldWAL, err := os.Open(req.WAL)
		s1Check(t, err)
		f, err := os.Create(segment)
		s1Check(t, err)
		_, err = io.CopyN(f, oldWAL, expected.WALBytes)
		s1Check(t, err)
		s1Check(t, f.Close())
		s1Check(t, oldWAL.Close())
		_, sha := executionRecoveryHash(t, segment)
		if sha != expected.JournalSHA256 {
			t.Fatal("invalid WAL prefix", expected.Name)
		}
		r, wal := s1Open(t, checkpoint, segment)
		if r.LastSequence() != expected.Sequence {
			t.Fatal("historical boundary sequence mismatch", expected.Name)
		}
		path := filepath.Join(out, "state.json")
		s1Check(t, r.Checkpoint(path))
		s1Check(t, wal.Close())
		s1Check(t, os.Remove(segment))
		shape := l1Stats(t, path)
		_, sha = executionRecoveryHash(t, path)
		if shape.NativeChecksum != expected.NativeChecksum || sha != expected.CheckpointSHA256 {
			t.Fatalf("historical checkpoint differs %s %s %s", path, shape.NativeChecksum, sha)
		}
		teacher := l1Load(t, checkpoint)
		fit := htsResumeLoad(t, req, expected.Task, "fit", expected.First, expected.End)
		check := htsResumeLoad(t, req, expected.Task, "check", expected.First/4, expected.End/4)
		beforeFit, _ := htsResumeMeasure(t, teacher, fit, false)
		afterFit, _ := htsResumeMeasure(t, r, fit, false)
		beforeCheck, _ := htsResumeMeasure(t, teacher, check, false)
		afterCheck, _ := htsResumeMeasure(t, r, check, false)
		s1Write(t, filepath.Join(out, "reconstructed.json"), map[string]any{
			"native_checksum": shape.NativeChecksum, "checkpoint_sha256": sha, "exact": true, "sequence": shape.Sequence,
			"fit_before": beforeFit, "fit_after": afterFit, "check_before": beforeCheck, "check_after": afterCheck,
			"development": htsResumeMeasureFold(t, r, req, expected.Task, expected.Fold),
			"replay_only": true, "new_educational_offers": 0})
		checkpoint = path
		t.Logf("recovered %s at %d with exact checkpoint and journal hashes", expected.Name, shape.Sequence)
	}
	if len(req.OlderBlocks) > 0 {
		_, got := executionRecoveryHash(t, checkpoint)
		_, want := executionRecoveryHash(t, req.Initial)
		if got != want {
			t.Fatal("replayed terminal checkpoint differs from the read-back archive")
		}
	}
}

func TestHTSResumeFrozenLearning(t *testing.T) {
	path := os.Getenv("HORIZON_HTS_RESUME")
	if path == "" {
		t.Skip("requires verified education request")
	}
	var req htsResumeRequest
	s1Read(t, path, &req)
	s1Check(t, os.MkdirAll(req.Output, 0700))
	switch req.Mode {
	case "recover-boundaries":
		htsResumeRestoreHistory(t, req)
	case "review":
		r := l1Load(t, req.Parent)
		results := map[string][]htsResumeDev{}
		for _, subject := range []string{"level", "trend", "distance", "ordering", "repeat", "mix", "square"} {
			results[subject] = []htsResumeDev{htsResumeMeasureFold(t, r, req, subject, 0), htsResumeMeasureFold(t, r, req, subject, 1)}
		}
		s1Write(t, filepath.Join(req.Output, "score.json"), map[string]any{
			"shape": l1Stats(t, req.Parent), "development": results, "holdout_used": false})
	case "train":
		if req.Subject != "square" {
			t.Fatal("subject not in recovery protocol")
		}
		if req.First < 0 || req.End > 2048 || req.First%64 != 0 || req.End%64 != 0 || req.First >= req.End {
			t.Fatal("experience range not reserved for the continuation")
		}
		r, wal := s1Open(t, req.Parent, req.WAL)
		if r.LastSequence() != s1Snapshot(t, req.Parent).Sequence {
			t.Fatal("unpaired native WAL")
		}
		out, err := os.OpenFile(filepath.Join(req.Output, "lesson-ledger.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0600)
		s1Check(t, err)
		writer := json.NewEncoder(out)
		for i := req.First; i < req.End; i += 64 {
			rec := htsResumeTeach(t, r, req, i)
			s1Check(t, writer.Encode(rec))
			s1Check(t, out.Sync())
			t.Logf("%s fit %d..%d sequence %d %s %s", req.Subject, rec.First, rec.End, rec.AfterSequence, rec.Outcome, rec.Cause)
		}
		s1Check(t, out.Close())
		dev := htsResumeMeasureFold(t, r, req, req.Subject, req.Fold)
		target := filepath.Join(req.Output, "state.json")
		s1Check(t, r.Checkpoint(target))
		s1Check(t, wal.Close())
		t.Log("checkpoint saved locally, evaluating the frozen retention oracles")
		retention := htsResumeRetention(t, req, target)
		s1Write(t, filepath.Join(req.Output, "block.json"), map[string]any{
			"shape": l1Stats(t, target), "first": req.First, "end": req.End, "retention": retention, "development": dev})
	default:
		t.Fatal("unrecognized continuation mode")
	}
}

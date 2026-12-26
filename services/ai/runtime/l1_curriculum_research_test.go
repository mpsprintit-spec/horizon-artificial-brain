package runtime

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"testing"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

type l1CurrResearchItem struct {
	ID            string   `json:"id"`
	Level         string   `json:"level"`
	Prerequisites []string `json:"prerequisites"`
	Role          string   `json:"training_role"`
	Threshold     struct {
		Accuracy float64 `json:"accuracy_min"`
		F1       float64 `json:"macro_f1_min"`
		Coverage float64 `json:"min_coverage"`
		Normal   float64 `json:"normal_rmse_max"`
		Shifted  float64 `json:"shifted_rmse_max"`
		MAE      float64 `json:"normal_mae_max"`
	} `json:"thresholds"`
}
type l1CurrResearchPlan struct {
	Parent, WAL, Output, Corpus, Historical, Canonical, Populations string
	FirstBudget, MaxBudget                                          int
	ExpectedParent                                                  uint64
	InitialMastered                                                 []string
	Items                                                           []l1CurrResearchItem
}

type l1CurrentEval struct {
	Fold            int
	Normal, Shifted htsResumeScore
	Pass            bool
}

func l1CurrEval(t *testing.T, r *BrainRuntime, corpus string, item l1CurrResearchItem) []l1CurrentEval {
	out := []l1CurrentEval{}
	for fold := 0; fold < 2; fold++ {
		req := htsResumeRequest{Corpus: corpus}
		x, _ := htsResumeMeasure(t, r, htsResumeLoad(t, req, item.ID, fmt.Sprintf("dev%d-normal", fold), 0, 256), item.Threshold.Accuracy > 0)
		y, _ := htsResumeMeasure(t, r, htsResumeLoad(t, req, item.ID, fmt.Sprintf("dev%d-shifted", fold), 0, 256), item.Threshold.Accuracy > 0)
		e := l1CurrentEval{Fold: fold, Normal: x, Shifted: y}
		e.Pass = x.Coverage >= item.Threshold.Coverage && y.Coverage >= item.Threshold.Coverage
		if item.Threshold.Accuracy > 0 {
			e.Pass = e.Pass && x.Accuracy >= item.Threshold.Accuracy && y.Accuracy >= item.Threshold.Accuracy && x.MacroF1 >= item.Threshold.F1 && y.MacroF1 >= item.Threshold.F1
		} else {
			e.Pass = e.Pass && x.RMSE <= item.Threshold.Normal && x.MAE <= item.Threshold.MAE && y.RMSE <= item.Threshold.Shifted
		}
		out = append(out, e)
	}
	return out
}
func l1CurrAll(a []l1CurrentEval) bool { return len(a) == 2 && a[0].Pass && a[1].Pass }

func l1CurrTeach(t *testing.T, r *BrainRuntime, req htsResumeRequest, first int) map[string]any {
	fit := htsResumeLoad(t, req, req.Subject, "fit", first, first+64)
	check := htsResumeLoad(t, req, req.Subject, "check", first/4, first/4+16)
	conv := func(s []htsResumeRow) []k.NObservation {
		out := make([]k.NObservation, 0, len(s))
		for _, x := range s {
			out = append(out, k.NObservation{Input: htsResumeInput(x), Outcome: x.Outcome, ObservedAt: x.After, EpisodeID: x.Episode})
		}
		return out
	}
	id := fmt.Sprintf("hts-l1-completion-research-v1/%s/%d", req.Subject, first)
	x := conv(fit)
	a, _ := htsResumeMeasure(t, r, check, req.Subject == "ordering")
	seq, receipt, err := r.LearnCompositionWithDiagnosis(k.CompositionExposure{
		ID: id, Source: "hts-v1-observed-simulator", EpisodeID: id, IndependenceGroup: id, CausalGroup: req.Subject,
		Reliability: 1, Input: x[0].Input, Motor: []float64{0, 0, 0, 0}, After: s1Scene(s1Base),
		Resolution: &k.NResolutionLesson{Fit: x, Check: conv(check), Proposal: &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: k.NMetricCurriculumResearchV1, PreserveShared: true}},
	}, s1Base)
	s1Check(t, err)
	if receipt == nil {
		t.Fatal("missing native receipt")
	}
	b, _ := htsResumeMeasure(t, r, check, req.Subject == "ordering")
	return map[string]any{"id": id, "sequence": seq, "committed": receipt.Diagnosis.Committed, "cause": receipt.Diagnosis.Cause, "check_before": a, "check_after": b, "first": first, "grown": receipt.Diagnosis.Grown}
}

func l1CurrCopy(t *testing.T, from, to string) {
	a, err := os.Open(from)
	s1Check(t, err)
	defer a.Close()
	b, err := os.OpenFile(to, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	s1Check(t, err)
	_, err = io.Copy(b, a)
	s1Check(t, err)
	s1Check(t, b.Close())
}

func l1CurrProtected(t *testing.T, before, after *BrainRuntime, corpus string, ids []string) map[string]float64 {
	out := map[string]float64{}
	for _, subject := range ids {
		for _, dir := range []string{"normal", "shifted"} {
			test := htsResumeLoad(t, htsResumeRequest{Corpus: corpus}, subject, "dev0-"+dir, 0, 256)
			_, a := htsResumeMeasure(t, before, test, subject == "ordering")
			_, b := htsResumeMeasure(t, after, test, subject == "ordering")
			out[subject+"/"+dir] = l1MaxDelta(a, b)
		}
	}
	return out
}

func TestL1CurriculumCompletionResearch(t *testing.T) {
	var p l1CurrResearchPlan
	fn := os.Getenv("HORIZON_L1_COMPLETION")
	if fn == "" {
		t.Skip("no curriculum research request")
	}
	s1Read(t, fn, &p)
	if !((p.FirstBudget == 256 && p.MaxBudget == 512) || (p.FirstBudget == 512 && p.MaxBudget == 1024)) {
		t.Fatal("unexpected curriculum budget")
	}
	parent, wal := p.Parent, p.WAL
	current := l1Load(t, parent)
	if p.ExpectedParent == 0 {
		p.ExpectedParent = 81028
	}
	if current.LastSequence() != p.ExpectedParent {
		t.Fatal("wrong parent")
	}
	achieved := map[string]bool{"level": true, "ordering": true}
	protected := []string{"level", "ordering", "mix"}
	for _, k := range p.InitialMastered {
		achieved[k] = true
		protected = append(protected, k)
	}
	report := []map[string]any{}
	for n, item := range p.Items {
		before := l1CurrEval(t, current, p.Corpus, item)
		rec := map[string]any{"id": item.ID, "level": item.Level, "parent": current.LastSequence(), "before": before, "prerequisites": item.Prerequisites}
		missing := []string{}
		for _, dep := range item.Prerequisites {
			if !achieved[dep] {
				missing = append(missing, dep)
			}
		}
		rec["missing_prerequisites"] = missing
		if item.Role == "audit_only" {
			achieved[item.ID] = l1CurrAll(before)
			rec["status"] = "audit-only"
			rec["after"] = before
		} else {
			// Missing prerequisites are permitted only on a discarded diagnostic arm,
			// never on the retained curriculum lineage.
			dir := filepath.Join(p.Output, fmt.Sprintf("%02d-%s", n, item.ID))
			s1Check(t, os.Mkdir(dir, 0700))
			j := filepath.Join(dir, "journal.jsonl")
			l1CurrCopy(t, wal, j)
			work, handle := s1Open(t, parent, j)
			req := htsResumeRequest{Corpus: p.Corpus, Subject: item.ID}
			lessons := []map[string]any{}
			stages := [][]l1CurrentEval{}
			commits := 0
			for first := 0; first < p.MaxBudget; first += 64 {
				x := l1CurrTeach(t, work, req, first)
				lessons = append(lessons, x)
				if x["committed"].(bool) {
					commits++
				}
				if first+64 == p.FirstBudget || first+64 == p.MaxBudget {
					stages = append(stages, l1CurrEval(t, work, p.Corpus, item))
					// Continue through both intervals to verify a stable result.
				}
			}
			cp := filepath.Join(dir, "state.json")
			s1Check(t, work.Checkpoint(cp))
			s1Check(t, handle.Close())
			stable := len(stages) == 2 && l1CurrAll(stages[0]) && l1CurrAll(stages[1])
			drift := l1CurrProtected(t, current, work, p.Corpus, protected)
			safe := true
			for _, d := range drift {
				safe = safe && !math.IsNaN(d) && d <= 1e-12
			}
			rec["after"] = stages[len(stages)-1]
			rec["stages"] = stages
			rec["commits"] = commits
			rec["lessons"] = lessons
			rec["stable_two_intervals"] = stable
			rec["protected_drift"] = drift
			rec["trial_checkpoint"] = cp
			rec["trial_wal"] = j
			rec["trial_sequence"] = work.LastSequence()
			adopted := stable && safe && len(missing) == 0
			switch {
			case !safe:
				rec["status"] = "retention-regression"
			case len(missing) > 0:
				rec["status"] = "diagnostic-prerequisite-blocked"
			case !stable:
				rec["status"] = "did-not-master"
			default:
				rec["status"] = "provisionally-retained"
			}
			if adopted {
				history := l1Retention(t, l1Request{Source: p.Canonical, Historical: p.Historical, Oracle: p.Populations}, cp, l1Threshold{HistoricalAE: 1e-7, HistoricalS1: 1e-12, HistoricalS2: 1e-7})
				s1Write(t, filepath.Join(dir, "historical-retention.json"), history)
				adopted = history["pass"].(bool)
				if !adopted {
					rec["status"] = "retention-regression"
				}
			}
			rec["retained"] = adopted
			if adopted {
				achieved[item.ID] = true
				protected = append(protected, item.ID)
				current = work
				parent = cp
				wal = j
			}
		}
		report = append(report, rec)
		s1Write(t, filepath.Join(p.Output, "progress.json"), map[string]any{"items": report, "final_checkpoint": parent, "final_wal": wal, "final_sequence": current.LastSequence(), "achieved": achieved})
		b, _ := json.Marshal(rec["status"])
		t.Logf("%s: %s", item.ID, b)
	}
}

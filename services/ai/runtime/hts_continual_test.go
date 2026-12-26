package runtime

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type htsContinueRequest struct {
	htsResumeRequest
	Protected []string
	Audit     map[string]string
}

type htsProjectionError struct {
	Count, Available int
	RMSE, MAE        float64
}

type htsProjectionFeature struct {
	MetricMin, MetricMax, ActivationMin, ActivationMax float64
	MeanAbsContribution                                float64
	Nonzero, Seen                                      int
}

type htsProjectionAlias struct {
	Inputs, Distinct, CollidingPairs, ContradictingPairs int
}

func htsProjection(t *testing.T, r *BrainRuntime, rows []htsResumeRow, subject string) map[string]any {
	t.Helper()
	groups := map[string]htsProjectionError{}
	features := map[string]htsProjectionFeature{}
	projection := map[string]map[string][]float64{"native_code": {}, "native_activation": {}, "native_metric": {}}
	thresholds := []float64{.025, .12, .30, .45, .60, .73, .83}
	if subject != "square" {
		thresholds = []float64{.005, .035, .12, .26, .48, .75, 1.20}
	}
	accepted, known := 0, 0
	for _, row := range rows {
		out, err := r.ReadComposition(htsResumeInput(row), s1Base)
		s1Check(t, err)
		seq := row.Encoded.Sequence
		current := seq[len(seq)-1][0]
		axis := math.Abs(current)
		if subject != "square" {
			other := seq[len(seq)-1][1]
			if len(seq) > 1 {
				other = seq[len(seq)-2][0]
			}
			axis = math.Abs(current - other)
		}
		band := 0
		for band < len(thresholds) && axis >= thresholds[band] {
			band++
		}
		key := fmt.Sprintf("%d", band)
		bandError := groups[key]
		bandError.Count++
		value := 0.
		if out.Accepted {
			accepted++
		}
		if out.NResolution != nil && len(out.NResolution.Units) != 0 {
			bandError.Available++
			known++
			value = out.NResolution.Value
			var codes, activations, metrics strings.Builder
			for _, u := range out.NResolution.Units {
				if u.Metric == nil || u.Activation == nil {
					continue
				}
				fmt.Fprintf(&codes, "%d:%g;", u.Node, u.Code)
				fmt.Fprintf(&activations, "%d:%g;", u.Node, *u.Activation)
				fmt.Fprintf(&metrics, "%d:%g;", u.Node, *u.Metric)
				name := fmt.Sprint(u.Node)
				feature := features[name]
				if feature.Seen == 0 {
					feature.MetricMin, feature.MetricMax = *u.Metric, *u.Metric
					feature.ActivationMin, feature.ActivationMax = *u.Activation, *u.Activation
				}
				feature.MetricMin = math.Min(feature.MetricMin, *u.Metric)
				feature.MetricMax = math.Max(feature.MetricMax, *u.Metric)
				feature.ActivationMin = math.Min(feature.ActivationMin, *u.Activation)
				feature.ActivationMax = math.Max(feature.ActivationMax, *u.Activation)
				feature.Seen++
				feature.MeanAbsContribution += math.Abs(u.Contribution)
				if u.Contribution != 0 {
					feature.Nonzero++
				}
				features[name] = feature
			}
			if codes.Len() > 0 {
				for label, fingerprint := range map[string]string{"native_code": codes.String(), "native_activation": activations.String(), "native_metric": metrics.String()} {
					projection[label][fingerprint] = append(projection[label][fingerprint], row.Outcome)
				}
			}
		}
		delta := value - row.Outcome
		bandError.RMSE += delta * delta
		bandError.MAE += math.Abs(delta)
		groups[key] = bandError
	}
	for key, errors := range groups {
		errors.RMSE = math.Sqrt(errors.RMSE / float64(errors.Count))
		errors.MAE /= float64(errors.Count)
		groups[key] = errors
	}
	for id, feature := range features {
		feature.MeanAbsContribution /= float64(feature.Seen)
		features[id] = feature
	}
	aliases := map[string]htsProjectionAlias{}
	for label, values := range projection {
		counts := htsProjectionAlias{Distinct: len(values)}
		for _, labels := range values {
			counts.Inputs += len(labels)
			for i, a := range labels {
				for _, b := range labels[:i] {
					counts.CollidingPairs++
					if math.Abs(a-b) > .06 {
						counts.ContradictingPairs++
					}
				}
			}
		}
		aliases[label] = counts
	}
	return map[string]any{"cases": len(rows), "thresholds": thresholds, "bands": groups, "exact_aliases_over_all_visible_features": aliases,
		"outcome_difference_for_alias_count": .06, "features": features, "readouts": known, "native_precision_accepted": accepted}
}

func htsContinueMeasure(t *testing.T, r *BrainRuntime, req htsContinueRequest, subject string, folds []int) map[string]any {
	t.Helper()
	development := map[string]htsResumeDev{}
	projections := map[string]any{}
	for _, fold := range folds {
		development[fmt.Sprint(fold)] = htsResumeMeasureFold(t, r, req.htsResumeRequest, subject, fold)
		for _, dist := range []string{"normal", "shifted"} {
			set := fmt.Sprintf("dev%d-%s", fold, dist)
			rows := htsResumeLoad(t, req.htsResumeRequest, subject, set, 0, 256)
			projections[set] = htsProjection(t, r, rows, subject)
		}
	}
	return map[string]any{"development": development, "projections": projections}
}

func TestHTSContinualEducation(t *testing.T) {
	path := os.Getenv("HORIZON_HTS_CONTINUATION")
	if path == "" {
		t.Skip("requires HTS continuation request")
	}
	var request htsContinueRequest
	s1Read(t, path, &request)
	req := request.htsResumeRequest
	if req.Mode == "square-history-audit" {
		audit := map[string]any{}
		for name, state := range request.Audit {
			audit[name] = map[string]any{"shape": l1Stats(t, state), "review": htsContinueMeasure(t, l1Load(t, state), request, "square", []int{0, 1})}
		}
		s1Write(t, filepath.Join(req.Output, "audit.json"), audit)
		return
	}
	switch req.Subject {
	case "square", "repeat", "trend", "distance", "ordering":
	default:
		t.Fatal("material outside continuation scope")
	}
	if req.Mode == "train" {
		if req.First < 2048 || req.First%64 != 0 || req.End%64 != 0 || req.First >= req.End || req.End > 6144 {
			t.Fatal("invalid Fit window")
		}
		r, journal := s1Open(t, req.Parent, req.WAL)
		if r.LastSequence() != s1Snapshot(t, req.Parent).Sequence {
			t.Fatal("checkpoint and journal disagree")
		}
		out, err := os.OpenFile(filepath.Join(req.Output, "lesson-ledger.jsonl"), os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0600)
		s1Check(t, err)
		encoder := json.NewEncoder(out)
		for index := req.First; index < req.End; index += 64 {
			lesson := htsResumeTeach(t, r, req, index)
			s1Check(t, encoder.Encode(lesson))
			s1Check(t, out.Sync())
			t.Logf("%s Fit %d–%d sequence %d %s %s", req.Subject, lesson.First, lesson.End, lesson.AfterSequence, lesson.Outcome, lesson.Cause)
		}
		s1Check(t, out.Close())
		s1Check(t, r.Checkpoint(filepath.Join(req.Output, "state.json")))
		s1Check(t, journal.Close())
	} else if req.Mode != "measure" {
		t.Fatal("unknown HTS continuation operation")
	}
	state := filepath.Join(req.Output, "state.json")
	trained := l1Load(t, state)
	review := htsContinueMeasure(t, trained, request, req.Subject, []int{0, 1, req.Fold})
	retention := htsResumeRetention(t, req, state)
	stable := map[string][]htsResumeDev{}
	for _, subject := range request.Protected {
		if subject == "level" || subject == "mix" {
			continue
		}
		auditRequest := req
		auditRequest.Corpus = filepath.Join(filepath.Dir(req.Corpus), subject)
		stable[subject] = []htsResumeDev{htsResumeMeasureFold(t, trained, auditRequest, subject, 0), htsResumeMeasureFold(t, trained, auditRequest, subject, 1)}
		retention["pass"] = retention["pass"].(bool) && stable[subject][0].Pass && stable[subject][1].Pass
	}
	retention["new_stable_materials"] = stable
	s1Write(t, filepath.Join(req.Output, "block.json"), map[string]any{"shape": l1Stats(t, state), "first": req.First,
		"end": req.End, "retention": retention, "review": review})
}

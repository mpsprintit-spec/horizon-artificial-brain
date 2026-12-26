package runtime

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestMarginIndependentEvaluation(t *testing.T) {
	base := os.Getenv("HORIZON_MARGIN_ROOT")
	if base == "" {
		t.Skip("requires research workspace")
	}
	work := filepath.Join(base, "native-research/evidence")
	parent := l1Load(t, filepath.Join(base, "sources/recovery/candidate/brain_memory.json"))
	ctrl := l1Load(t, filepath.Join(base, "work/blocks/ordering-1/state.json"))
	candidate := l1Load(t, filepath.Join(work, "arm-growth/state.json"))
	boundary := l1Load(t, filepath.Join(work, "arm-boundary/state.json"))
	states := map[string]*BrainRuntime{"parent": parent, "old_method": ctrl, "research": candidate, "boundary": boundary}
	req := htsResumeRequest{Corpus: filepath.Join(work, "dev-corpus")}
	out := map[string]any{}
	for _, fold := range []int{0, 1, 2, 3, 4, 29, 31} {
		for _, d := range []string{"normal", "shifted"} {
			split := fmt.Sprintf("dev%d-%s", fold, d)
			rows := htsResumeLoad(t, req, "ordering", split, 0, 256)
			out[split] = nMarginPanel(t, states, rows)
		}
	}
	for i := 0; i < 14; i++ {
		split := fmt.Sprintf("stress%d", i)
		out[split] = nMarginPanel(t, states, htsResumeLoad(t, req, "ordering", split, 0, 256))
	}
	for name, r := range states {
		if r.LastSequence() == 0 {
			t.Fatal(name, "invalid checkpoint")
		}
	}
	b, err := json.MarshalIndent(out, "", "  ")
	s1Check(t, err)
	s1Check(t, os.WriteFile(filepath.Join(work, "boundary-evaluation.json"), b, 0600))
}

func nMarginPanel(t *testing.T, states map[string]*BrainRuntime, rows []htsResumeRow) map[string]any {
	ret := map[string]any{}
	for name, r := range states {
		summary, _ := htsResumeMeasure(t, r, rows, true)
		nTol, nSign, nAblated, nBadAccepted := 0, 0, 0, 0
		for _, row := range rows {
			result, err := r.ReadComposition(htsResumeInput(row), s1Base)
			s1Check(t, err)
			x := result.NResolution
			if x == nil {
				t.Fatalf("%s %s: no native result (%s)", name, row.Episode, result.Status)
			}
			if result.Accepted && math.Abs(x.Value-row.Outcome) > .06 {
				nBadAccepted++
			}
			if math.Abs(x.Value-row.Outcome) <= .06 {
				nTol++
			}
			if x.Value*row.Outcome > 0 {
				nSign++
			}
			// The installed single appended projection is last in learned feature order.
			raw := 0.
			for i, u := range x.Units {
				if (name != "research" && name != "boundary") || i+1 < len(x.Units) {
					raw += u.Contribution
				}
			}
			// Research readout is never clipped at magnitude 1 on these label-scale panels.
			if name == "research" || name == "boundary" {
				if math.Abs(x.Value) >= 1 {
					t.Fatal("cannot ablate clipped result reliably")
				}
				bias := x.Value
				for _, u := range x.Units {
					bias -= u.Contribution
				}
				if (raw+bias)*row.Outcome > 0 {
					nAblated++
				}
			}
		}
		ret[name] = map[string]any{"summary": summary, "point_tol_006": nTol, "sign_correct": nSign, "sign_correct_without_new_feature": nAblated, "accepted_wrong006": nBadAccepted}
	}
	return ret
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func cpsSame(t *testing.T, x, y *k.PredictionAssessment) {
	t.Helper()
	if !slices.Equal(x.NodeIDs, y.NodeIDs) || math.Abs(x.Confidence-y.Confidence) > 1e-10 || math.Abs(x.EvidenceMass-y.EvidenceMass) > 1e-10 {
		t.Fatal("detached assessment differs from real preview")
	}
}
func TestCPSOperations(t *testing.T) {
	cp, root, out := os.Getenv("DC_CHECK"), os.Getenv("DC_FIX"), os.Getenv("DC_OUT")
	if cp == "" || out == "" {
		t.Skip()
	}
	r := l1Load(t, cp)
	before, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	state := k.NativeDigest([]any{r.activation.SnapshotState(), r.evidence.Snapshot(), r.LastSequence()})
	s := dcHistoricalSpec(t, r, root)
	z := longZeroMask(t, s, r)
	at := propTime(r).Add(100 * time.Millisecond)
	var cases []dcSingle
	s1Read(t, filepath.Join(root, "first-output.json"), &cases)
	f, err := os.Create(filepath.Join(out, "operations.jsonl"))
	s1Check(t, err)
	defer f.Close()
	enc := json.NewEncoder(f)
	seen := map[string]bool{}
	for _, c := range cases {
		key := k.NativeDigest(c.Trace)
		if seen[key] {
			continue
		}
		seen[key] = true
		// The parent is observed with and without attached provenance.
		plain := r.activation.PreviewLearnedPopulation(c.Trace, at)
		d := a.NewDCTrace(key, false, nil)
		d.CPS = &a.CPSAudit{Cases: []a.CPSCase{{}}}
		r.activation.DCCT = d
		base := r.activation.PreviewLearnedPopulation(c.Trace, at)
		r.activation.DCCT = nil
		cpsSame(t, plain, base)
		cpsSame(t, base, d.CPS.Cases[0].Read)
		n := 0
		for stream, frames := range [][][]k.NodeID{c.Trace.Context, c.Trace.Data, c.Trace.Stimulus} {
			for index, frame := range frames {
				u := d.CPS.Inputs[n]
				if u.Episode != key || u.Stream != []string{"context", "data", "stimulus"}[stream] || u.FrameIndex != index || u.InjectionStep != n || !u.At.Equal(at) || !slices.Equal(u.Members, frame) {
					t.Fatal("information identity mismatch")
				}
				n++
			}
		}
		if len(d.CPS.Inputs) != n {
			t.Fatal("extra information events")
		}
		s1Check(t, enc.Encode(map[string]any{"key": key, "panel": c.Panel, "id": c.ID, "control": "baseline", "assessment": base, "trace": d}))
		for name, ctl := range map[string]a.CPSControl{"empty-recurrent": {EmptyRecurrent: true}, "unconditional-data": {IgnoreDataMatch: true}, "no-modulation": {SkipModulation: true}, "empty-read-credit": {EmptyReadCredit: true}} {
			alt := a.NewDCTrace(key, false, nil)
			alt.CPSControl = &ctl
			r.activation.DCCT = alt
			p := r.activation.PreviewLearnedPopulation(c.Trace, at)
			r.activation.DCCT = nil
			if name == "no-modulation" {
				cpsSame(t, p, d.CPS.NoMod)
			}
			if name == "empty-read-credit" {
				cpsSame(t, p, d.CPS.NoCredit)
			}
			s1Check(t, enc.Encode(map[string]any{"key": key, "panel": c.Panel, "id": c.ID, "control": name, "assessment": p, "credit": alt.PreviewCredit, "answer": dcMeter(t, r, s, z, c, p)}))
		}
	}
	after, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	if !slices.Equal(before, after) || state != k.NativeDigest([]any{r.activation.SnapshotState(), r.evidence.Snapshot(), r.LastSequence()}) {
		t.Fatal("diagnostic changed parent")
	}
	t.Log("distinct neural prefixes", len(seen))
}

func TestCPSWholeInput(t *testing.T) {
	cp, root, out := os.Getenv("DC_CHECK"), os.Getenv("DC_FIX"), os.Getenv("DC_OUT")
	if cp == "" || out == "" {
		t.Skip()
	}
	r := l1Load(t, cp)
	at := propTime(r).Add(100 * time.Millisecond)
	var cases []dcSingle
	s1Read(t, filepath.Join(root, "first-output.json"), &cases)
	f, err := os.Create(filepath.Join(out, "whole-input.jsonl"))
	s1Check(t, err)
	defer f.Close()
	enc := json.NewEncoder(f)
	seen := map[string]bool{}
	for _, c := range cases {
		key := k.NativeDigest(c.Trace)
		if seen[key] {
			continue
		}
		seen[key] = true
		d := a.NewDCTrace(key, false, nil)
		d.CPS = &a.CPSAudit{Cases: []a.CPSCase{{}}}
		for i := range c.Trace.Data {
			d.CPS.Cases = append(d.CPS.Cases, a.CPSCase{Drop: []int{i}})
			for j := i + 1; j < len(c.Trace.Data); j++ {
				d.CPS.Cases = append(d.CPS.Cases, a.CPSCase{Drop: []int{i, j}})
			}
		}
		r.activation.DCCT = d
		factual := r.activation.PreviewLearnedPopulation(c.Trace, at)
		r.activation.DCCT = nil
		for _, u := range d.CPS.Cases[1:] {
			alt := c.Trace.Clone()
			for j := len(u.Drop) - 1; j >= 0; j-- {
				n := u.Drop[j]
				alt.Data = append(alt.Data[:n], alt.Data[n+1:]...)
			}
			branch := a.NewDCTrace(key, false, nil)
			branch.PreviewPatternInput = alt
			r.activation.DCCT = branch
			part := r.activation.PreviewLearnedPopulation(c.Trace, at)
			r.activation.DCCT = nil
			cpsSame(t, u.Read, part)
			whole := a.NewDCTrace(key, false, nil)
			r.activation.DCCT = whole
			full := r.activation.PreviewLearnedPopulation(alt, at)
			r.activation.DCCT = nil
			s1Check(t, enc.Encode(map[string]any{"key": key, "drop": u.Drop, "factual": factual, "branch": part, "whole": full, "branchCredit": branch.PreviewCredit, "wholeCredit": whole.PreviewCredit, "physicalSteps": []int{d.Steps, whole.Steps}, "information": d.CPS.Inputs}))
		}
	}
}

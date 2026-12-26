//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"
)

type dcOption struct {
	IDs       []k.NodeID
	Scores    []float64
	Uncertain bool
}

// Diagnostic of the vector actually read by the existing selector.
// Its discrete decision is never an input to the contribution recorder.
func dcOptions(p *k.PredictionAssessment, d *a.DCTrace, key int) dcOption {
	var x dcOption
	f := d.Frames[1].Field.A
	best := 0.
	for _, opt := range p.Alternatives {
		s := 0.
		for _, id := range opt.NodeIDs {
			v := f[id]
			s += min(1., max(0., v.V-v.D[key]))
		}
		s /= float64(len(opt.NodeIDs))
		x.Scores = append(x.Scores, s)
		if s > best {
			best = s
			x.IDs = opt.NodeIDs
		}
	}
	for _, v := range x.Scores {
		if best > v && best-v <= 1e-10 {
			x.Uncertain = true
		}
	}
	if best > 0 && best <= 1e-10 {
		x.Uncertain = true
	}
	return x
}
func TestDCSelection(t *testing.T) {
	root, cp, out := os.Getenv("DC_FIX"), os.Getenv("DC_CHECK"), os.Getenv("DC_OUT")
	if cp == "" || out == "" {
		t.Skip("needs parent and archived cases")
	}
	r := l1Load(t, cp)
	stamp := func() string {
		data, err := r.brain.CanonicalJSON()
		s1Check(t, err)
		return s1Digest(data) + k.NativeDigest([]any{r.activation.SnapshotState(), r.evidence.Snapshot(), r.LastSequence()})
	}
	before := stamp()
	var cases []dcSingle
	s1Read(t, filepath.Join(root, "first-output.json"), &cases)
	at := propTime(r).Add(100 * time.Millisecond)
	file, err := os.Create(filepath.Join(out, "selection.jsonl"))
	s1Check(t, err)
	defer file.Close()
	enc := json.NewEncoder(file)
	seen := map[string]bool{}
	count := 0
	for _, c := range cases {
		id := k.NativeDigest(c.Trace)
		if seen[id] {
			continue
		}
		seen[id] = true
		run := func(d *a.DCTrace) *k.PredictionAssessment {
			r.activation.DCCT = d
			p := r.activation.PreviewLearnedPopulation(c.Trace, at)
			r.activation.DCCT = nil
			if d != nil && (!d.Complete || len(d.Frames) != 2) {
				t.Fatal("incomplete preview", id, d.Issues)
			}
			return p
		}
		plain := run(nil)
		scout := a.NewDCTrace(id, false, nil)
		run(scout)
		group := a.DCGroup{Mode: a.DCBoth}
		for _, q := range scout.Events {
			if q.Signed.V != 0 || q.Confidence.V != 0 {
				group.Members = append(group.Members, q.Address.K)
			}
		}
		d := a.NewDCTrace(id, true, []a.DCGroup{group})
		p := run(d)
		if !reflect.DeepEqual(plain, p) || !slices.Equal(p.NodeIDs, dcOptions(p, d, 0).IDs) {
			t.Fatal("observation mismatch")
		}
		omitted := a.NewDCTrace(id, false, nil)
		omitted.OmitLearnedChannels = true
		noPatterns := run(omitted)
		if !omitted.OmitLearnedChannels || len(omitted.PreviewCredit) > 0 {
			t.Fatal("omission failed")
		}
		s1Check(t, enc.Encode(map[string]any{"prefix": id, "input": c.Trace, "assessment": p, "base": dcOptions(p, d, 0), "trace": d, "omit": noPatterns, "patternSuppressed": omitted.OmitLearnedChannels}))
		var keys []int
		for key := range d.Groups {
			keys = append(keys, key)
		}
		slices.Sort(keys)
		for _, key := range keys {
			g := d.Groups[key]
			alt := a.NewDCTrace(id, false, nil)
			alt.Cuts = map[a.DCAddress]a.DCMode{}
			for _, j := range g.Members {
				alt.Cuts[d.Events[j-1].Address] = g.Mode
			}
			q := run(alt)
			for addr := range alt.Cuts {
				if addr.K > len(alt.Events) || alt.Events[addr.K-1].Address != addr {
					t.Fatal("misaligned pulse")
				}
			}
			measured := dcOptions(q, alt, 0)
			if !slices.Equal(q.NodeIDs, measured.IDs) {
				t.Fatal("selector readout mismatch")
			}
			s1Check(t, enc.Encode(map[string]any{"prefix": id, "key": key, "estimate": dcOptions(p, d, key), "actual": measured, "supportFixed": reflect.DeepEqual(q.Alternatives, p.Alternatives), "assessment": q, "prediction": alt.Frames[1].Field}))
			count++
		}
	}
	if stamp() != before {
		t.Fatal("preview changed brain")
	}
	t.Logf("cases=%d prefixes=%d native interventions=%d", len(cases), len(seen), count)
}

func TestDCCross(t *testing.T) {
	root, cp, out := os.Getenv("DC_FIX"), os.Getenv("DC_CHECK"), os.Getenv("DC_OUT")
	if cp == "" || out == "" {
		t.Skip("needs parent and archived cases")
	}
	r := l1Load(t, cp)
	before, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	stamp := k.NativeDigest([]any{r.activation.SnapshotState(), r.evidence.Snapshot(), r.LastSequence()})
	s := dcHistoricalSpec(t, r, root)
	z := longZeroMask(t, s, r)
	var cases []dcSingle
	s1Read(t, filepath.Join(root, "first-output.json"), &cases)
	at := propTime(r).Add(100 * time.Millisecond)
	file, err := os.Create(filepath.Join(out, "cross.jsonl"))
	s1Check(t, err)
	defer file.Close()
	enc := json.NewEncoder(file)
	byID := map[int]map[string]dcSingle{}
	for _, c := range cases {
		if byID[c.ID] == nil {
			byID[c.ID] = map[string]dcSingle{}
		}
		byID[c.ID][c.Panel] = c
	}
	for i := 1; i <= 96; i++ {
		q := byID[i]
		list := []dcSingle{q["relevant-context-switch"], q["irrelevant-extra-evidence"], q["irrelevant-prefix-evidence"], q["relevant-context-masked"]}
		for _, c := range list {
			if c.Trace == nil || !reflect.DeepEqual(list[0].Case, c.Case) || !reflect.DeepEqual(list[0].Trace.Context, c.Trace.Context) || !reflect.DeepEqual(list[0].Trace.Stimulus, c.Trace.Stimulus) {
				t.Fatal("unpaired", i)
			}
		}
		for _, pair := range [][2]int{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 2}, {3, 3}} {
			x, y := list[pair[0]], list[pair[1]]
			d := a.NewDCTrace(k.NativeDigest([]any{i, pair}), false, nil)
			d.PreviewPatternInput = y.Trace
			r.activation.DCCT = d
			p := r.activation.PreviewLearnedPopulation(x.Trace, at)
			r.activation.DCCT = nil
			if !d.Complete || len(d.Frames) != 2 {
				t.Fatal("incomplete")
			}
			if pair[0] == pair[1] && !reflect.DeepEqual(p, r.activation.PreviewLearnedPopulation(x.Trace, at)) {
				t.Fatal("sham changed result")
			}
			answer := dcMeter(t, r, s, z, x, p)
			s1Check(t, enc.Encode(map[string]any{"id": i, "pulseInput": x.Panel, "patternInput": y.Panel, "cell": pair, "pre": d.Frames[0].Field, "post": d.Frames[1].Field, "patternCredit": d.PreviewCredit, "assessment": p, "answer": answer}))
		}
	}
	after, err := r.brain.CanonicalJSON()
	s1Check(t, err)
	if !slices.Equal(before, after) || stamp != k.NativeDigest([]any{r.activation.SnapshotState(), r.evidence.Snapshot(), r.LastSequence()}) {
		t.Fatal("changed brain")
	}
}

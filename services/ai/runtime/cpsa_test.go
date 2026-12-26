//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"testing"
	"time"
)

func init() {
	a.Collective = os.Getenv("JOINT") == "1"
	k.Projection = os.Getenv("TEMPORAL") == "2"
	k.Completion = os.Getenv("TEMPORAL") == "3"
	k.PrefixTransitions = os.Getenv("TEMPORAL") == "5"
	k.Span = os.Getenv("TEMPORAL") == "4"
	k.Temporal = os.Getenv("TEMPORAL") == "1"
}
func TestCPS(t *testing.T) {
	root, cp, out := os.Getenv("DC_FIX"), os.Getenv("DC_CHECK"), os.Getenv("DC_OUT")
	if cp == "" {
		t.Skip()
	}
	r := l1Load(t, cp)
	s := dcHistoricalSpec(t, r, root)
	z := longZeroMask(t, s, r)
	at := propTime(r).Add(100 * time.Millisecond)
	var cases []dcSingle
	s1Read(t, filepath.Join(root, "first-output.json"), &cases)
	type frame = []k.NodeID
	templates := map[[2]int]dcSingle{}
	for _, c := range cases {
		if c.Panel == "relevant-context-switch" {
			templates[[2]int{c.Case.Initial.Env, c.Case.Initial.Bin}] = c
		}
	}
	f, err := os.Create(filepath.Join(out, "audit.jsonl"))
	s1Check(t, err)
	defer f.Close()
	enc := json.NewEncoder(f)
	seed := int64(912731)
	if os.Getenv("BLIND") == "1" {
		seed = 817422
	} else if os.Getenv("BLIND") == "2" {
		seed = 572887
	} else if os.Getenv("BLIND") == "3" {
		seed = 611901
	}
	if raw := os.Getenv("CPS_SEED"); raw != "" {
		v, err := strconv.ParseInt(raw, 10, 64)
		s1Check(t, err)
		seed = v
	}
	rng := rand.New(rand.NewSource(seed))
	var answers []dcAnswer
	for i := 0; i < 48; i++ {
		env, bin := i%2, (i/2%2)*2
		c := templates[[2]int{env, bin}]
		c.ID = i + 1
		x := propRouteSample(t, s, r, z, rng, env, bin, "novel-regime")
		c.Case.Initial = x
		c.Case.ObservedFirst = x.Signal
		c.Case.MeterTruth = x.Target + .016*(x.X[1]-x.X[3])
		h := c.Trace.Data[0]
		b := c.Trace.Data[1]
		other := templates[[2]int{1 - env, bin}].Trace.Data[1]
		n := frame{29, 30, 31, 32}
		m := frame{25, 28, 31, 32}
		for name, data := range map[string][]frame{"clean": {h, b}, "prefix": {n, h, b}, "middle": {h, n, b}, "end": {h, b, n}, "many": {n, h, m, b, n}, "new": {h, b, m}, "move": {b, h}, "removed": {h}, "cancel": {h, other, h, b}, "changed": {h, other, b}, "repeat": {h, b, b}, "conflict": {h, append(slices.Clone(b), other...)}, "ab": {h, b, n, m}, "ba": {h, b, m, n}, "subset": {h, b[:3]}, "superset": {h, append(slices.Clone(b), m...)}, "joint": {h, b, n, n}, "expired": append([]frame{h, b}, func() []frame {
			v := make([]frame, 64)
			for j := range v {
				v[j] = n
			}
			return v
		}()...)} {
			t0 := c.Trace.Clone()
			t0.Data = data
			c.Panel = name
			if name == "removed" || name == "move" || name == "conflict" || name == "expired" {
				c.Case.MeterTruth = x.Signal
			} else {
				c.Case.MeterTruth = x.Target + .016*(x.X[1]-x.X[3])
			}
			if i >= 4 || len(data) > 6 {
				answers = append(answers, dcMeter(t, r, s, z, c, r.activation.PreviewLearnedPopulation(t0, at)))
				continue
			}
			d := a.NewDCTrace(fmt.Sprint(i, name), false, nil)
			d.CPS = &a.CPSAudit{Cases: []a.CPSCase{{}}}
			for j := range data {
				d.CPS.Cases = append(d.CPS.Cases, a.CPSCase{Drop: []int{j}})
				for l := j + 1; l < len(data); l++ {
					d.CPS.Cases = append(d.CPS.Cases, a.CPSCase{Drop: []int{j, l}})
				}
			}
			r.activation.DCCT = d
			actual := r.activation.PreviewLearnedPopulation(t0, at)
			r.activation.DCCT = nil
			answers = append(answers, dcMeter(t, r, s, z, c, actual))
			var refs []any
			for _, u := range d.CPS.Cases {
				alt := t0.Clone()
				for j := len(u.Drop) - 1; j >= 0; j-- {
					n := u.Drop[j]
					alt.Data = append(alt.Data[:n], alt.Data[n+1:]...)
				}
				ref := a.NewDCTrace("reference", false, nil)
				ref.PreviewPatternInput = alt
				r.activation.DCCT = ref
				p := r.activation.PreviewLearnedPopulation(t0, at)
				r.activation.DCCT = nil
				if !reflect.DeepEqual(ref.PreviewCredit, u.Channels.Credit) || !slices.Equal(p.NodeIDs, u.Read.NodeIDs) || math.Abs(p.Confidence-u.Read.Confidence) > 1e-10 {
					t.Fatal(name, u.Drop)
				}
				refs = append(refs, []any{ref.PreviewCredit, p, dcMeter(t, r, s, z, c, p), dcMeter(t, r, s, z, c, u.Read)})
			}
			s1Check(t, enc.Encode([]any{name, i, t0, d, refs, actual}))
		}
	}
	s1Write(t, filepath.Join(out, "held.json"), answers)
}

func TestCPSRepeat(t *testing.T) {
	root, out := os.Getenv("UNCA_ARCHIVED_OUT"), os.Getenv("DC_OUT")
	if root == "" || out == "" {
		t.Skip()
	}
	r := l1Load(t, filepath.Join(root, "edge-calibration.json"))
	rows, err := readEventSegment(filepath.Join(root, "edge-arm-0.wal"), r.LastSequence()+1)
	s1Check(t, err)
	for i := 0; i < 4; i++ {
		id := fmt.Sprint("repeat", i)
		var received []k.NodeID
		for j, row := range rows {
			e := *row.Event
			e.ID = fmt.Sprint(id, "-", j)
			e.Timestamp = e.Timestamp.Add(time.Duration(i) * time.Minute)
			if e.EpisodeID != "" {
				e.EpisodeID = e.ID
			}
			if j == 0 {
				e.ID = id
				e.EpisodeID = id
				dcObserve(t, r, e, a.DCUse, "", nil)
				p := r.activation.SnapshotState().Pending[id]
				if p.Witness == nil {
					t.Fatal(r.activation.DCReport())
				}
				received = p.Output
			} else if j == len(rows)-1 {
				dcObserve(t, r, e, "", id, received)
			} else {
				dcObserve(t, r, e, "", "", nil)
			}
		}
		path := filepath.Join(out, "repeat.json")
		s1Check(t, r.Checkpoint(path))
		r = l1Load(t, path)
		st := r.activation.SnapshotState()
		f, err := os.Stat(path)
		s1Check(t, err)
		if len(st.CreditReceipts) != i+1 {
			t.Fatal("lost receipt")
		}
		data, err := json.Marshal(st.CreditReceipts)
		s1Check(t, err)
		t.Log(i+1, f.Size(), len(data), len(st.CreditReceipts[i].Pending.Witness.Joint))
	}
}

// Probe new ordering, cancellation, and an edge-deleted copy of the graph.
// The sensor sequence, never the meter value, enters the preview.
func TestCPSPairs(t *testing.T) {
	cp, root, out := os.Getenv("DC_CHECK"), os.Getenv("DC_FIX"), os.Getenv("DC_OUT")
	if cp == "" {
		t.Skip()
	}
	r := l1Load(t, cp)
	s := dcHistoricalSpec(t, r, root)
	z := longZeroMask(t, s, r)
	at := propTime(r).Add(100 * time.Millisecond)
	var cases []dcSingle
	s1Read(t, filepath.Join(root, "first-output.json"), &cases)
	var rows []any
	type frame = []k.NodeID
	for _, c := range cases {
		if c.Panel != "relevant-context-switch" {
			continue
		}
		h, b := c.Trace.Data[0], c.Trace.Data[1]
		other := frame{13, 14, 15, 16}
		if c.Case.Initial.Env == 0 {
			other = frame{17, 18, 19, 20}
		}
		n := frame{29, 30, 31, 32}
		original := c.Case.MeterTruth
		for name, data := range map[string][]frame{"initial": {h, other}, "replace": {h, other, h, b}, "revoke": {h, b, h}, "noise": {h, b, n}, "clean": {h, b}, "reverse": {b, h}, "compound": {h, b, other}, "topology": {h, b, n}} {
			c.Panel = name
			c.Case.MeterTruth = original
			if name == "revoke" || name == "reverse" {
				c.Case.MeterTruth = c.Case.ObservedFirst
			}
			if name == "initial" || name == "compound" {
				x := c.Case.Initial.X
				v := .66*x[0]*x[0] - .22
				if (c.Case.Initial.Env != 0) != (c.Case.Initial.Bin == 0) {
					v = .44*x[2] + .23*x[0] - .18*x[3]
				}
				c.Case.MeterTruth = v + .016*(x[1]-x[3])
			}
			tr := c.Trace.Clone()
			tr.Data = data
			d := a.NewDCTrace(fmt.Sprint(c.ID, name), false, nil)
			r.activation.DCCT = d
			p := r.activation.PreviewLearnedPopulation(tr, at)
			r.activation.DCCT = nil
			before := len(d.Events)
			var cut *k.ConductedEdge
			if name == "topology" && before > 0 {
				edge := d.Events[0].Address.Edge
				cut = &edge
				node := r.activation.Memory.Registry.GetByID(edge.Source)
				prior := node.Synapses[edge.Target]
				if len(prior) == 0 {
					t.Fatal("missing edge")
				}
				delete(node.Synapses, edge.Target)
				d = a.NewDCTrace("cut", false, nil)
				r.activation.DCCT = d
				p = r.activation.PreviewLearnedPopulation(tr, at)
				r.activation.DCCT = nil
				node.Synapses[edge.Target] = prior
			}
			rows = append(rows, []any{dcMeter(t, r, s, z, c, p), cut, before, len(d.Events), d.PreviewCredit})
		}
	}
	s1Write(t, filepath.Join(out, "pairs.json"), rows)
}

func TestCPSAblate(t *testing.T) {
	cp, out := os.Getenv("DC_CHECK"), os.Getenv("DC_OUT")
	if cp == "" {
		t.Skip()
	}
	r := l1Load(t, cp)
	receipts := r.activation.SnapshotState().CreditReceipts
	if len(receipts) != 1 {
		t.Fatal("expected one receipt")
	}
	seen := map[k.ConductedEdge]bool{}
	for _, edge := range receipts[0].Pending.Group.Edges {
		edge.Lag = 0
		if seen[edge] {
			continue
		}
		seen[edge] = true
		syn := r.brain.ConductedSynapse(edge)
		if syn == nil || syn.Dynamic.Conductance == nil || len(syn.Dynamic.Conductance.Refs) != 1 {
			t.Fatal("invalid ablation")
		}
		syn.Dynamic.Conductance = nil
	}
	dcHistoricalLoaded(t, r, os.Getenv("DC_FIX"), out)
}

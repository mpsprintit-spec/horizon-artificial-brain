//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

type dcResponse struct {
	Rank       [][]k.NodeID
	States     []map[k.NodeID]float64
	Confidence []map[k.NodeID]float64
	Forecasts  []a.Prediction
	Trace      *a.DCTrace
}

func dcRank(x a.Result) []k.NodeID {
	out := []k.NodeID{}
	for _, n := range x.RankedNodes {
		out = append(out, n.ID)
	}
	return out
}
func dcProbe(t *testing.T, fixture string, wal []LoggedEvent, d *a.DCTrace, disconnect *k.ConductedEdge) dcResponse {
	t.Helper()
	r := l1Load(t, filepath.Join(os.Getenv("UNCA_ARCHIVED_OUT"), fixture+"-calibration.json"))
	r.activation.DCCT = d
	if disconnect != nil {
		n := r.brain.Registry.GetByID(disconnect.Source)
		s := r.brain.ConductedSynapse(*disconnect)
		if s == nil {
			t.Fatal("absent edge")
		}
		n.Synapses[disconnect.Target] = slices.DeleteFunc(n.Synapses[disconnect.Target], func(x *k.Synapse) bool { return x == s })
	}
	var o dcResponse
	o.Trace = d
	if fixture == "raw" {
		z, err := r.ProcessSensorObservation(*wal[0].Event.SensorObservation)
		s1Check(t, err)
		o.Rank = append(o.Rank, z.State.ActiveNodeIDs)
		o.States = append(o.States, z.State.Activations)
		o.Confidence = append(o.Confidence, r.activation.SnapshotState().InternalConfidence)
	} else {
		z, _, err := r.Process(*wal[0].Event)
		s1Check(t, err)
		o.Rank = append(o.Rank, dcRank(z))
		o.States = append(o.States, z.Activations)
		o.Confidence = append(o.Confidence, z.Confidence)
	}
	o.Forecasts = append(o.Forecasts, r.activation.PredictionSnapshot())
	for _, elapsed := range []time.Duration{time.Second, 2 * time.Second} {
		z, _, err := r.ThinkAt(1, wal[0].Timestamp.Add(elapsed))
		s1Check(t, err)
		o.Rank = append(o.Rank, dcRank(z.Result))
		o.States = append(o.States, z.Activations)
		o.Confidence = append(o.Confidence, z.Confidence)
		o.Forecasts = append(o.Forecasts, z.Prediction)
	}
	return o
}
func TestDCAuthentic(t *testing.T) {
	if os.Getenv("UNCA_ARCHIVED_OUT") == "" || os.Getenv("DC_OUT") == "" {
		t.Skip("requires archive and output directory")
	}
	for _, fixture := range []string{"raw", "edge"} {
		t.Run(fixture, func(t *testing.T) {
			root := os.Getenv("UNCA_ARCHIVED_OUT")
			r := l1Load(t, filepath.Join(root, fixture+"-calibration.json"))
			wal, err := readEventSegment(filepath.Join(root, fixture+"-arm-0.wal"), r.LastSequence()+1)
			s1Check(t, err)
			scout := dcProbe(t, fixture, wal, a.NewDCTrace("dispatch", false, nil), nil)
			untouched := dcProbe(t, fixture, wal, nil, nil)
			z1, _ := json.Marshal([]any{scout.States, scout.Confidence, scout.Forecasts, scout.Rank})
			z2, _ := json.Marshal([]any{untouched.States, untouched.Confidence, untouched.Forecasts, untouched.Rank})
			if string(z1) != string(z2) {
				t.Fatal("passive probe changes authentic outputs")
			}
			var ids []int
			for _, p := range scout.Trace.Events {
				if p.Address.Phase == "stimulus" && (p.Signed.V != 0 || p.Confidence.V != 0) {
					ids = append(ids, p.Address.K)
				}
			}
			var joint []a.DCGroup
			for i, x := range ids {
				for _, y := range ids[i+1:] {
					for _, m := range []a.DCMode{a.DCAmplitude, a.DCConfidence, a.DCBoth} {
						joint = append(joint, a.DCGroup{Members: []int{x, y}, Mode: m})
					}
				}
			}
			base := dcProbe(t, fixture, wal, a.NewDCTrace("dispatch", true, joint), nil)
			file, err := os.Create(filepath.Join(os.Getenv("DC_OUT"), fixture+".jsonl"))
			s1Check(t, err)
			defer file.Close()
			enc := json.NewEncoder(file)
			s1Check(t, enc.Encode(map[string]any{"base": base}))
			var keys []int
			for key := range base.Trace.Groups {
				keys = append(keys, key)
			}
			slices.Sort(keys)
			for _, key := range keys {
				g := base.Trace.Groups[key]
				d := a.NewDCTrace("dispatch", false, nil)
				d.Cuts = map[a.DCAddress]a.DCMode{}
				for _, q := range g.Members {
					d.Cuts[base.Trace.Events[q-1].Address] = g.Mode
				}
				alt := dcProbe(t, fixture, wal, d, nil)
				for addr := range d.Cuts {
					if addr.K > len(d.Events) || d.Events[addr.K-1].Address != addr {
						t.Fatalf("unmatched event %v", addr)
					}
				}
				s1Check(t, enc.Encode(map[string]any{"key": key, "group": g, "other": alt}))
			}
			seen := map[k.ConductedEdge]bool{}
			for _, q := range ids {
				edge := base.Trace.Events[q-1].Address.Edge
				if seen[edge] {
					continue
				}
				seen[edge] = true
				alt := dcProbe(t, fixture, wal, nil, &edge)
				s1Check(t, enc.Encode(map[string]any{"disconnected": edge, "other": alt}))
			}
			t.Logf("%s origins=%v interventions=%d structures=%d native frames=%d", fixture, ids, len(keys), len(seen), len(base.Trace.Frames))
		})
	}
}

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

type dcBoundary struct {
	Measured, Fallback *k.PredictionAssessment
	Observed           *a.ObservationPrediction
	Ranks              [][]k.NodeID
	Trace              *a.DCTrace
}

func TestDCOutcome(t *testing.T) {
	root, out, adapt := os.Getenv("UNCA_ARCHIVED_OUT"), os.Getenv("DC_OUT"), os.Getenv("DC_ADAPTED")
	if root == "" || out == "" || adapt == "" {
		t.Skip("needs adaptation and parent")
	}
	for _, fixture := range []string{"raw", "edge"} {
		for _, stage := range []string{"parent", "factual"} {
			t.Run(fixture+"-"+stage, func(t *testing.T) {
				cp := filepath.Join(root, fixture+"-calibration.json")
				r := l1Load(t, cp)
				rows, err := readEventSegment(filepath.Join(root, fixture+"-arm-0.wal"), r.LastSequence()+1)
				s1Check(t, err)
				cue := *rows[0].Event
				if stage == "factual" {
					cp = filepath.Join(adapt, fixture, "factual.json")
					cue.Timestamp = rows[len(rows)-1].Timestamp.Add(time.Second)
					cue.ID = "locked"
					cue.EpisodeID = "locked"
					cue.TrackContribution = ""
					if cue.SensorObservation != nil {
						v := *cue.SensorObservation
						v.SampleID = cue.ID
						v.SessionID = cue.ID
						v.Timestamp = cue.Timestamp
						v.TrackContribution = ""
						cue.SensorObservation = &v
					}
				}
				run := func(d *a.DCTrace) dcBoundary {
					z := l1Load(t, cp)
					z.activation.DCCT = d
					o := dcBoundary{Trace: d}
					if cue.SensorObservation != nil {
						res, err := z.ProcessSensorObservation(*cue.SensorObservation)
						s1Check(t, err)
						o.Ranks = append(o.Ranks, res.State.ActiveNodeIDs)
					} else {
						res, _, err := z.Process(cue)
						s1Check(t, err)
						o.Ranks = append(o.Ranks, dcRank(res))
					}
					o.Measured = z.activation.PredictionAssessment(cue.Timestamp, z.dynamicsEncoding)
					o.Observed = z.activation.SnapshotState().ObservationPrediction
					if o.Observed != nil {
						src := []k.NodeID{}
						for id := range o.Observed.Source {
							src = append(src, id)
						}
						slices.Sort(src)
						o.Fallback = z.brain.AssessObservedPrediction(src, nil, o.Observed.Prediction)
						if !reflect.DeepEqual(o.Measured, z.brain.AssessObservedPrediction(src, o.Observed.Patterns, o.Observed.Prediction)) {
							t.Fatal("nonidentical readout")
						}
					}
					for _, h := range []time.Duration{time.Second, 2 * time.Second} {
						res, _, err := z.ThinkAt(1, cue.Timestamp.Add(h))
						s1Check(t, err)
						o.Ranks = append(o.Ranks, dcRank(res.Result))
					}
					if !d.Complete || len(d.Frames) != 6 {
						t.Fatal("missing trace", d.Issues)
					}
					return o
				}
				baseline := run(a.NewDCTrace(cue.ID, false, nil))
				var all, notForwarded, transmissions []int
				source := map[k.NodeID]bool{}
				for _, q := range baseline.Trace.Events {
					p := q.Address
					if p.Phase == "prediction" {
						source[p.Edge.Source] = true
						transmissions = append(transmissions, p.K)
					}
				}
				for _, q := range baseline.Trace.Events {
					p := q.Address
					if p.Phase == "stimulus" && (q.Signed.V != 0 || q.Confidence.V != 0) {
						all = append(all, p.K)
						if !source[p.Edge.Target] {
							notForwarded = append(notForwarded, p.K)
						}
					}
				}
				groups := []a.DCGroup{}
				for _, l := range [][]int{all, notForwarded} {
					for m := a.DCAmplitude; m <= a.DCBoth; m++ {
						groups = append(groups, a.DCGroup{Members: l, Mode: m})
					}
				}
				d := a.NewDCTrace(cue.ID, true, groups)
				base := run(d)
				if !reflect.DeepEqual(baseline.Measured, base.Measured) || !reflect.DeepEqual(baseline.Ranks, base.Ranks) || !reflect.DeepEqual(baseline.Observed, base.Observed) {
					t.Fatal("tracing changed observed boundary")
				}
				f, err := os.Create(filepath.Join(out, fixture+"-"+stage+".jsonl"))
				s1Check(t, err)
				defer f.Close()
				enc := json.NewEncoder(f)
				s1Check(t, enc.Encode(map[string]any{"base": base, "all": all, "notForwarded": notForwarded, "transmissions": transmissions}))
				keys := []int{}
				for n := range d.Groups {
					keys = append(keys, n)
				}
				slices.Sort(keys)
				experiment := func(key int, g a.DCGroup, which string) {
					cut := a.NewDCTrace(cue.ID, false, nil)
					cut.Cuts = map[a.DCAddress]a.DCMode{}
					for _, j := range g.Members {
						cut.Cuts[d.Events[j-1].Address] = g.Mode
					}
					other := run(cut)
					for addr := range cut.Cuts {
						if addr.K > len(cut.Events) || cut.Events[addr.K-1].Address != addr {
							t.Fatal("unaligned intervention")
						}
					}
					s1Check(t, enc.Encode(map[string]any{"key": key, "group": g, "tier": which, "other": other}))
				}
				for _, key := range keys {
					tier := "one"
					if key < 0 {
						tier = "all-producers"
					}
					if key < -3 {
						tier = "no-outgoing"
					}
					experiment(key, d.Groups[key], tier)
				}
				for m := a.DCAmplitude; m <= a.DCBoth; m++ {
					experiment(0, a.DCGroup{Members: transmissions, Mode: m}, "prediction-input")
				}
				t.Logf("producers=%v no outgoing=%v prediction=%v cuts=%d", all, notForwarded, transmissions, len(keys)+3)
			})
		}
	}
}

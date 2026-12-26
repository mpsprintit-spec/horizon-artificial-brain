//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"fmt"
	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"
)

func dcObserve(t *testing.T, r *BrainRuntime, event Event, kind, feedback string, received []k.NodeID) []k.NodeID {
	t.Helper()
	if event.SensorObservation != nil {
		v := *event.SensorObservation
		v.TrackContribution = kind
		v.ObservedFeedbackTo = feedback
		v.ConsumedPopulation = received
		out, err := r.ProcessSensorObservation(v)
		s1Check(t, err)
		return out.GroundedRepresentations[0].Population
	}
	event.TrackContribution = kind
	event.ObservedFeedbackTo = feedback
	event.ConsumedPopulation = received
	_, _, err := r.Process(event)
	s1Check(t, err)
	return event.NeuralTrace.Stimulus[len(event.NeuralTrace.Stimulus)-1]
}

type dcTrial struct {
	Condition         string
	At                time.Time
	Input             Event
	Expected          []k.NodeID
	Assessment        *k.PredictionAssessment
	Correct           bool
	Rank, ThoughtRank []k.NodeID
	State, Thought    map[k.NodeID]float64
	Prediction        a.Prediction
	Trace             *a.DCTrace
}

func dcLocked(t *testing.T, file string, rows []LoggedEvent, terminals [2][]k.NodeID, arm string, delay time.Duration, variant int) dcTrial {
	t.Helper()
	r := l1Load(t, file)
	r.activation.DCCT = a.NewDCTrace("locked", false, nil)
	if arm == "ablated" {
		// Only erase links installed in the one experimental receipt. The
		// corresponding physical synapses were checked for empty histories pre-bind.
		receipts := r.activation.SnapshotState().CreditReceipts
		if len(receipts) != 1 {
			t.Fatal("no unique credit to ablate")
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
				t.Fatal("expected one new reference")
			}
			syn.Dynamic.Conductance = nil
		}
	}
	probe := *rows[0].Event
	probe.ID = "locked"
	probe.EpisodeID = "locked"
	probe.TrackContribution = ""
	probe.Timestamp = rows[len(rows)-1].Timestamp.Add(delay)
	out := dcTrial{Condition: arm, At: probe.Timestamp, Trace: r.activation.DCCT}
	terminal := 0
	if probe.SensorObservation != nil {
		v := *probe.SensorObservation
		v.SampleID = probe.ID
		v.SessionID = probe.EpisodeID
		v.Timestamp = probe.Timestamp
		v.TrackContribution = ""
		v.ChannelStates = slices.Clone(v.ChannelStates)
		if variant != 0 {
			clear(v.ChannelStates)
			ch := 0
			if variant >= 3 {
				ch = 6
			}
			level := .8
			if variant%2 == 0 {
				level = .4
			}
			v.ChannelStates[ch] = level
		}
		if v.ChannelStates[0] <= .5 {
			terminal = 1
		}
		probe.SensorObservation = &v
		z, err := r.ProcessSensorObservation(v)
		s1Check(t, err)
		out.State = z.State.Activations
		out.Rank = z.State.ActiveNodeIDs
	} else {
		probe.NeuralTrace = probe.NeuralTrace.Clone()
		if variant != 0 {
			beams := probe.NeuralTrace.Stimulus[0]
			var filtered []k.NodeID
			for i, x := range beams {
				if i >= 2 || variant&(1<<i) == 0 {
					filtered = append(filtered, x)
				}
			}
			probe.NeuralTrace.Stimulus[0] = filtered
			terminal = 1
		}
		z, _, err := r.Process(probe)
		s1Check(t, err)
		out.State = z.Activations
		out.Rank = dcRank(z)
	}
	out.Input = probe
	out.Prediction = r.activation.PredictionSnapshot()
	out.Assessment = r.activation.PredictionAssessment(probe.Timestamp, r.dynamicsEncoding)
	out.Expected = terminals[terminal]
	out.Correct = out.Assessment != nil && len(out.Expected) > 0 && handIDS(out.Assessment.NodeIDs, out.Expected)
	z, _, err := r.ThinkAt(1, probe.Timestamp.Add(time.Second))
	s1Check(t, err)
	out.Thought = z.Activations
	out.ThoughtRank = dcRank(z.Result)
	return out
}

func TestDCAdapt(t *testing.T) {
	root, out := os.Getenv("UNCA_ARCHIVED_OUT"), os.Getenv("DC_OUT")
	if root == "" || out == "" {
		t.Skip("requires archived inputs")
	}
	for _, fixture := range []string{"raw", "edge"} {
		t.Run(fixture, func(t *testing.T) {
			dir := filepath.Join(out, fixture)
			s1Check(t, os.MkdirAll(dir, 0700))
			cp := filepath.Join(root, fixture+"-calibration.json")
			r := l1Load(t, cp)
			var arms [2][]LoggedEvent
			for arm := range arms {
				var err error
				arms[arm], err = readEventSegment(filepath.Join(root, fmt.Sprintf("%s-arm-%d.wal", fixture, arm)), r.LastSequence()+1)
				s1Check(t, err)
			}
			rows := arms[0]
			event := *rows[0].Event
			id := event.ID
			if !reflect.DeepEqual(rows[:len(rows)-1], arms[1][:len(rows)-1]) {
				t.Fatal("nonidentical antecedents")
			}
			// Check the receiver and support from a detached, unmodified observation.
			scout := dcProbe(t, fixture, rows, a.NewDCTrace(id, false, nil), nil)
			var consumers []k.NodeID
			for _, p := range scout.Trace.Events {
				if p.Address.Phase == "prediction" && p.Address.Step == scout.Trace.Frames[0].Step+1 && (p.Signed.V != 0 || p.Confidence.V != 0) {
					consumers = append(consumers, p.Address.Edge.Target)
				}
			}
			slices.Sort(consumers)
			consumers = slices.Compact(consumers)
			dcObserve(t, r, event, a.DCUse, "", nil)
			state := r.activation.SnapshotState()
			p := state.Pending[id]
			if p.Witness == nil || !slices.Equal(p.Output, consumers) {
				t.Fatalf("no matching internal use: %+v", r.activation.DCReport())
			}
			if r.activation.ConfirmedConsumption(id, nil) || r.activation.ConfirmedConsumption(id, append(slices.Clone(consumers), 1)) {
				t.Fatal("wrong receipt admitted")
			}
			for _, edge := range p.Group.Edges {
				if r.brain.ConductedSynapse(edge).Dynamic.Conductance != nil {
					t.Fatal("preexisting conductance on test edge")
				}
			}
			wrong := k.ConductedEdge{}
			for _, pulse := range scout.Trace.Events {
				x := pulse.Address
				if x.Phase != "stimulus" {
					break
				}
				used := false
				for _, o := range p.Witness.Origins {
					if o.Event.Edge == x.Edge {
						used = true
					}
				}
				if !used && pulse.Signed.V != 0 {
					wrong = x.Edge
					wrong.Lag = p.Witness.ProducerEnd - x.Step
					break
				}
			}
			if wrong.Source == 0 {
				t.Fatal("no disconnected control for this endpoint")
			}
			if fixture == "edge" {
				found := false
				for _, origin := range p.Witness.Origins {
					q := origin.Event
					if q.Edge.Source == 611 && q.Edge.Target == 614 && q.Step == 2 && q.K == 8 {
						found = true
					}
				}
				if !found {
					t.Fatal("lost terminal pulse ID")
				}
			}
			pending := filepath.Join(dir, "pending.json")
			s1Check(t, r.Checkpoint(pending))
			proof := l1Load(t, pending).activation.SnapshotState()
			if !reflect.DeepEqual(proof.Pending, state.Pending) {
				t.Fatal("pending checkpoint diverged")
			}
			proof.Pending[id].Witness.Origins[0].Event.Step++
			if proof.ValidateDC(map[string]uint64{id: 1}) == nil {
				t.Fatal("tampered time accepted")
			}
			raw, err := json.Marshal(p)
			s1Check(t, err)
			t.Logf("pending bytes=%d origins=%d negative=%v status=%+v", len(raw), len(p.Group.Edges), wrong, r.activation.DCReport())
			var terminals [2][]k.NodeID
			for _, condition := range []string{"factual", "swapped", "unbound", "unbound-swapped", "none", "wrong", "wrong-swapped"} {
				rr := l1Load(t, pending)
				for _, w := range rows[1 : len(rows)-1] {
					dcObserve(t, rr, *w.Event, "", "", nil)
				}
				if !reflect.DeepEqual(rr.activation.SnapshotState().Pending[id], p) {
					t.Fatal("pending event displaced")
				}
				n := 0
				if condition == "swapped" || condition == "unbound-swapped" || condition == "wrong-swapped" {
					n = 1
				}
				f := *arms[n][len(rows)-1].Event
				feedback := id
				if condition != "factual" && condition != "swapped" {
					control := rr.activation.SnapshotState()
					delete(control.Pending, id)
					control.CaptureStatus = nil
					feedback = ""
					if condition == "wrong" || condition == "wrong-swapped" {
						// Only the negative control is manually reassigned. Never invent a witness.
						q := p
						q.Witness = nil
						q.Group.Edges = []k.ConductedEdge{wrong}
						control.Pending = map[string]a.PendingContribution{id: q}
						feedback = id
					}
					rr.activation.RestoreState(control)
				}
				if condition != "none" {
					var received []k.NodeID
					if feedback != "" {
						received = consumers
					}
					measured := dcObserve(t, rr, f, "", feedback, received)
					if terminals[n] == nil {
						terminals[n] = slices.Clone(measured)
					} else if !handIDS(measured, terminals[n]) {
						t.Fatal("measurement projection drift")
					}
				}
				after := rr.activation.SnapshotState()
				if len(after.Pending) != 0 {
					t.Fatal("unclosed episode")
				}
				if condition == "factual" || condition == "swapped" {
					if after.CaptureStatus == nil || after.CaptureStatus.State != "bound" || len(after.CreditReceipts) != 1 {
						t.Fatal("missing credit receipt")
					}
					receipt := after.CreditReceipts[0]
					if receipt.Producer != id || receipt.Feedback != f.ID || !reflect.DeepEqual(receipt.Pending, p) || !handIDS(receipt.Consequence.Stimulus[0], terminals[n]) {
						t.Fatal("wrong consequence address")
					}
					for _, edge := range p.Group.Edges {
						h := rr.brain.ConductedSynapse(edge).Dynamic.Conductance
						if h == nil || len(h.Refs) != 1 {
							t.Fatal("missing reference", edge)
						}
					}
				}
				file := filepath.Join(dir, condition+".json")
				s1Check(t, rr.Checkpoint(file))
				restored := l1Load(t, file).activation.SnapshotState()
				if !reflect.DeepEqual(restored.CreditReceipts, after.CreditReceipts) {
					t.Fatal("bound checkpoint mismatch")
				}
				t.Logf("arm=%s receipts=%d", condition, len(after.CreditReceipts))
			}
			if handIDS(terminals[0], terminals[1]) {
				t.Fatal("indistinguishable sensor terminals")
			}
			dst, err := os.Create(filepath.Join(dir, "trials.jsonl"))
			s1Check(t, err)
			defer dst.Close()
			enc := json.NewEncoder(dst)
			for _, condition := range []string{"factual", "swapped", "unbound", "unbound-swapped", "none", "wrong", "wrong-swapped", "ablated", "ablated-swapped"} {
				arm := condition
				source := condition
				if condition == "ablated" {
					source = "factual"
				}
				if condition == "ablated-swapped" {
					source = "swapped"
					arm = "ablated"
				}
				path := filepath.Join(dir, source+".json")
				for _, delay := range []time.Duration{time.Second, 8 * time.Hour, 24 * time.Hour} {
					last := 0
					if delay == time.Second {
						last = 3
						if fixture == "raw" {
							last = 4
						}
					}
					for j := 0; j <= last; j++ {
						trial := dcLocked(t, path, rows, terminals, arm, delay, j)
						s1Check(t, enc.Encode(map[string]any{"arm": condition, "variant": j, "seconds": delay.Seconds(), "trial": trial}))
					}
				}
				t.Logf("locked %s", condition)
			}
		})
	}
}

package activation

import (
	"errors"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"slices"
	"time"
)

// DCUse is the opt-in endpoint consisting of synaptic inputs to the first
// prediction advance. Persistence at a node alone is not a new transmission.
const DCUse = "dcct-use"
const dcAddressLimit = 1024

type DCDelta struct {
	Consumer           DCAddress
	Signed, Confidence float64
}
type DCOrigin struct {
	Event              DCAddress
	Signed, Confidence float64
	Uses               []DCDelta
}

var Collective bool

type Coalition struct {
	Members  []int
	Consumer DCAddress
	Delta    [2]float64
}
type DCWitness struct {
	Joint       []Coalition `json:",omitempty"`
	ProducerEnd int
	Origins     []DCOrigin
}
type DCReceipt struct {
	Producer, Feedback string
	At                 time.Time
	Pending            PendingContribution
	Consequence        *k.ObservationTrace
}
type DCExpiry struct {
	Episode       string
	At, ClearedAt time.Time
	OriginCount   int
}
type DCStatus struct {
	Episode, State            string
	Steps, Transmissions      int
	Issues                    []string
	AssessedPopulations       int `json:",omitempty"`
	AssessmentSelectionGroups int `json:",omitempty"`
}

func (w *DCWitness) clone() *DCWitness {
	if w == nil {
		return nil
	}
	out := &DCWitness{ProducerEnd: w.ProducerEnd, Origins: slices.Clone(w.Origins)}
	out.Joint = slices.Clone(w.Joint)
	for i := range out.Joint {
		out.Joint[i].Members = slices.Clone(out.Joint[i].Members)
	}
	for i := range out.Origins {
		out.Origins[i].Uses = slices.Clone(w.Origins[i].Uses)
	}
	return out
}
func cloneCredit(p PendingContribution) PendingContribution {
	p.Cue = p.Cue.Clone()
	p.Output = slices.Clone(p.Output)
	p.Group.Edges = slices.Clone(p.Group.Edges)
	p.Group.Patterns = slices.Clone(p.Group.Patterns)
	p.Witness = p.Witness.clone()
	return p
}
func cloneReceipts(in []DCReceipt) []DCReceipt {
	out := slices.Clone(in)
	for i := range out {
		out[i].Pending = cloneCredit(out[i].Pending)
		out[i].Consequence = out[i].Consequence.Clone()
	}
	return out
}
func (d *DCTrace) forwardCredit(req Request, cue *k.ObservationTrace) (PendingContribution, DCStatus) {
	pending := PendingContribution{At: req.Now, Cue: cue.Clone()}
	status := DCStatus{Episode: req.ContributionID, State: "incomplete", Steps: d.Steps, Transmissions: d.Count, Issues: slices.Clone(d.Issues)}
	if d.Assessment != nil {
		status.AssessedPopulations = len(d.Assessment.Read.Alternatives)
		status.AssessmentSelectionGroups = len(d.Assessment.Selections)
	}
	if !d.Complete || len(d.Frames) == 0 || !d.Estimate || d.Episode != req.ContributionID {
		return pending, status
	}
	end := d.Frames[0].Step
	// Sparse endpoint restriction: scan only nonzero propagated differences.
	used := map[int][]DCDelta{}
	receivers := map[k.NodeID]bool{}
	for _, p := range d.Events {
		if p.Address.Phase != "prediction" || p.Address.Step != end+1 {
			continue
		}
		if p.Signed.V != 0 || p.Confidence.V != 0 {
			receivers[p.Address.Edge.Target] = true
		}
		add := func(key int) {
			g := d.Groups[key]
			if key <= 0 || g.Mode != DCBoth || len(g.Members) != 1 {
				return
			}
			n := g.Members[0]
			if n <= 0 || n > len(d.Events) || d.Events[n-1].Address.Phase != "stimulus" {
				return
			}
			used[n] = append(used[n], DCDelta{p.Address, p.Signed.D[key], p.Confidence.D[key]})
		}
		for key := range p.Signed.D {
			add(key)
		}
		for key := range p.Confidence.D {
			if _, exists := p.Signed.D[key]; !exists {
				add(key)
			}
		}
	}
	var joint []Coalition
	// One contrast per coalition/consumer, restricted to channels with no singleton effect.
	if uses, ok := d.JointPrediction(); ok {
		for _, u := range uses {
			g := d.Groups[u.Key]
			if g.Mode != DCBoth {
				continue
			}
			delta := u.Joint
			for i, b := range u.Individual {
				if b {
					delta[i] = 0
				}
			}
			if delta == [2]float64{} {
				continue
			}
			joint = append(joint, Coalition{slices.Clone(g.Members), u.Consumer, delta})
			for _, n := range g.Members {
				if _, ok := used[n]; !ok {
					used[n] = nil
				}
			}
		}
	}
	if len(used) == 0 {
		status.State = "no individual forward effect"
		return pending, status
	}
	if len(used) > dcAddressLimit {
		status.Issues = append(status.Issues, "address limit")
		return pending, status
	}
	w := &DCWitness{ProducerEnd: end, Joint: joint}
	for _, p := range d.Events {
		if p.Address.Phase != "stimulus" {
			break
		}
		if p.Address.Slot != 0 {
			status.Issues = append(status.Issues, "ambiguous parallel address")
			return PendingContribution{}, status
		}
		if _, ok := used[p.Address.K]; !ok {
			continue
		}
		edge := p.Address.Edge
		edge.Lag = end - p.Address.Step
		pending.Group.Edges = append(pending.Group.Edges, edge)
		w.Origins = append(w.Origins, DCOrigin{p.Address, p.Signed.V, p.Confidence.V, used[p.Address.K]})
	}
	for id := range receivers {
		pending.Output = append(pending.Output, id)
	}
	slices.Sort(pending.Output)
	if len(pending.Output) == 0 {
		status.Issues = append(status.Issues, "no transmitted receiver population")
		return PendingContribution{}, status
	}
	pending.Witness = w
	if err := pending.validateDC(req.ContributionID); err != nil {
		status.Issues = append(status.Issues, err.Error())
		return PendingContribution{}, status
	}
	status.State = "pending"
	return pending, status
}
func (p PendingContribution) validateDC(id string) error {
	w := p.Witness
	if w == nil {
		return nil
	}
	if id == "" || p.At.IsZero() || p.Cue == nil || p.Cue.Validate(nil) != nil || len(p.Output) == 0 || !slices.IsSorted(p.Output) || len(p.Group.Patterns) > 0 || w.ProducerEnd < 0 || w.ProducerEnd >= 63 || len(w.Origins) == 0 || len(w.Origins) > dcAddressLimit || len(w.Origins) != len(p.Group.Edges) {
		return errors.New("invalid DCCT witness")
	}
	linked := map[int]bool{}
	byID := map[int]DCAddress{}
	for _, o := range w.Origins {
		byID[o.Event.K] = o.Event
	}
	seenJoint := map[string]bool{}
	for _, j := range w.Joint {
		b := j.Consumer
		key := k.NativeDigest([]any{j.Members, b})
		if seenJoint[key] {
			return errors.New("duplicate joint contrast")
		}
		seenJoint[key] = true
		if len(j.Members) < 2 || b.Episode != id || !b.At.Equal(p.At) || b.Phase != "prediction" || b.Step != w.ProducerEnd+1 || b.Slot != 0 || b.K > maxRecordedPulses || b.Edge.Source <= 0 || b.Edge.Target <= 0 || j.Delta == [2]float64{} || !validChannel(j.Delta[0], j.Delta[1]) {
			return errors.New("invalid joint consumer")
		}
		last := 0
		for _, m := range j.Members {
			a, ok := byID[m]
			if !ok || m <= last || m >= b.K || a.Edge.Target != byID[j.Members[0]].Edge.Target {
				return errors.New("invalid joint membership")
			}
			last = m
			linked[m] = true
		}
	}
	prev, prevStep := 0, -1
	for i, o := range w.Origins {
		a := o.Event
		edge := a.Edge
		edge.Lag = w.ProducerEnd - a.Step
		if a.Episode != id || !a.At.Equal(p.At) || a.Step < 0 || a.Step < prevStep || a.Step > w.ProducerEnd || a.K <= prev || a.K > maxRecordedPulses || a.Slot != 0 || a.Phase != "stimulus" || a.Edge.Lag != 0 || edge != p.Group.Edges[i] || (len(o.Uses) == 0 && !linked[a.K]) || !validChannel(o.Signed, o.Confidence) {
			return errors.New("invalid DCCT producer")
		}
		prev, prevStep = a.K, a.Step
		last := a.K
		for _, u := range o.Uses {
			b := u.Consumer
			if b.Episode != id || !b.At.Equal(p.At) || b.Phase != "prediction" || b.Step != w.ProducerEnd+1 || b.K <= last || b.K > maxRecordedPulses || b.Slot != 0 || b.Edge.Source <= 0 || b.Edge.Target <= 0 || !validChannel(u.Signed, u.Confidence) {
				return errors.New("invalid DCCT receiver")
			}
			last = b.K
		}
	}
	return nil
}
func validChannel(x, y float64) bool {
	return (x != 0 || y != 0) && !math.IsNaN(x) && !math.IsNaN(y) && !math.IsInf(x, 0) && !math.IsInf(y, 0)
}

func (s StateSnapshot) ValidateDC(processed map[string]uint64) error {
	for id, p := range s.Pending {
		if err := p.validateDC(id); err != nil {
			return err
		}
	}
	seen := map[string]bool{}
	for _, c := range s.CreditReceipts {
		if c.Pending.Witness == nil || c.Consequence == nil || len(c.Consequence.Stimulus) == 0 || c.Consequence.Validate(nil) != nil || seen[c.Producer] || processed[c.Producer] == 0 || processed[c.Feedback] <= processed[c.Producer] || !c.At.After(c.Pending.At) || c.At.Sub(c.Pending.At) > creditWindow {
			return errors.New("invalid DCCT receipt")
		}
		if _, stillOpen := s.Pending[c.Producer]; stillOpen {
			return errors.New("DCCT episode already bound")
		}
		if err := c.Pending.validateDC(c.Producer); err != nil {
			return err
		}
		seen[c.Producer] = true
	}
	return nil
}
func (e *Engine) DCReport() DCStatus {
	e.mu.RLock()
	defer e.mu.RUnlock()
	s := e.dcStatus
	s.Issues = slices.Clone(s.Issues)
	return s
}

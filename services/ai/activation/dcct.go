// Experimental observer. Attach to a single serialized experimental Engine before use.
package activation

import (
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"slices"
	"time"
)

type DCMode uint8

const (
	DCAmplitude  DCMode = 1
	DCConfidence DCMode = 2
	DCBoth       DCMode = 3
)

// K is episode-global. Step never resets at the activation/prediction boundary.
// Slot disambiguates parallel synapses with identical structural attributes.
type DCAddress struct {
	Episode string
	At      time.Time
	Step, K int
	Slot    int
	Phase   string
	Edge    k.ConductedEdge
}
type DCPulse struct {
	Address              DCAddress
	Gain, ConfidenceGain float64
	Signed, Confidence   DCValue
}
type DCValue struct {
	V float64
	D map[int]float64 `json:",omitempty"`
}
type DCVector map[k.NodeID]DCValue
type DCField struct{ A, C DCVector }
type DCFrame struct {
	Name  string
	Step  int
	Field DCField
}
type DCGroup struct {
	Members []int
	Mode    DCMode
}
type DCTrace struct {
	Episode, Phase string
	Steps, Count   int
	Complete       bool
	Issues         []string
	Estimate       bool
	// A key indexes a channel or requested joint sensitivity, not a semantic label.
	Groups map[int]DCGroup
	Events []DCPulse
	Frames []DCFrame
	// Diagnostic intervention on the complete ordered/recurrent pattern channel in preview only.
	PreviewPatternInput *k.ObservationTrace     `json:"-"`
	CPSControl          *CPSControl             `json:",omitempty"`
	CPS                 *CPSAudit               `json:",omitempty"`
	PreviewCredit       map[k.PatternID]float64 `json:",omitempty"`
	Assessment          *DCAssessment           `json:",omitempty"`
	OmitLearnedChannels bool                    `json:"-"`
	Cuts                map[DCAddress]DCMode    `json:"-"`
	work, retained      DCField
	keys                map[int][]int
	phaseOrigins        bool
	convergence         map[dcTarget][3]int
	nextGroup           int
}

func NewDCTrace(episode string, estimate bool, joint []DCGroup) *DCTrace {
	d := &DCTrace{Episode: episode, Complete: true, Estimate: estimate, Groups: map[int]DCGroup{}, keys: map[int][]int{}}
	for i, g := range joint {
		key := -1 - i
		d.Groups[key] = g
		for _, n := range g.Members {
			d.keys[n] = append(d.keys[n], key)
		}
	}
	return d
}
func (d *DCTrace) issue(s string) {
	if !slices.Contains(d.Issues, s) {
		d.Issues = append(d.Issues, s)
	}
}
func (d *DCTrace) fail(s string)    { d.Complete = false; d.issue(s) }
func singleton(n int, m DCMode) int { return (n-1)*3 + int(m) }
func (d *DCTrace) phase(s string, seed bool) {
	if d != nil {
		d.Phase = s
		d.phaseOrigins = seed
	}
}
func dcConstant(x float64) DCValue { return DCValue{V: x} }
func (v *DCValue) put(key int, delta float64) {
	if delta != 0 {
		if v.D == nil {
			v.D = map[int]float64{}
		}
		v.D[key] = delta
	}
}
func dcMap(a DCValue, fn func(float64) float64) DCValue {
	v := dcConstant(fn(a.V))
	for key, delta := range a.D {
		v.put(key, v.V-fn(a.V-delta))
	}
	return v
}
func dcScale(a DCValue, f float64) DCValue {
	v := dcConstant(a.V * f)
	for key, x := range a.D {
		v.put(key, x*f)
	}
	return v
}
func dcAdd(a, b DCValue) DCValue {
	v := dcConstant(a.V + b.V)
	for key, x := range a.D {
		v.put(key, x+b.D[key])
	}
	for key, x := range b.D {
		if _, ok := a.D[key]; !ok {
			v.put(key, x)
		}
	}
	return v
}
func dcMax(a, b DCValue) DCValue {
	v := dcConstant(max(a.V, b.V))
	for key, x := range a.D {
		v.put(key, v.V-max(a.V-x, b.V-b.D[key]))
	}
	for key, x := range b.D {
		if _, ok := a.D[key]; !ok {
			v.put(key, v.V-max(a.V, b.V-x))
		}
	}
	return v
}
func dcField() DCField { return DCField{DCVector{}, DCVector{}} }
func dcRead(v DCVector, id k.NodeID, actual float64) DCValue {
	x := v[id]
	x.V = actual
	return x
}
func (d *DCTrace) start() {
	if d != nil {
		d.work = dcField()
		d.phase("stimulus", true)
	}
}
func (d *DCTrace) inject(id k.NodeID, a, c, prior float64) {
	if d == nil {
		return
	}
	d.work.A[id] = dcMax(dcRead(d.work.A, id, a), dcConstant(1))
	d.work.C[id] = dcMax(dcRead(d.work.C, id, c), dcConstant(prior))
}
func (d *DCTrace) normalize(a, c map[k.NodeID]float64) {
	if d == nil {
		return
	}
	v := dcField()
	for id, x := range a {
		v.A[id] = dcMap(dcRead(d.work.A, id, x), squash)
	}
	for id, x := range c {
		v.C[id] = dcMap(dcRead(d.work.C, id, x), squash)
	}
	if c == nil {
		v.C = d.work.C
	}
	// A legacy floor can exist only in a counterfactual. Keep that
	// coordinate available to the following pattern channels and assessment.
	for _, field := range [][2]DCVector{{d.work.A, v.A}, {d.work.C, v.C}} {
		for id, old := range field[0] {
			if _, present := field[1][id]; !present && len(old.D) > 0 {
				old.V = 0
				field[1][id] = dcMap(old, squash)
			}
		}
	}
	d.work = v
}
func (d *DCTrace) retain() {
	if d != nil {
		d.retained = d.work
	}
}
func (d *DCTrace) resume() {
	if d != nil {
		d.work = d.retained
		d.phase("thought", false)
	}
}
func (d *DCTrace) frame(name string, a, c map[k.NodeID]float64) {
	if d == nil || !d.Complete {
		return
	}
	v := dcField()
	for id, x := range a {
		v.A[id] = dcRead(d.work.A, id, x)
	}
	for id, x := range c {
		v.C[id] = dcRead(d.work.C, id, x)
	}
	d.Frames = append(d.Frames, DCFrame{name, d.Steps - 1, v})
}

type dcStep struct {
	d     *DCTrace
	now   time.Time
	next  DCField
	slots map[k.ConductedEdge]int
}

func (d *DCTrace) beginStep(now time.Time, resting map[k.NodeID]float64) *dcStep {
	if d == nil {
		return nil
	}
	d.Steps++
	if d.Steps > 64 {
		d.fail("step limit")
		return nil
	}
	if !d.Complete {
		return nil
	}
	s := &dcStep{d, now, dcField(), map[k.ConductedEdge]int{}}
	for id, x := range resting {
		s.next.A[id] = dcConstant(x)
	}
	return s
}
func (s *dcStep) carry(id k.NodeID, level, conf, carry float64) {
	if s == nil {
		return
	}
	s.next.A[id] = dcAdd(s.next.A[id], dcScale(dcRead(s.d.work.A, id, level), carry))
	s.next.C[id] = dcMax(s.next.C[id], dcRead(s.d.work.C, id, conf))
}
func (s *dcStep) pulse(edge k.ConductedEdge, level, conf, p, c, scale, cs, inhibition float64) (float64, float64) {
	if s == nil {
		return p, c
	}
	d := s.d
	if !d.Complete {
		return p, c
	}
	if d.Count >= maxRecordedPulses {
		d.fail("pulse limit")
		return p, c
	}
	d.Count++
	slot := s.slots[edge]
	s.slots[edge]++
	addr := DCAddress{d.Episode, s.now, d.Steps - 1, d.Count, slot, d.Phase, edge}
	// The oracle alters physical channels here. It never reads estimated sensitivities.
	cut := d.Cuts[addr]
	if cut&DCAmplitude != 0 {
		p = 0
	}
	if cut&DCConfidence != 0 {
		c = 0
	}
	signed := 1.
	if edge.Inhibitory {
		signed = -inhibition
	}
	av := dcScale(dcRead(d.work.A, edge.Source, level), scale*signed)
	av.V = p * signed
	cv := dcScale(dcRead(d.work.C, edge.Source, conf), cs)
	cv.V = c
	if d.Estimate && d.phaseOrigins && (p != 0 || c != 0) {
		if d.convergence != nil {
			d.joinReceiver(addr)
		}
		for m := DCAmplitude; m <= DCBoth; m++ {
			key := singleton(addr.K, m)
			d.Groups[key] = DCGroup{[]int{addr.K}, m}
			if m&DCAmplitude != 0 {
				av.put(key, av.V)
			}
			if m&DCConfidence != 0 {
				cv.put(key, cv.V)
			}
		}
		for _, key := range d.keys[addr.K] {
			m := d.Groups[key].Mode
			if m&DCAmplitude != 0 {
				delete(av.D, key)
				av.put(key, av.V)
			}
			if m&DCConfidence != 0 {
				delete(cv.D, key)
				cv.put(key, cv.V)
			}
		}
	}
	d.Events = append(d.Events, DCPulse{addr, scale * signed, cs, av, cv})
	s.next.A[edge.Target] = dcAdd(s.next.A[edge.Target], av)
	s.next.C[edge.Target] = dcMax(s.next.C[edge.Target], cv)
	return p, c
}
func (s *dcStep) end(a, c map[k.NodeID]float64) {
	if s == nil || !s.d.Complete {
		return
	}
	s.d.work = s.next
	s.d.normalize(a, c)
}

// Legacy pattern eligibility reads activation. Carry the same threshold
// through its sparse counterfactuals before applying the pattern's floor.
func (d *DCTrace) legacyGate(id k.NodeID, level, threshold float64) DCValue {
	test := func(x float64) float64 {
		if x > threshold {
			return 1
		}
		return 0
	}
	if d == nil {
		return dcConstant(test(level))
	}
	return dcMap(dcRead(d.retained.A, id, level), test)
}
func (d *DCTrace) floor(id k.NodeID, strength DCValue) {
	if d == nil {
		return
	}
	d.work.A[id] = dcMax(d.work.A[id], strength)
	d.work.C[id] = dcMax(d.work.C[id], strength)
}
func (d *DCTrace) channel(id k.NodeID, support, strength float64) {
	if d == nil {
		return
	}
	d.work.A[id] = dcAdd(dcScale(d.work.A[id], support), dcConstant(strength))
	d.work.C[id] = dcMax(dcScale(d.work.C[id], support), dcConstant(strength))
}
func (d *DCTrace) modulate(id k.NodeID, gain float64) {
	if d == nil {
		return
	}
	d.work.A[id] = dcScale(dcMap(d.work.A[id], clamp01), gain)
	d.work.C[id] = dcScale(dcMap(d.work.C[id], clamp01), gain)
}

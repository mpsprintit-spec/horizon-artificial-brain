package activation

import (
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"maps"
	"time"
)

// A control changes one computation in a serialized diagnostic replay.
type CPSControl struct{ EmptyRecurrent, IgnoreDataMatch, SkipModulation, EmptyReadCredit bool }
type CPSInformation struct {
	Episode, Stream           string
	At                        time.Time
	FrameIndex, InjectionStep int
	Members                   []k.NodeID
}
type CPSCase struct {
	Drop       []int
	Vector     k.CPSVector
	Pre        map[k.PatternID]float64
	Channels   k.OrderedPatternPrediction
	Prediction map[k.NodeID]float64
	Read       *k.PredictionAssessment
}
type CPSAudit struct {
	Cases                       []CPSCase
	Inputs                      []CPSInformation
	PatternInput                *k.ObservationTrace
	Rows                        k.CPSCache
	NoMod, NoChannels, NoCredit *k.PredictionAssessment
	Without                     map[k.PatternID]*k.PredictionAssessment
}

func (e *Engine) cps(a *CPSAudit, in *k.ObservationTrace, h []k.ContextSample, at time.Time, x, y map[k.NodeID]float64) {
	p := e.Memory.Patterns
	rows := p.CPSPrepare(in, h, at)
	a.PatternInput = in.Clone()
	a.Rows = rows
	// Detached channel evaluation shares the actual pre-channel projection.
	shadow := &Engine{Memory: e.Memory}
	read := func(c map[k.PatternID]float64, z map[k.NodeID]float64) *k.PredictionAssessment {
		return e.Memory.AssessObservedPrediction(in.Stimulus[len(in.Stimulus)-1], c, z)
	}
	for i := range a.Cases {
		u := &a.Cases[i]
		t := in.Clone()
		for j := len(u.Drop) - 1; j >= 0; j-- {
			n := u.Drop[j]
			t.Data = append(t.Data[:n], t.Data[n+1:]...)
		}
		u.Vector = k.CPSVector{}
		ch := rows.Resolve(t.Data, u.Vector)
		u.Pre = maps.Clone(ch.Credit)
		if i == 0 {
			z, _ := shadow.applyPatternChannels(x, y, ch)
			a.NoMod = read(ch.Credit, z)
		}
		p.ModulatePatterns(&ch, t)
		u.Channels = ch
		z, _ := shadow.applyPatternChannels(x, y, ch)
		u.Prediction = z
		u.Read = read(ch.Credit, z)
		if i == 0 {
			a.NoChannels = read(ch.Credit, x)
			a.NoCredit = read(nil, z)
			a.Without = map[k.PatternID]*k.PredictionAssessment{}
			for id := range ch.Credit {
				c := maps.Clone(ch.Credit)
				delete(c, id)
				a.Without[id] = read(c, z)
			}
		}
	}
}

// Read dependencies are recorded separately from causal differences.
func (d *DCTrace) info(stream string, index, step int, frame []k.NodeID, at time.Time) {
	if d == nil || d.CPS == nil {
		return
	}
	d.CPS.Inputs = append(d.CPS.Inputs, CPSInformation{d.Episode, stream, at, index, step, append([]k.NodeID(nil), frame...)})
}

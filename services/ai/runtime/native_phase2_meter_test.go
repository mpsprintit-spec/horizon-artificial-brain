//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

var phase2MeterAt = phase2CoupledAt.Add(3 * time.Minute)

type phase2MeterHeatContrast struct {
	ID         string
	Inputs     [2]heatCase
	Outputs    [2]heatAnswer
	Difference float64
	Correct    bool
}

func phase2MeterHeat(t *testing.T, r *BrainRuntime, d heatDesign, cases []heatCase, varyingMagnitude bool, at time.Time) ([]phase2MeterHeatContrast, int) {
	t.Helper()
	count := 0
	answers := make([]phase2MeterHeatContrast, 0, len(cases))
	for _, c := range cases {
		a := phase2MeterHeatContrast{ID: c.ID, Difference: -1}
		for j, m := range d.MeterChallenge {
			x := c
			x.Meter = m
			if varyingMagnitude {
				x.Meter = math.Copysign(c.Meter, m)
			}
			a.Inputs[j] = x
			a.Outputs[j] = heatProbe(t, r, d, x, at, 1)
		}
		if len(a.Outputs[0].Predicted) != 0 && len(a.Outputs[1].Predicted) != 0 {
			a.Difference = heatMaxDistance(a.Outputs[0].Predicted[0], a.Outputs[1].Predicted[0])
			a.Correct = a.Outputs[0].Correct && a.Outputs[1].Correct && a.Difference <= d.NuisanceTolerance
		}
		if a.Correct {
			count++
		}
		answers = append(answers, a)
	}
	return answers, count
}

func phase2Perturb(v float64) float64 {
	if v > 0 {
		return v - .16
	}
	return v + .16
}

func TestHorizonPhase2Meter(t *testing.T) {
	p, d := phase2Setup(t)
	base := phase2Capability(t)
	var hd heatDesign
	var history, train, blind []heatCase
	var fluid []phase2FluidRow
	s1Read(t, filepath.Join(p.thermal, "design.json"), &hd)
	s1Read(t, filepath.Join(p.thermal, "held.json"), &history)
	s1Read(t, filepath.Join(p.protocol, "meter-training.json"), &train)
	s1Read(t, filepath.Join(p.protocol, "meter-held.json"), &blind)
	fl := p.protocol
	if path, ok := os.LookupEnv("HORIZON_PHASE2_FLUID_PROTOCOL"); ok {
		fl = path
	}
	s1Read(t, filepath.Join(fl, "fluid-held.json"), &fluid)
	summary := map[string]any{}
	for _, arm := range []string{"before", "trained"} {
		r := l1Load(t, base)
		at := phase2MeterAt
		if arm == "trained" {
			wal, err := OpenEventLog(filepath.Join(p.out, "meter-training.wal"))
			s1Check(t, err)
			t.Cleanup(func() { s1Check(t, wal.Close()) })
			r.SetEventLog(wal)
			data := make([]NumericalTransition, len(train))
			fit := make([]bool, len(train))
			for i, row := range train {
				data[i] = heatMeasurement(hd, row, i)
				data[i].EpisodeID = row.ID
				data[i].Before.At = at.Add(time.Duration(i) * 100 * time.Millisecond)
				data[i].After.At = data[i].Before.At.Add(time.Duration(hd.domain().StepNS))
				fit[i] = row.Role == "fit"
			}
			deadline := data[len(data)-1].After.At
			var receipts []CompositionLearningReceipt
			lessonPrecision := hd.Tolerance
			if d.MeterLessonPrecision > 0 {
				lessonPrecision = d.MeterLessonPrecision
			}
			for j := 0; j < 2; j++ {
				batch := NumericalTransitionLesson{ID: "heat-independent-meter", Domain: hd.domain(), Output: j, RequiredPrecision: &lessonPrecision}
				for i, row := range data {
					if fit[i] {
						batch.Fit = append(batch.Fit, row)
					} else {
						batch.Check = append(batch.Check, row)
					}
				}
				receipts = append(receipts, phase2TrainNative(t, r, batch, deadline))
			}
			s1Write(t, filepath.Join(p.out, "meter-learning.json"), receipts)
			s1Write(t, filepath.Join(p.out, "meter-transitions.json"), data)
			r.SetEventLog(nil)
			heatCheckpoint(t, r, filepath.Join(p.out, "meter-trained.json"), deadline)
			at = deadline.Add(time.Second)
		}
		oldRows, old := phase2MeterHeat(t, r, hd, history, false, at)
		newRows, fresh := phase2MeterHeat(t, r, hd, blind, true, at)
		s1Write(t, filepath.Join(p.out, "meter-thermal-"+arm+"-historical.json"), oldRows)
		s1Write(t, filepath.Join(p.out, "meter-thermal-"+arm+"-held.json"), newRows)
		thermal := phase2HeatPanel(t, p, "meter-"+arm, r, at)
		hydraulic := 0
		fluResponse := [4]int{}
		heatResponse := [2]int{}
		var comparisons []map[string]any
		for _, row := range fluid {
			a, b := row, row
			a.Meter, b.Meter = d.MeterPair[0], d.MeterPair[1]
			x, y := phase2FluidProbe(t, r, d, a, at, 1), phase2FluidProbe(t, r, d, b, at, 1)
			diff := -1.0
			if len(x.Predicted) > 0 && len(y.Predicted) > 0 {
				diff = heatMaxDistance(x.Predicted[0], y.Predicted[0])
			}
			ok := x.Correct && y.Correct && diff >= 0 && diff <= d.MeterShift
			if ok {
				hydraulic++
			}
			base := phase2FluidProbe(t, r, d, row, at, 1)
			var altered []map[string]any
			for j := 0; j < len(fluResponse); j++ {
				alt := row
				switch j {
				case 0, 1:
					alt.Start[j] = phase2Perturb(alt.Start[j])
				case 2:
					alt.Stroke = phase2Perturb(alt.Stroke)
				case 3:
					alt.Dwell = phase2Perturb(alt.Dwell)
				}
				z := phase2FluidProbe(t, r, d, alt, at, 1)
				good := base.Correct && z.Correct && phase2MatchedDelta(base.Predicted[0], z.Predicted[0], base.Actual[0], z.Actual[0], d.RelevantShift)
				if good {
					fluResponse[j]++
				}
				altered = append(altered, map[string]any{"axis": j, "correct": good, "probe": z})
			}
			comparisons = append(comparisons, map[string]any{"low": x, "high": y, "difference": diff, "correct": ok, "perturbations": altered})
		}
		s1Write(t, filepath.Join(p.out, "meter-fluid-"+arm+".json"), comparisons)
		for _, row := range blind {
			a := heatProbe(t, r, hd, row, at, 1)
			for j := 0; j < 2; j++ {
				alt := row
				alt.Start[j] = phase2Perturb(alt.Start[j])
				b := heatProbe(t, r, hd, alt, at, 1)
				if a.Correct && b.Correct && phase2MatchedDelta(a.Predicted[0], b.Predicted[0], a.Actual[0], b.Actual[0], d.RelevantShift) {
					heatResponse[j]++
				}
			}
		}
		_, fluidTotal := phase2FluidPanel(t, r, d, fluid, at, 1)
		pass := float64(fresh)/float64(len(blind)) >= d.MinMeter &&
			float64(hydraulic)/float64(len(fluid)) >= d.MinMeter && thermal == [2]int{64, 64}
		summary[arm] = map[string]any{"historical_meter": old, "fresh_meter": fresh, "fluid_meter": hydraulic,
			"fluid_total": fluidTotal, "fluid_denominator": len(fluid), "thermal": thermal,
			"thermal_perturbations": heatResponse, "fluid_perturbations": fluResponse, "target_D": pass}
		t.Logf("D %s=%v heat old=%d/64 new=%d/64; fluid=%d/%d; sensitivity heat=%v fluid=%v",
			arm, pass, old, fresh, hydraulic, len(fluid), heatResponse, fluResponse)
	}
	s1Write(t, filepath.Join(p.out, "meter-summary.json"), summary)
	s1Write(t, filepath.Join(p.out, "meter-recovery.json"),
		phase2Replay(t, base, filepath.Join(p.out, "meter-trained.json"), filepath.Join(p.out, "meter-training.wal")))
}

func phase2MatchedDelta(a, b, x, y [2]float64, tolerance float64) bool {
	for j := range a {
		if math.Abs((b[j]-a[j])-(y[j]-x[j])) > tolerance {
			return false
		}
	}
	return true
}

func TestHorizonPhase2FinalDelay(t *testing.T) {
	p, d := phase2Setup(t)
	var fluid []phase2FluidRow
	fl := p.protocol
	if path, ok := os.LookupEnv("HORIZON_PHASE2_FLUID_PROTOCOL"); ok {
		fl = path
	}
	s1Read(t, filepath.Join(fl, "fluid-held.json"), &fluid)
	r := l1Load(t, phase2Capability(t))
	at := phase2MeterAt.Add(24 * time.Hour)
	phase2Advance(t, r, p.ports, "phase2-final-delay", at)
	path := filepath.Join(p.out, "final-delayed.json")
	heatCheckpoint(t, r, path, at)
	r = l1Load(t, path)
	thermal := phase2HeatPanel(t, p, "final-delayed", r, at.Add(time.Second))
	rows, hydraulic := phase2FluidPanel(t, r, d, fluid, at.Add(time.Second), 1)
	s1Write(t, filepath.Join(p.out, "final-delayed-fluid.json"), rows)
	s1Write(t, filepath.Join(p.out, "final-delayed-summary.json"), map[string]any{"thermal": thermal, "fluid": hydraulic})
	t.Log(fmt.Sprintf("delayed final thermal %v, fluid %d/%d", thermal, hydraulic, len(fluid)))
}

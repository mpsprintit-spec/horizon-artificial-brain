//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

var phase2CoupledAt = phase2EvaluationAt.Add(15 * time.Minute)

func phase2Capability(t testing.TB) string {
	t.Helper()
	path := os.Getenv("HORIZON_PHASE2_CAPABILITY")
	if path == "" {
		t.Skip("requires the isolated cumulative checkpoint")
	}
	return path
}

func phase2CoupledDomain(d phase2Design, direct bool) NumericalDomain {
	out := NumericalDomain{ID: d.CoupledDomain, StateDimensions: 2, ContextDimensions: 1,
		StepNS: int64(time.Duration(d.StepMS) * time.Millisecond)}
	if direct {
		out.ID++
		out.ContextDimensions = 3
		out.ActionDimensions = 3
	}
	return out
}

type phase2CoupledRow struct {
	ID    string
	Group string
	Heat  [2]float64
	Fluid phase2FluidRow
}

type phase2Calorimetry struct {
	Volume        float64
	Temperature   float64
	SampleMass    float64
	SampleHeat    float64
	HeatDelivered float64
	ResidualMass  float64
	Reported      float64
}

func phase2Calorimeter(row phase2CoupledRow) phase2Calorimetry {
	// The aliquot initially has zero sensible energy relative to the reported
	// reference. A thermostatic boundary supplies exactly the sample energy
	// it carries out. The reference-normalized reading uses the same units on
	// every arm. Only the physical simulator calls this oracle.
	x := phase2FluidActual(row.Fluid.Start, row.Fluid.Stroke, row.Fluid.Dwell)[0]
	temp := heatActual(row.Heat)[0]
	volume := 1.2 + x
	mass := .1 * volume
	e := mass * temp
	return phase2Calorimetry{Volume: volume, Temperature: temp, SampleMass: mass,
		SampleHeat: e, HeatDelivered: e, ResidualMass: volume - mass, Reported: e / .18}
}

func phase2CoupledSensors(row phase2CoupledRow, at time.Time, direct bool, intermediate [2]float64) (NumericalFrame, []float64, []float64) {
	if direct {
		return NumericalFrame{Values: row.Heat[:], At: at}, row.Fluid.action(),
			[]float64{row.Fluid.Meter, row.Fluid.Start[0], row.Fluid.Start[1]}
	}
	return NumericalFrame{Values: intermediate[:], At: at}, nil, []float64{row.Fluid.Meter}
}

func phase2CoupledRead(t *testing.T, r *BrainRuntime, d phase2Design, row phase2CoupledRow, at time.Time,
	direct bool, intermediate, uncertainty [2]float64) k.CompositionReadout {
	t.Helper()
	frame, action, context := phase2CoupledSensors(row, at, direct, intermediate)
	if !direct {
		frame.MeasurementError = uncertainty[:]
	}
	in := numericalTransitionInput(phase2CoupledDomain(d, direct), 0, frame, action, context, &d.CoupledRead)
	out, err := r.ReadComposition(in, at)
	s1Check(t, err)
	return out
}

func phase2CoupledTeacher(t *testing.T, r *BrainRuntime, d phase2Design, rows []phase2CoupledRow, direct bool) CompositionLearningReceipt {
	t.Helper()
	domain := phase2CoupledDomain(d, direct)
	batch := NumericalTransitionLesson{ID: fmt.Sprintf("calorimeter-%03d", len(rows)), Domain: domain, Output: 0, RequiredPrecision: &d.CoupledRead}
	var last time.Time
	for i, row := range rows {
		meter := phase2Calorimeter(row)
		at := phase2CoupledAt.Add(time.Duration(i) * 100 * time.Millisecond)
		before, action, context := phase2CoupledSensors(row, at, direct, [2]float64{meter.Temperature, meter.Volume - 1.2})
		last = at.Add(time.Duration(domain.StepNS))
		obs := NumericalTransition{EpisodeID: row.ID, Before: before,
			After: NumericalFrame{Values: []float64{meter.Reported, 0}, At: last}, Action: action, Context: context}
		if row.Fluid.Role == "fit" {
			batch.Fit = append(batch.Fit, obs)
		} else {
			batch.Check = append(batch.Check, obs)
		}
	}
	return phase2TrainNative(t, r, batch, last)
}

func phase2ScalarCorrect(out k.CompositionReadout, want, tolerance float64) bool {
	return out.Accepted && out.NResolution != nil && math.Abs(out.NResolution.Value-want) <= tolerance
}

type phase2CoupledDevelopment struct {
	Selected int
	Stages   []map[string]any
}

func TestHorizonPhase2CoupledEducation(t *testing.T) {
	p, d := phase2Setup(t)
	base := phase2Capability(t)
	var train, dev []phase2CoupledRow
	s1Read(t, filepath.Join(p.protocol, "coupled-training.json"), &train)
	s1Read(t, filepath.Join(p.protocol, "coupled-development.json"), &dev)
	for _, direct := range []bool{false, true} {
		name := "relationship"
		if direct {
			name = "direct"
		}
		r := l1Load(t, base)
		wal, err := OpenEventLog(filepath.Join(p.out, "coupled-"+name+".wal"))
		s1Check(t, err)
		t.Cleanup(func() { s1Check(t, wal.Close()) })
		r.SetEventLog(wal)
		best := -1
		var scores phase2CoupledDevelopment
		for _, count := range d.Stages {
			receipt := CompositionLearningReceipt{}
			at := phase2CoupledAt
			if count > 0 {
				receipt = phase2CoupledTeacher(t, r, d, train[:count], direct)
				at = at.Add(time.Duration(count) * 100 * time.Millisecond)
			}
			score := 0
			var rows []map[string]any
			for _, row := range dev {
				meter := phase2Calorimeter(row)
				read := phase2CoupledRead(t, r, d, row, at, direct, [2]float64{meter.Temperature, meter.Volume - 1.2}, [2]float64{})
				correct := phase2ScalarCorrect(read, meter.Reported, d.CoupledScore)
				if correct {
					score++
				}
				rows = append(rows, map[string]any{"id": row.ID, "read": read, "correct": correct, "actual": meter})
			}
			s1Write(t, filepath.Join(p.out, fmt.Sprintf("coupled-dev-%s-%03d.json", name, count)), rows)
			scores.Stages = append(scores.Stages, map[string]any{"experiences": count, "correct": score, "receipt": receipt})
			if score > best || (score == best && receipt.Diagnosis.Committed && best == 0) {
				best, scores.Selected = score, count
				r.SetEventLog(nil)
				heatCheckpoint(t, r, filepath.Join(p.out, fmt.Sprintf("coupled-%s-%03d.json", name, count)), at)
				r.SetEventLog(wal)
			}
			t.Logf("%s experiences=%d dev=%d/%d commit=%v", name, count, score, len(dev), receipt.Diagnosis.Committed)
			if float64(score)/float64(len(dev)) >= d.MinDevelopment {
				break
			}
		}
		s1Write(t, filepath.Join(p.out, "coupled-"+name+"-education.json"), scores)
	}
}

func phase2CoupledCheckpoint(t *testing.T, p phase2Paths, name string) string {
	t.Helper()
	var result phase2CoupledDevelopment
	s1Read(t, filepath.Join(p.out, "coupled-"+name+"-education.json"), &result)
	return filepath.Join(p.out, fmt.Sprintf("coupled-%s-%03d.json", name, result.Selected))
}

type phase2Intermediate struct {
	Values, Uncertainty [2]float64
	Thermal, Hydraulic  k.CompositionReadout
	Released            bool
}

func phase2SensorForecasts(t *testing.T, r *BrainRuntime, d phase2Design, hd heatDesign, row phase2CoupledRow, at time.Time) phase2Intermediate {
	t.Helper()
	heat := heatRequest(hd, heatCase{ID: row.ID, Start: row.Heat, Meter: row.Fluid.Meter}, at, 1)
	fluid := phase2FluidRequest(d, row.Fluid, at, 1)
	var out phase2Intermediate
	dst := []*k.CompositionReadout{&out.Thermal, &out.Hydraulic}
	out.Released = true
	for i, req := range []NumericalImaginationRequest{heat, fluid} {
		in := numericalTransitionInput(req.Domain, 0, req.Start, req.Actions[0], req.Context, &req.Tolerances[0])
		read, err := r.ReadComposition(in, at)
		s1Check(t, err)
		*dst[i] = read
		if read.NResolution == nil || read.NResolution.EstimatedAbsError == nil || !read.Accepted {
			out.Released = false
			continue
		}
		out.Values[i], out.Uncertainty[i] = read.NResolution.Value, *read.NResolution.EstimatedAbsError
	}
	return out
}

func TestHorizonPhase2CoupledHeld(t *testing.T) {
	p, d := phase2Setup(t)
	var rows []phase2CoupledRow
	var hd heatDesign
	s1Read(t, filepath.Join(p.protocol, "coupled-held.json"), &rows)
	s1Read(t, filepath.Join(p.thermal, "design.json"), &hd)
	factPath := phase2CoupledCheckpoint(t, p, "relationship")
	at := phase2CoupledAt.Add(time.Minute)
	var directCount int
	counts, groups, cuts, released := map[string]int{}, map[string]int{}, map[string]int{}, map[string]int{}
	for _, arm := range []string{"measured-intermediates", "linked", "cut-thermal", "cut-fluid", "cut-link", "swap", "mask-thermal-sensor", "mask-fluid-sensor"} {
		r := l1Load(t, factPath)
		if arm == "cut-thermal" {
			cuts[arm] = phase2Ablate(t, r, numericalTransitionQuery(hd.domain(), 0))
		}
		if arm == "cut-fluid" {
			cuts[arm] = phase2Ablate(t, r, numericalTransitionQuery(d.fluid(), 0))
		}
		if arm == "cut-link" {
			cuts[arm] = phase2Ablate(t, r, numericalTransitionQuery(phase2CoupledDomain(d, false), 0))
		}
		var samples []map[string]any
		for i, row := range rows {
			target := phase2Calorimeter(row)
			obs := row
			switch arm {
			case "swap":
				donor := rows[(i+len(rows)/2)%len(rows)]
				obs = donor
			case "mask-thermal-sensor":
				obs.Heat = [2]float64{}
			case "mask-fluid-sensor":
				obs.Fluid.Start = [2]float64{}
			}
			b := phase2Intermediate{Values: [2]float64{target.Temperature, target.Volume - 1.2}, Released: true}
			if arm != "measured-intermediates" {
				b = phase2SensorForecasts(t, r, d, hd, obs, at)
			}
			value := k.CompositionReadout{Status: "intermediate-unreleased"}
			if b.Released {
				// Transfer only measured/predicted scalars and their native
				// uncertainty. All arithmetic for the answer is executed by V6.
				value = phase2CoupledRead(t, r, d, row, at, false, b.Values, b.Uncertainty)
			}
			correct := phase2ScalarCorrect(value, target.Reported, d.CoupledScore)
			if value.Accepted {
				released[arm]++
			}
			if correct {
				counts[arm]++
				if arm == "linked" {
					groups[row.Group]++
				}
			}
			samples = append(samples, map[string]any{"id": row.ID, "truth": target, "inputs": b, "read": value, "correct": correct})
		}
		s1Write(t, filepath.Join(p.out, "coupled-held-"+arm+".json"), samples)
	}
	r := l1Load(t, phase2CoupledCheckpoint(t, p, "direct"))
	var directRows []map[string]any
	for _, row := range rows {
		target := phase2Calorimeter(row)
		read := phase2CoupledRead(t, r, d, row, at, true, [2]float64{}, [2]float64{})
		correct := phase2ScalarCorrect(read, target.Reported, d.CoupledScore)
		if correct {
			directCount++
		}
		directRows = append(directRows, map[string]any{"id": row.ID, "truth": target, "read": read, "correct": correct})
	}
	s1Write(t, filepath.Join(p.out, "coupled-held-direct.json"), directRows)
	gate := float64(counts["linked"])/float64(len(rows)) >= d.MinComposition &&
		float64(min(counts["linked"]-counts["cut-thermal"], counts["linked"]-counts["cut-fluid"], counts["linked"]-counts["cut-link"]))/float64(len(rows)) >= d.MinDrop &&
		float64(groups["held-pairing"])/32 >= d.MinComposition
	s1Write(t, filepath.Join(p.out, "coupled-summary.json"), map[string]any{"linked_gate": gate, "direct": directCount,
		"counts": counts, "groups": groups, "released": released, "cut_weights": cuts, "denominator": len(rows),
		"native_autoroute": false, "handoff": "test forwards unchanged detached V6 scalars and native envelopes"})
	t.Logf("C linked assay=%v, counts=%v, direct=%d/%d, held groups=%v", gate, counts, directCount, len(rows), groups)
}

func TestHorizonPhase2CoupledRecovery(t *testing.T) {
	p, _ := phase2Setup(t)
	result := map[string]any{}
	for _, arm := range []string{"relationship", "direct"} {
		result[arm] = phase2Replay(t, phase2Capability(t), phase2CoupledCheckpoint(t, p, arm), filepath.Join(p.out, "coupled-"+arm+".wal"))
	}
	s1Write(t, filepath.Join(p.out, "coupled-recovery.json"), result)
}

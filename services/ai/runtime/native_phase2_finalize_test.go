//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestHorizonPhase2Cumulative(t *testing.T) {
	p, d := phase2Setup(t)
	base := phase2Capability(t)
	root, portsPath := os.Getenv("HORIZON_PHASE2_SELECTION_PROTOCOL"), os.Getenv("HORIZON_PHASE2_SELECTION_PORTS")
	if root == "" || portsPath == "" {
		t.Skip("requires exact cue populations and selection protocol")
	}
	var hd heatDesign
	var fluid []phase2FluidRow
	var held []phase2SelectionRow
	var combined []phase2CoupledRow
	var ports phase2SelectionPorts
	s1Read(t, filepath.Join(p.thermal, "design.json"), &hd)
	s1Read(t, filepath.Join(os.Getenv("HORIZON_PHASE2_FLUID_PROTOCOL"), "fluid-held.json"), &fluid)
	s1Read(t, filepath.Join(root, "selection-held.json"), &held)
	s1Read(t, filepath.Join(p.protocol, "coupled-held.json"), &combined)
	s1Read(t, portsPath, &ports)
	r := l1Load(t, base)
	at := phase2MeterAt.Add(time.Minute)
	results := map[string]any{}
	for _, state := range []string{"immediate", "delayed"} {
		if state == "delayed" {
			at = at.Add(24 * time.Hour)
			phase2Advance(t, r, p.ports, "phase2-coexistence-delay", at)
			path := filepath.Join(p.out, "cumulative-delayed.json")
			heatCheckpoint(t, r, path, at)
			r = l1Load(t, path)
			at = at.Add(time.Second)
		}
		thermal := phase2HeatPanel(t, p, "cumulative-"+state, r, at)
		fluidPanel, hydraulic := phase2FluidPanel(t, r, d, fluid, at, 1)
		s1Write(t, filepath.Join(p.out, "cumulative-"+state+"-fluid.json"), fluidPanel)
		choices := make([]phase2Choice, 0, len(held))
		selected, used := 0, 0
		for _, row := range held {
			answer := phase2SelectionTrial(t, r, d, hd, row, ports, "local", at)
			if answer.Correct {
				selected++
				if answer.Use.AllValid {
					used++
				}
			}
			choices = append(choices, answer)
		}
		s1Write(t, filepath.Join(p.out, "cumulative-"+state+"-selection.json"), choices)
		count := 0
		var coupled []map[string]any
		for _, row := range combined {
			inter := phase2SensorForecasts(t, r, d, hd, row, at)
			meter := phase2Calorimeter(row)
			read := k.CompositionReadout{Status: "intermediate-unreleased"}
			if inter.Released {
				read = phase2CoupledRead(t, r, d, row, at, false, inter.Values, inter.Uncertainty)
			}
			correct := phase2ScalarCorrect(read, meter.Reported, d.CoupledScore)
			if correct {
				count++
			}
			coupled = append(coupled, map[string]any{"id": row.ID, "intermediates": inter, "read": read,
				"truth": meter.Reported, "correct": correct})
		}
		s1Write(t, filepath.Join(p.out, "cumulative-"+state+"-coupled.json"), coupled)
		results[state] = map[string]any{"sequence": r.LastSequence(), "thermal": thermal,
			"fluid": hydraulic, "population_selection": selected, "correct_selection_and_reads": used, "linked_energy": count}
		t.Logf("%s thermal=%v fluid=%d/%d routes=%d/%d usage=%d/%d relation=%d/%d",
			state, thermal, hydraulic, len(fluid), selected, len(held), used, len(held), count, len(combined))
	}
	s1Write(t, filepath.Join(p.out, "cumulative-summary.json"), results)
}

func BenchmarkHorizonPhase2Cognitive(b *testing.B) {
	p, d := phase2Setup(b)
	r := NewBrainRuntime(k.NewBrain())
	if err := r.RestoreCheckpoint(p.parent); err != nil {
		b.Fatal(err)
	}
	var dev []phase2FluidRow
	phase2Read(b, filepath.Join(p.protocol, "fluid-development.json"), &dev)
	row := dev[0]
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		at := phase2EvaluationAt.Add(time.Duration(i) * 100 * time.Millisecond)
		f := phase2FluidRequest(d, row, at, 1)
		in := numericalTransitionInput(f.Domain, 0, f.Start, f.Actions[0], f.Context, &f.Tolerances[0])
		_, err := r.ObserveCompositionInput(CompositionPerception{ID: fmt.Sprintf("hydraulic-bench-%d", i),
			Source: "fixed-port-benchmark", Input: in}, at)
		if err != nil {
			b.Fatal(err)
		}
		event := Event{ID: fmt.Sprintf("hydraulic-cycle-bench-%d", i), Timestamp: at, Cycles: 1}
		b.StartTimer()
		out, err := r.CognitiveProcess(event)
		b.StopTimer()
		if err != nil || out.Composition == nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkHorizonPhase2ThermalCognitive(b *testing.B) {
	p, _ := phase2Setup(b)
	r := NewBrainRuntime(k.NewBrain())
	if err := r.RestoreCheckpoint(p.parent); err != nil {
		b.Fatal(err)
	}
	var d heatDesign
	var dev []heatCase
	phase2Read(b, filepath.Join(p.thermal, "design.json"), &d)
	phase2Read(b, filepath.Join(p.thermal, "development.json"), &dev)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		at := phase2EvaluationAt.Add(time.Duration(i) * 100 * time.Millisecond)
		f := heatRequest(d, dev[0], at, 1)
		in := numericalTransitionInput(f.Domain, 0, f.Start, f.Actions[0], f.Context, &f.Tolerances[0])
		_, err := r.ObserveCompositionInput(CompositionPerception{ID: fmt.Sprintf("thermal-bench-phase2-%d", i),
			Source: "fixed-port-benchmark", Input: in}, at)
		if err != nil {
			b.Fatal(err)
		}
		event := Event{ID: fmt.Sprintf("thermal-cycle-bench-phase2-%d", i), Timestamp: at, Cycles: 1}
		b.StartTimer()
		out, err := r.CognitiveProcess(event)
		b.StopTimer()
		if err != nil || out.Composition == nil || !out.Composition.Accepted {
			b.Fatalf("expected the single learned port: %v", err)
		}
	}
}

func BenchmarkHorizonPhase2Learning(b *testing.B) {
	p, d := phase2Setup(b)
	var rows []phase2FluidRow
	phase2Read(b, filepath.Join(p.protocol, "fluid-training.json"), &rows)
	rows = rows[:25]
	native, fit := phase2FluidData(d, rows)
	deadline := native[len(native)-1].After.At
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		b.StopTimer()
		r := NewBrainRuntime(k.NewBrain())
		if err := r.RestoreCheckpoint(p.parent); err != nil {
			b.Fatal(err)
		}
		b.StartTimer()
		for j := 0; j < 2; j++ {
			phase2FluidLesson(b, r, d, native, fit, false, deadline, j)
		}
		b.StopTimer()
	}
}

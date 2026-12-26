//go:build horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

var odMeterWord = []float64{.91, .34, -.72, .87, -.19, -.52, .68, -.73, .35, -.16, .76, -.58, .95, .51, -.82, .39}

type odMeterRow struct {
	State         odMeasure
	Goal, Action  int
	Target, Wrong float64
	Value         *float64
	Status        string
	Units         []k.NValue
}

func odMeterInput(t time.Time, x odMeasure, g, a int) k.CompositionInput {
	in := handInput(handFrame{x.X.A, x.X.B, 0, 0})
	in.Words = [][]float64{odMeterWord}
	in.Scene = s1Scene(t)
	in.Sequence = [][]float64{{x.X.A, x.X.B, float64(g & 1), float64(g >> 1), float64(a & 1), float64(a >> 1), 1}}
	return in
}
func TestODNativeMeter(t *testing.T) {
	e := thoughtSetup(t)
	root := os.Getenv("SINGLE_OUT")
	rr := l1Load(t, filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json"))
	train := odMeasureRead(t, e, rr, odStates(3780621, 4))
	train = []odMeasure{train[0], train[5], train[10], train[15]}
	check := odMeasureRead(t, e, rr, odStates(6641721, 4))
	check = []odMeasure{check[0], check[5], check[10], check[15]}
	held := odMeasureRead(t, e, rr, odStates(285161109, 6))
	for _, arm := range []string{"correct", "swapped"} {
		r := l1Load(t, filepath.Join(os.Getenv("CONT_OUT"), "contrast-candidate.json"))
		at := propTime(r)
		at2 := at.Add(time.Millisecond)
		at3 := at2.Add(time.Millisecond)
		convert := func(z []odMeasure, name string) []k.NObservation {
			var out []k.NObservation
			for i, x := range z {
				for q := 0; q < 16; q++ {
					g := q / 4
					a := q % 4
					// Use the measured loss at the actuator after the particular attempt.
					// Clamp to bounded physical meter by measuring in a 2-unit scale.
					y := a
					if arm == "swapped" {
						y ^= 3
					}
					outcome := odWorld(x, g, y).Loss / 2
					out = append(out, k.NObservation{Input: odMeterInput(at, x, g, a), Outcome: outcome, ObservedAt: at2, EpisodeID: fmt.Sprintf("od-value-%s-%d-%d", name, i, q)})
				}
			}
			return out
		}
		f, h := convert(train, "fit"), convert(check, "check")
		var receipt *CompositionLearningReceipt
		var err error
		_, receipt, err = r.LearnCompositionWithDiagnosis(k.CompositionExposure{
			ID: "od-physical-loss-reader", Source: "od-virtual-measured-observation", EpisodeID: "od-loss-lesson", IndependenceGroup: "od-loss-lesson", CausalGroup: "od-physical-loss", Reliability: 1,
			Input: f[0].Input, Motor: []float64{0, 0, 0, 0}, After: s1Scene(at2),
			Resolution: &k.NResolutionLesson{Fit: f, Check: h, Proposal: &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: k.NMetricCurriculumResearchV1, PreserveShared: true}},
		}, at3)
		s1Check(t, err)
		if receipt == nil {
			t.Fatal("missing native admission")
		}
		s1Write(t, filepath.Join(root, "factorial-"+arm+"-receipt.json"), receipt)
		before, s := r.brain.CanonicalJSON()
		s1Check(t, s)
		var rows []odMeterRow
		n, sum := 0, 0.
		for _, x := range held {
			for g := 0; g < 4; g++ {
				for a := 0; a < 4; a++ {
					target := odWorld(x, g, a).Loss / 2
					c, err := r.ReadComposition(odMeterInput(at3, x, g, a), at3)
					s1Check(t, err)
					row := odMeterRow{State: x, Goal: g, Action: a, Target: target, Wrong: odWorld(x, g, a^3).Loss / 2, Status: c.Status}
					if c.NResolution != nil && len(c.NResolution.Units) > 0 {
						v := c.NResolution.Value
						row.Value = &v
						row.Units = c.NResolution.Units
						n++
						sum += math.Abs(v - target)
					}
					rows = append(rows, row)
				}
			}
		}
		after, s := r.brain.CanonicalJSON()
		s1Check(t, s)
		if !bytes.Equal(before, after) {
			t.Fatal("meter read changed Brain")
		}
		t.Logf("%s native consequence fit=%d check=%d commit=%v diagnosis=%s fresh=%d supported=%d sum_error=%g", arm, len(f), len(h), receipt.Diagnosis.Committed, receipt.Diagnosis.Cause, len(rows), n, sum)
		s1Write(t, filepath.Join(root, "factorial-"+arm+"-new.json"), rows)
	}
}

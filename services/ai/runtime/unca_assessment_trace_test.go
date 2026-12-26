//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"
	"time"

	a "github.com/project-horizon/horizon-core/services/ai/activation"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

type uncaNativeCut struct {
	Case       int
	Kind       string
	Cue        *k.ObservationTrace
	Base       *causalPathRun
	Addresses  []a.DCAddress
	Assessment *k.PredictionAssessment
	Forecast   *a.ObservationPrediction
}

func TestUNCAVerifyNativeAssessmentTrace(t *testing.T) {
	cp, path, out := os.Getenv("P2_GROUNDED"), os.Getenv("UNCA_CAUSAL_ORACLE"), os.Getenv("P2_NATIVE_OUT")
	if cp == "" || path == "" || out == "" {
		t.Skip("requires original runtime interventions")
	}
	u2Original(t)
	f, err := os.Open(path)
	s1Check(t, err)
	defer f.Close()
	runs := map[int][]uncaNativeCut{}
	d := json.NewDecoder(f)
	for {
		var row uncaNativeCut
		err = d.Decode(&row)
		if errors.Is(err, io.EOF) {
			break
		}
		s1Check(t, err)
		if row.Base != nil || len(row.Addresses) > 0 {
			runs[row.Case] = append(runs[row.Case], row)
		}
	}
	if len(runs) != 12 {
		t.Fatal("the independent oracle is incomplete")
	}
	s1Check(t, os.MkdirAll(out, 0700))
	fout, err := os.Create(filepath.Join(out, "native-assessment-contrasts.jsonl"))
	s1Check(t, err)
	enc := json.NewEncoder(fout)
	checks, selectionChanges, mismatches := 0, 0, 0
	maxError := 0.0
	for i := 0; i < len(runs); i++ {
		entries := runs[i]
		factual := entries[0]
		unique := map[string]int{}
		results := map[int]uncaNativeCut{}
		var groups []a.DCGroup
		for _, cut := range entries[1:] {
			var members []int
			for _, address := range cut.Addresses {
				members = append(members, address.K)
			}
			slices.Sort(members)
			key := fmt.Sprint(members)
			if _, seen := unique[key]; seen {
				continue
			}
			groups = append(groups, a.DCGroup{Members: members, Mode: a.DCBoth})
			index := -len(groups)
			unique[key] = index
			results[index] = cut
		}
		base := factual.Base
		trace := a.NewDCTrace(base.Trace.Episode, true, groups)
		event := Event{ID: base.Trace.Episode, EpisodeID: base.Trace.Episode, Timestamp: base.Forecast.At,
			ResetContext: true, Cycles: 1, NeuralTrace: factual.Cue}
		r, _, read := causalProducer(t, cp, event, trace)
		state := r.activation.SnapshotState()
		if !trace.Complete || trace.Assessment == nil || !reflect.DeepEqual(read, base.Assessment) ||
			!reflect.DeepEqual(state.ObservationPrediction, base.Forecast) {
			t.Fatal("candidate trace changed the recorded native inference", i)
		}
		u2Record(t, enc, map[string]any{"case": i, "base": trace.Assessment, "issues": trace.Issues})
		for n, group := range groups {
			key := -n - 1
			cut := results[key]
			for j, member := range group.Members {
				if trace.Events[member-1].Address != cut.Addresses[j] {
					t.Fatal("oracle address differs from candidate")
				}
			}
			estimated := read.NodeIDs
			if index := slices.IndexFunc(trace.Assessment.Selections, func(x a.DCSelection) bool { return x.Key == key }); index >= 0 {
				estimated = trace.Assessment.Selections[index].Selected
			}
			e := 0.
			for j, alternative := range read.Alternatives {
				controlScore := k.PredictionPopulationScore(alternative.NodeIDs, func(id k.NodeID) float64 {
					return cut.Forecast.Prediction[id]
				})
				score := trace.Assessment.Scores[j]
				e = max(e, math.Abs(score.V-controlScore-score.D[key]))
			}
			changed := !slices.Equal(read.NodeIDs, cut.Assessment.NodeIDs)
			if changed {
				selectionChanges++
			}
			if !slices.Equal(estimated, cut.Assessment.NodeIDs) {
				mismatches++
			}
			checks++
			maxError = max(maxError, e)
			u2Record(t, enc, map[string]any{"case": i, "cut": cut.Kind, "key": key, "group": group,
				"measured_selection": cut.Assessment.NodeIDs, "estimated_selection": estimated,
				"selection_changed": changed, "score_absolute_error": e})
		}
	}
	s1Check(t, fout.Close())
	s1Write(t, filepath.Join(out, "native-assessment-summary.json"), map[string]any{
		"cases": len(runs), "distinct_cuts": checks, "selection_changes": selectionChanges,
		"selection_mismatches": mismatches, "max_score_absolute_error": maxError,
	})
	t.Logf("distinct cuts %d, changed choices %d, mismatches %d, score error %.3g", checks, selectionChanges, mismatches, maxError)
	if mismatches > 0 || maxError > 1e-10 {
		t.Fatal("assessment boundary exceeds declared contrast tolerance")
	}
}

func TestUNCAAuthenticInformationOperands(t *testing.T) {
	cp, out := os.Getenv("P2_GROUNDED"), os.Getenv("P2_NATIVE_OUT")
	learnedPath := os.Getenv("P2_RETENTION")
	if cp == "" || out == "" || learnedPath == "" {
		t.Skip("requires original parent and bound baseline checkpoint")
	}
	u2Original(t)
	parent := l1Load(t, cp)
	learned := l1Load(t, learnedPath)
	check := u2Snapshot(t, learned)
	env := u2Env(t, parent)
	var ports cwPort
	s1Read(t, os.Getenv("P2_PORTS"), &ports)
	donors := u2Donors(t, parent, ports)
	worlds := u2Worlds(t, env, parent, 7130001, 12)
	s1Check(t, os.MkdirAll(out, 0700))
	file, err := os.Create(filepath.Join(out, "information-operands.jsonl"))
	s1Check(t, err)
	enc := json.NewEncoder(file)
	at := propTime(parent).Add(time.Second)
	for i, w := range worlds {
		base := u2Cue(ports, w, donors)
		numeric := base.Clone()
		numeric.Data[0] = ports.encode(w.Pair.X.A + .125)
		flags := base.Clone()
		flags.Data[4] = ports.Demand[0][1-(w.Mask&1)]
		suffix := base.Clone()
		suffix.Context = suffix.Context[:1]
		alternateDonor := base.Clone()
		alternateDonor.Context = append(k.ClonePopulationFrames(base.Context[:1]), k.ClonePopulationFrames(donors[(w.Family+w.Polarity+1)%len(donors)].Context)...)
		transition := ports.measured(w, ports.localized(w))
		for _, probe := range []struct {
			label string
			cue   *k.ObservationTrace
		}{
			{"original", base}, {"different-measurement", numeric}, {"different-apparatus-bit", flags},
			{"without-historical-context", suffix}, {"different-historical-context", alternateDonor}, {"apparatus-only", transition},
		} {
			id := fmt.Sprintf("unca-operand-%02d-%s", i, probe.label)
			event := Event{ID: id, EpisodeID: id, Timestamp: at, ResetContext: true, Cycles: 1, NeuralTrace: probe.cue}
			trace := a.NewConvergingTrace(id)
			r, _, read := causalProducer(t, cp, event, trace)
			outcome := u2Execute(t, env, r, ports, w, u2Choice(ports, read), read)
			result := map[string]any{"probe": probe.label, "case": i, "cue": probe.cue,
				"assessment": read, "choice": outcome.Choice, "actual": outcome, "trace": trace.Assessment}
			if probe.label == "original" {
				r.SetClock(NewFixedClock(at.Add(time.Second)))
				thought, err := r.CognitiveThink(1)
				s1Check(t, err)
				result["after_native_curiosity"] = thought.PredictionAssessment
				result["thought_rank"] = thought.RankedNodeIDs
			}
			u2Record(t, enc, result)
		}
	}
	for i, receipt := range learned.activation.SnapshotState().CreditReceipts {
		if i >= 12 {
			break
		}
		cue := receipt.Pending.Cue
		numeric := cue.Clone()
		numeric.Data[0] = ports.encode(.1234)
		if reflect.DeepEqual(numeric.Data[0], cue.Data[0]) {
			numeric.Data[0] = ports.encode(.3142)
		}
		local := cue.Clone()
		local.Context[0] = ports.Local[7]
		for _, edge := range receipt.Pending.Group.Edges {
			synapse := learned.brain.ConductedSynapse(edge)
			gain := func(x *k.ObservationTrace) float64 {
				return learned.brain.Patterns.SynapticGain(synapse.Dynamic.Conductance, x, k.SensoryContext(x),
					func(k.ContributionGroup) bool { return true },
					func(pop []k.NodeID) float64 { return learned.brain.LocalAlignment(edge.Target, pop) })
			}
			u2Record(t, enc, map[string]any{"binding_probe": i, "edge": edge, "cue": cue, "new_value_cue": numeric,
				"new_context_cue": local, "original_gain": gain(cue), "different_numeric_gain": gain(numeric),
				"different_context_gain": gain(local)})
		}
	}
	if check != u2Snapshot(t, learned) {
		t.Fatal("binding probe changed checkpoint")
	}
	s1Check(t, file.Close())
}

// Flip physical capabilities, leaving the numerical input and goal fixed.
// The reference scores the result downstream of native action dispatch.
func TestUNCAAuthenticApparatusShift(t *testing.T) {
	cp, out := os.Getenv("P2_GROUNDED"), os.Getenv("P2_NATIVE_OUT")
	if cp == "" || out == "" {
		t.Skip("requires authentic grounded parent")
	}
	u2Original(t)
	parent := l1Load(t, cp)
	env := u2Env(t, parent)
	var ports cwPort
	s1Read(t, os.Getenv("P2_PORTS"), &ports)
	donors := u2Donors(t, parent, ports)
	worlds := u2Worlds(t, env, parent, 7130001, 12)
	s1Check(t, os.MkdirAll(out, 0700))
	file, err := os.Create(filepath.Join(out, "apparatus-shifts.jsonl"))
	s1Check(t, err)
	enc := json.NewEncoder(file)
	at := propTime(parent).Add(time.Second)

	for index, world := range worlds {
		cue := u2Cue(ports, world, donors)
		shifted := world
		shifted.Mask ^= 3
		extra := cue.Clone()
		extra.Data = append(extra.Data, ports.Local[7])
		for _, variant := range []struct {
			name  string
			cue   *k.ObservationTrace
			world cwWorld
		}{
			{"original", cue, world},
			{"altered-apparatus", u2Cue(ports, shifted, donors), shifted},
			{"irrelevant-observation", extra, world},
		} {
			id := fmt.Sprintf("unca-apparatus-shift-%02d-%s", index, variant.name)
			event := Event{ID: id, EpisodeID: id, Timestamp: at, ResetContext: true, NeuralTrace: variant.cue, Cycles: 1}
			r, _, read := causalProducer(t, cp, event, nil)
			executed := u2Execute(t, env, r, ports, variant.world, u2Choice(ports, read), read)
			minimum, reference := u2MinimumActions(variant.world)
			u2Record(t, enc, map[string]any{"case": index, "variant": variant.name, "minimum": minimum,
				"reference": reference, "cue": variant.cue, "executed": executed})
		}
	}
	s1Check(t, file.Close())
}

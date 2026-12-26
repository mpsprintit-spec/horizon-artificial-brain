//go:build horizon_split_audit_research

package runtime

import (
	"bytes"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

type splitRow struct {
	X, Y    float64
	Mode    int
	Episode string
}
type splitScores struct {
	N, Known    int
	RMSE        float64
	Predictions []float64
}

const splitOffset = .14

var splitNewWords = [][]float64{{.93, -.71, .79, -.83, .89, -.61, .35, -.82, .77, -.95, .48, -.33, .73, -.67, .82, -.93}}

func splitInput(x splitRow, word [][]float64, arm string) k.CompositionInput {
	q := word
	context := 0.
	if arm == "sensor-marked" && x.Mode == 1 {
		context = 1
	}
	if arm == "separate-route" && x.Mode == 1 {
		q = splitNewWords
	}
	precision := .03
	return k.CompositionInput{Words: q, Scene: s1Scene(s1Base), Sequence: [][]float64{{x.X, 0, 0, context, 0, 0, 1}}, RequiredPrecision: &precision}
}
func splitRead(t *testing.T, r *BrainRuntime, rows []splitRow, q [][]float64, arm string) splitScores {
	z := splitScores{N: len(rows)}
	for _, a := range rows {
		o, e := r.ReadComposition(splitInput(a, q, arm), s1Base)
		s1Check(t, e)
		value := 0.
		if o.NResolution != nil {
			value = o.NResolution.Value
			z.Known++
		}
		d := a.Y - value
		z.RMSE += d * d
		z.Predictions = append(z.Predictions, value)
	}
	z.RMSE = math.Sqrt(z.RMSE / float64(len(rows)))
	return z
}
func splitRows(seed int64, n int, spread float64, kind string, mode int) []splitRow {
	rng := rand.New(rand.NewSource(seed))
	out := []splitRow{}
	for i := 0; i < n/2; i++ {
		mag := .025 + (spread-.025)*rng.Float64()
		for j, sign := range []float64{-1, 1} {
			x := sign * mag
			y := .62 * x
			if kind == "square" {
				y = .66*x*x - .22
			}
			if mode == 1 && kind != "square" {
				y += splitOffset
			}
			out = append(out, splitRow{x, y, mode, fmt.Sprintf("split-%d-%s-%d-%d-%d", seed, kind, mode, i, j)})
		}
	}
	return out
}
func splitMax(a, b []float64) float64 {
	z := 0.
	for i, x := range a {
		z = math.Max(z, math.Abs(x-b[i]))
	}
	return z
}
func splitTrain(t *testing.T, r *BrainRuntime, q [][]float64, dir, arm string, asym bool, lessons int) []map[string]any {
	receipts := []map[string]any{}
	for b := 0; b < lessons; b++ {
		id := fmt.Sprintf("split-native-v1/%s/%d", arm, b)
		fit := splitRows(9042100+int64(b*37), 64, .56, "level", 1)
		check := splitRows(9053100+int64(b*53), 16, .56, "level", 1)
		if asym && os.Getenv("HORIZON_SPLIT_MATCHED") == "1" {
			fit, check = fit[:32], check[:8]
		}
		if !asym {
			// Identical sensor values paired across old/new calibration. In the
			// unmarked arm, both are indistinguishable at the actual encoder.
			mix := func(v []splitRow) []splitRow {
				out := slices.Clone(v[:len(v)/2])
				for _, a := range v[:len(v)/2] {
					a.Y -= splitOffset
					a.Mode = 0
					a.Episode += "-old"
					out = append(out, a)
				}
				return out
			}
			fit, check = mix(fit), mix(check)
		}
		conv := func(xs []splitRow) []k.NObservation {
			o := []k.NObservation{}
			for _, a := range xs {
				o = append(o, k.NObservation{Input: splitInput(a, q, arm), Outcome: a.Y, ObservedAt: s1Base, EpisodeID: a.Episode})
			}
			return o
		}
		d := &k.NResolutionLesson{Fit: conv(fit), Check: conv(check), Proposal: &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: k.NMetricCurriculumResearchV1, PreserveShared: true}}
		s, rp, e := r.LearnCompositionWithDiagnosis(k.CompositionExposure{ID: id, Source: "split-lab-factual-calibration-v1", EpisodeID: id, IndependenceGroup: id, CausalGroup: arm, Input: d.Fit[0].Input, Motor: []float64{0, 0, 0, 0}, Reliability: 1, After: s1Scene(s1Base), Resolution: d}, s1Base)
		s1Check(t, e)
		if rp == nil {
			t.Fatal("native receipt absent")
		}
		t.Log(arm, b, rp.Diagnosis.Committed, rp.Diagnosis.Cause)
		receipts = append(receipts, map[string]any{"id": id, "sequence": s, "committed": rp.Diagnosis.Committed, "cause": rp.Diagnosis.Cause, "receipt": rp, "fit": fit, "check": check})
		s1Write(t, filepath.Join(dir, "receipts.json"), receipts)
	}
	return receipts
}
func TestSplitInformationBothDirections(t *testing.T) {
	before, after, wal, out := os.Getenv("HORIZON_SPLIT_BEFORE"), os.Getenv("HORIZON_SPLIT_AFTER"), os.Getenv("HORIZON_SPLIT_WAL"), os.Getenv("HORIZON_SPLIT_WORK")
	if before == "" || after == "" || wal == "" || out == "" {
		t.Fatal("isolated fixtures required")
	}
	early, late := l1Load(t, before), l1Load(t, after)
	unchanged := continuationBytes(t, late)
	corpus := htsResumeRequest{Corpus: os.Getenv("HORIZON_SPLIT_CORPUS")}
	lq := htsResumeLoad(t, corpus, "level", "dev0-normal", 0, 1)[0].Encoded.Words
	sq := htsResumeLoad(t, corpus, "square", "dev0-normal", 0, 1)[0].Encoded.Words
	prefix := len(early.brain.BrainState.NResolution.Features)
	a, e := early.brain.SplitResearchAudit(lq, prefix)
	s1Check(t, e)
	b, e := late.brain.SplitResearchAudit(sq, prefix)
	s1Check(t, e)
	tailLevel, e := late.brain.SplitResearchAudit(lq, prefix)
	s1Check(t, e)
	baseLevelInv, e := late.brain.SplitResearchAudit(lq, b.Features)
	s1Check(t, e)
	baseNew, e := late.brain.SplitResearchAudit(splitNewWords, b.Features)
	s1Check(t, e)
	if !a.QueryKnown || !b.QueryKnown || !baseLevelInv.QueryKnown || baseNew.QueryKnown {
		t.Fatal("bad old/new split identity")
	}
	result := map[string]any{"square_path": map[string]any{"from": early.LastSequence(), "to": late.LastSequence(), "before": a, "after": b, "shared_prefix_unchanged": a.SharedPrefixSHA == b.SharedPrefixSHA, "after_level_tail": tailLevel}, "arms": map[string]any{}}
	panels := map[string]any{}
	cohorts := map[string]map[string][]splitRow{}
	for i, name := range []string{"normal", "shifted"} {
		spread := []float64{.50, .78}[i]
		seed := int64(98741000 + 1009*i)
		levels := splitRows(seed, 256, spread, "level", 0)
		squares := splitRows(seed, 256, spread, "square", 0)
		v2 := splitRows(seed, 256, spread, "level", 1)
		masked := slices.Clone(levels)
		for j := range masked {
			masked[j].X = math.Abs(masked[j].X)
		}
		maskedSq := slices.Clone(squares)
		for j := range maskedSq {
			maskedSq[j].X = math.Abs(maskedSq[j].X)
		}
		v0, v1 := splitRead(t, early, levels, lq, ""), splitRead(t, late, levels, lq, "")
		q0, q1 := splitRead(t, early, squares, sq, ""), splitRead(t, late, squares, sq, "")
		vMasked, qMasked := splitRead(t, late, masked, lq, ""), splitRead(t, late, maskedSq, sq, "")
		aliasLvl, signLvl, aliasSq, signedGap := 0, 0, 0, 0.
		for j := 0; j < len(levels); j += 2 {
			if vMasked.Predictions[j] == vMasked.Predictions[j+1] {
				aliasLvl++
			}
			if qMasked.Predictions[j] == qMasked.Predictions[j+1] {
				aliasSq++
			}
			if v1.Predictions[j] < 0 && v1.Predictions[j+1] > 0 {
				signLvl++
			}
			signedGap = math.Max(signedGap, math.Abs(q1.Predictions[j]-q1.Predictions[j+1]))
		}
		panels[name] = map[string]any{"level_before": v0, "level_after_square": v1, "level_drift": splitMax(v0.Predictions, v1.Predictions),
			"square_before": q0, "square_after": q1, "square_signed_pair_max_gap": signedGap, "level_signed_correct_pairs": signLvl,
			"level_masked": vMasked, "square_masked": qMasked, "level_mask_collisions": aliasLvl, "square_mask_collisions": aliasSq,
			"level_new_goal_before_update": splitRead(t, late, v2, lq, "")}
		cohorts[name] = map[string][]splitRow{"old": levels, "new": v2, "square": squares}
	}
	result["panels"] = panels
	s1Write(t, filepath.Join(out, "results.json"), result)
	for _, mode := range []string{"unmarked", "sensor-marked", "separate-route"} {
		if only := os.Getenv("HORIZON_SPLIT_ONLY"); only != "" && only != mode {
			continue
		}
		d := filepath.Join(out, mode)
		s1Check(t, os.Mkdir(d, 0700))
		j := filepath.Join(d, "working.wal")
		l1CurrCopy(t, wal, j)
		state, h := s1Open(t, after, j)
		receipts := splitTrain(t, state, lq, d, mode, mode == "separate-route", 8)
		cp := filepath.Join(d, "final.json")
		s1Check(t, state.Checkpoint(cp))
		s1Check(t, h.Close())
		candidate := l1Load(t, cp)
		inv, e := candidate.brain.SplitResearchAudit(splitNewWords, b.Features)
		s1Check(t, e)
		armsResults := map[string]any{}
		for name, rows := range cohorts {
			l0 := splitRead(t, late, rows["old"], lq, "")
			q0 := splitRead(t, late, rows["square"], sq, "")
			l1 := splitRead(t, candidate, rows["old"], lq, mode)
			l2 := splitRead(t, candidate, rows["new"], lq, mode)
			q1 := splitRead(t, candidate, rows["square"], sq, "")
			armsResults[name] = map[string]any{"old_level": l1, "new_level": l2, "square": q1, "old_level_drift": splitMax(l0.Predictions, l1.Predictions), "square_drift": splitMax(q0.Predictions, q1.Predictions)}
		}
		recorded := map[string]any{"sequence": state.LastSequence(), "inventory": inv, "panels": armsResults, "receipts": receipts, "shared_prefix_unchanged": inv.SharedPrefixSHA == baseLevelInv.SharedPrefixSHA}
		if mode == "separate-route" {
			st, e := os.Stat(j)
			s1Check(t, e)
			replay := executionRecoveryReplay(t, after, j, st.Size())
			if !bytes.Equal(continuationBytes(t, candidate), continuationBytes(t, replay)) {
				t.Fatal("split readout exact replay failed")
			}
			recorded["replay_exact"] = true
		}
		result["arms"].(map[string]any)[mode] = recorded
		s1Write(t, filepath.Join(out, "results.json"), result)
	}
	if !bytes.Equal(unchanged, continuationBytes(t, late)) {
		t.Fatal("source state was mutated")
	}
}

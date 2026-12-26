//go:build horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"bytes"
	"encoding/json"
	"fmt"
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestS2FromZeroPreserveAEL1(t *testing.T) {
	s := longSetup(t)
	original := os.Getenv("S2_ZERO_ORIGINAL")
	bb, e := os.ReadFile(original)
	s1Check(t, e)
	if s1Digest(bb) != "de7f60fd225219df9a68e7bdb97093e0ef335007ae396e4bef013905d45b14f2" {
		t.Fatal("wrong parent checkpoint")
	}
	srcWal := os.Getenv("S2_ZERO_WAL")
	ww, e := os.ReadFile(srcWal)
	s1Check(t, e)
	if s1Digest(ww) != "905566ed8df4aafcb16787aba5f0a76c2831ffcdb5fa6d77b8cc8cac49f28e70" {
		t.Fatal("wrong parent journal")
	}
	dir := os.Getenv("L1_S2_CONTINUATION_OUT")
	dest := func(n string) string { return filepath.Join(dir, n) }
	wal := dest("continuation.wal")
	if _, e := os.Stat(wal); !os.IsNotExist(e) {
		t.Fatal("must not overwrite durable WAL")
	}
	cp := dest("S2-empty-genesis.json")
	reset := s2ZeroPreparation(t, original, cp)
	s1Write(t, dest("isolation.json"), reset)
	l1CurrCopy(t, srcWal, wal)
	r, h := s1Open(t, cp, wal)
	b, o := l1Load(t, original), l1Load(t, cp)
	frozen := continuationBytes(t, b)
	f := sfNativeIDs(t, b, s1Pop(t, os.Getenv("HORIZON_HISTORIC_S1")), s)
	old := csInventory(t, b)
	if r.LastSequence() != 81955 || old["features"] != 48 || old["neural_units"] != 438 {
		t.Fatal("inventory", old)
	}
	zero := l1Load(t, cp)
	earlierL1 := handCompare(t, b, zero, s.Q[:6], s.Corpus, s.Shapes)
	for key, v := range earlierL1 {
		if v != 0 {
			t.Fatal("deactivation affected L1", key, v)
		}
	}
	le, e := os.Create(dest("predictions-sealed.jsonl"))
	s1Check(t, e)
	defer le.Close()
	oe, e := os.Create(dest("actual-outcomes.jsonl"))
	s1Check(t, e)
	defer oe.Close()
	emit := json.NewEncoder(le)
	actual := json.NewEncoder(oe)
	all := map[string]bool{}
	fitData := [][]s2Trial{}
	for stream := 0; stream < 4; stream++ {
		hold := stream > 0
		if stream == 1 {
			s1Check(t, r.Checkpoint(dest("new-S2-81959.json")))
			t.Log("Education stopped before final assessment", r.LastSequence())
		}
		n := 384
		if hold {
			n = 192
		}
		var priorState map[k.NodeID]float64
		var end map[k.NodeID]float64
		var feedback []float64
		var priorOp int
		var rows []s2Trial
		// Independent seeds, never used by earlier education or reports.
		rng := rand.New(rand.NewSource(82914217 + int64(stream)*325363))
		for i := 0; i < n; i++ {
			regime := (i / 96) % 3
			if hold {
				regime = stream - 1
			}
			x := sfDraw(t, f, b, o, 2*i, regime, rng)
			x.Initial = (i/2 + stream) % 2
			if i%12 == 0 {
				priorState, end, feedback = nil, nil, nil
			}
			if end != nil {
				for _, id := range longUnion(f.Pop...) {
					w := .16
					if regime == 2 {
						w = .37
						x.State[id] += (2*rng.Float64() - 1) * .063
					}
					x.State[id] = math.Max(.009, math.Min(1.20, (1-w)*x.State[id]+w*end[id]))
				}
				x.Previous = s1Previous(priorState, f.Pop)
				x.PreviousAction, x.HistoryAction = priorOp, priorOp
				x.History = append([]float64(nil), feedback...)
			}
			a := x.Initial
			pred := sfS1(t, f, b, x, a)
			if !reflect.DeepEqual(pred, sfS1(t, f, r, x, a)) {
				t.Fatal("S1 changed")
			}
			p := s2Pre{Before: x.State, Previous: x.Previous, Action: a, PreviousAction: x.PreviousAction, At: s1Base, Forecast: pred, History: x.History, HistoryAction: x.HistoryAction}
			id := fmt.Sprintf("new-S2-AE-L1-S1-%d-%04d", stream, i)
			pp := s2Input(p, f.Pop)
			enc, e := json.Marshal(pp)
			s1Check(t, e)
			hash := s1Digest(enc)
			if all[hash] {
				t.Fatal("duplicate input across evidence", id)
			}
			all[hash] = true
			before := sfS2(t, f, b, x, a, pred)
			reading, e := r.ReadComposition(pp, s1Base)
			s1Check(t, e)
			if reading.NResolution == nil {
				t.Fatal("S2 query cannot be read", reading.Status)
			}
			if i < 96 && stream == 0 && (reading.Status != "untrained-n-resolution" || reading.NResolution.Value != 0) {
				t.Fatal("old S2 leaked", reading.Status)
			}
			educated := reading.NResolution.Value
			s1Check(t, emit.Encode(map[string]any{"id": id, "stream": stream, "i": i, "regime": regime, "action": a, "hash": hash, "parent": before, "current": educated, "forecast": pred}))
			s1Check(t, le.Sync())
			// The actual operating state is created only after locking both estimates.
			end = sfOperate(t, o, f, x.State, a)
			truth := s1Target(end, f.Pop)
			err := sfAbsolute(pred, truth)
			feedback = []float64{}
			for j, y := range truth {
				feedback = append(feedback, math.Abs(y-pred[j]))
			}
			priorState, priorOp = x.State, a
			s1Check(t, actual.Encode(map[string]any{"id": id, "target": err, "actual": truth}))
			if hold {
				continue
			}
			rows = append(rows, s2Trial{ID: id, Pre: p, AfterAt: s1Base, Actual: truth, Error: err, InputSHA256: hash})
			if len(rows) == 96 {
				block := i / 96
				ex := s2Lesson(block+1, rows[:64], rows[64:], f.Pop, s1Base)
				ex.ID = fmt.Sprintf("S2-from-zero-in-complete-brain-%02d", block)
				ex.EpisodeID, ex.IndependenceGroup = ex.ID, ex.ID
				ex.Source = "same-brain-S2-actual-galat-experience"
				ex.Resolution.Proposal = &k.NMetricProposalConfig{Protocol: k.NMetricBoundedV1, Strategy: k.NMetricCurriculumResearchV1, PreserveShared: true}
				seq, receipt, e := r.LearnCompositionWithDiagnosis(ex, s1Base)
				s1Check(t, e)
				if receipt == nil {
					t.Fatal("missing native diagnosis")
				}
				inv := csInventory(t, r)
				if inv["features"] != 48 || inv["neural_units"] != 438 || inv["temporal_patterns"] != old["temporal_patterns"] {
					t.Fatal("unexpected growth", inv)
				}
				s1Write(t, dest(fmt.Sprintf("block-%d-receipt.json", block)), map[string]any{"seq": seq, "diagnosis": receipt.Diagnosis, "inventory": inv})
				t.Log("lesson", block, seq, receipt.Diagnosis.Committed, receipt.Diagnosis.Cause)
				fitData = append(fitData, rows)
				rows = nil
			}
		}
	}
	s1Write(t, dest("lesson-experiences.json"), fitData)
	if !bytes.Equal(frozen, continuationBytes(t, b)) || r.LastSequence() != 81959 {
		t.Fatal("unexpected source/readout mutation")
	}
	rpt := l1Load(t, dest("new-S2-81959.json"))
	stamp := continuationBytes(t, rpt)
	s1Check(t, h.Close())
	inf, e := os.Stat(wal)
	s1Check(t, e)
	if !bytes.Equal(stamp, continuationBytes(t, r)) || !bytes.Equal(stamp, continuationBytes(t, executionRecoveryReplay(t, cp, wal, inf.Size()))) {
		t.Fatal("restart or causal WAL replay mismatch")
	}
	// Recheck the exact L1 chain panel already used for continuity.
	var cfg struct {
		Goals [2][]k.NodeID `json:"goal_ports"`
		Ports [3][]k.NodeID `json:"private_sign_ports"`
	}
	var panel []struct {
		Input handFrame
		Goal  int
		Arms  map[string]integratedResult
	}
	s1Read(t, filepath.Join(s.Root, "out", "integrated-verified.json"), &cfg)
	s1Read(t, filepath.Join(s.Root, "out", "integrated-trials.json"), &panel)
	if len(panel) != 432 {
		t.Fatal("missing existing L1 panel")
	}
	zeros := longZeroMask(t, s, b)
	exact, oldExact := 0, 0
	for _, v := range panel {
		opts := integratedOptions{Goal: cfg.Goals[v.Goal], Drop: -1, Cap: 14, Zeros: zeros, PrivateSigns: cfg.Ports}
		x, y := integratedRun(t, s, b, s.Q[4], v.Input, opts), integratedRun(t, s, rpt, s.Q[4], v.Input, opts)
		if reflect.DeepEqual(x, y) {
			exact++
		}
		if reflect.DeepEqual(y, v.Arms["trained"]) {
			oldExact++
		}
	}
	rb, ra := e1Retention(t, original, f.Pop), e1Retention(t, dest("new-S2-81959.json"), f.Pop)
	eb, ea := e1Measure(t, original, f.Pop), e1Measure(t, dest("new-S2-81959.json"), f.Pop)
	aeDrift := s1AuditMax(s1AuditValue(t, rb), s1AuditValue(t, ra))
	e1Drift := s1AuditMax(s1AuditValue(t, eb), s1AuditValue(t, ea))
	s1Write(t, dest("AE1-retention.json"), map[string]any{"A_to_D_max_drift": aeDrift, "E1_max_drift": e1Drift, "E1_before": eb.Accuracy, "E1_after": ea.Accuracy})
	l1 := longRetention(t, s, rpt, "new-S2-on-81955")
	s1Write(t, dest("retention.json"), map[string]any{"from": b.LastSequence(), "to": rpt.LastSequence(), "L1_exact_vs_81951": exact, "L1_exact_vs_archive": oldExact, "L1_total": len(panel), "S1_exact_readouts": 3 * 960, "restart_replay_exact": true, "older_L1": l1, "structure_before": old, "deactivation": reset, "A_to_D": aeDrift, "E1": e1Drift, "structure_after": csInventory(t, rpt)})
}

func s2ZeroPreparation(t *testing.T, original, out string) map[string]int {
	snap := s1Snapshot(t, original)
	var brain map[string]json.RawMessage
	s1Check(t, json.Unmarshal(snap.Brain, &brain))
	cut := func(id k.NodeID) bool { return id >= 257 && id <= 260 }
	groupsTouch := func(a [][]k.NodeID) bool {
		for _, g := range a {
			for _, id := range g {
				if cut(id) {
					return true
				}
			}
		}
		return false
	}
	counts := map[string]int{}
	filter := func(key string, remove func(json.RawMessage) bool) {
		var cols []json.RawMessage
		s1Check(t, json.Unmarshal(brain[key], &cols))
		keep := []json.RawMessage{}
		for _, v := range cols {
			if remove(v) {
				counts[key]++
			} else {
				keep = append(keep, v)
			}
		}
		raw, e := json.Marshal(keep)
		s1Check(t, e)
		brain[key] = raw
	}
	filter("synapses", func(b json.RawMessage) bool {
		var v struct {
			S k.NodeID `json:"source_id"`
			T k.NodeID `json:"target_id"`
		}
		s1Check(t, json.Unmarshal(b, &v))
		return cut(v.S) || cut(v.T)
	})
	filter("temporal_patterns", func(b json.RawMessage) bool {
		var p k.PatternSynapse
		s1Check(t, json.Unmarshal(b, &p))
		if cut(p.Result) || groupsTouch([][]k.NodeID{p.Members}) {
			return true
		}
		for _, a := range p.Sequence {
			if cut(a.NodeID) {
				return true
			}
		}
		for _, a := range p.Context {
			if cut(a.NodeID) {
				return true
			}
		}
		return p.Observation != nil && (groupsTouch(p.Observation.Stimulus) || groupsTouch(p.Observation.Context) || groupsTouch(p.Observation.Data))
	})
	var nr k.NResolutionState
	s1Check(t, json.Unmarshal(brain["n_resolution"], &nr))
	keep := []k.NWitness{}
	for _, a := range nr.Witnesses {
		if groupsTouch([][]k.NodeID{a.Query}) {
			counts["witnesses"]++
		} else {
			keep = append(keep, a)
		}
	}
	nr.Witnesses = keep
	heads := []k.NHeadTopology{}
	for _, x := range nr.Heads {
		if groupsTouch([][]k.NodeID{x.Query}) {
			counts["heads"]++
		} else {
			heads = append(heads, x)
		}
	}
	nr.Heads = heads
	if groupsTouch([][]k.NodeID{nr.Last.Query}) {
		nr.Last = k.NDiagnosis{}
	}
	bb, e := json.Marshal(nr)
	s1Check(t, e)
	brain["n_resolution"] = bb
	bb, e = json.Marshal(brain)
	s1Check(t, e)
	snap.Brain = bb
	snap.Checksum, e = checkpointChecksumForSchema(snap)
	s1Check(t, e)
	bb, e = json.Marshal(snap)
	s1Check(t, e)
	s1Check(t, os.WriteFile(out, bb, 0600))
	if counts["heads"] != 1 || counts["synapses"] == 0 || counts["witnesses"] == 0 {
		t.Fatal("incomplete S2 isolation", counts)
	}
	return counts
}

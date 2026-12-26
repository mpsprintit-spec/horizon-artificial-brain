//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestHorizonHeatInputRoundtrip(t *testing.T) {
	_, parentPath, out := heatPaths(t)
	beforeB := os.Getenv("HORIZON_HEAT_RECONSTRUCTED_B")
	if beforeB == "" {
		t.Skip("explicit reconstructed B input required")
	}
	info := map[string]any{}
	for name, path := range map[string]string{"parent": parentPath, "restored_B": beforeB} {
		branch := l1Load(t, path)
		raw, err := os.ReadFile(path)
		s1Check(t, err)
		info[name] = map[string]any{
			"digest": s1Digest(raw), "bytes": len(raw), "sequence": branch.LastSequence(),
			"identity": BrainIdentity, "features": len(branch.brain.BrainState.NResolution.Features),
			"heads": len(branch.brain.BrainState.NResolution.Heads),
		}
	}
	s1Write(t, filepath.Join(out, "source-inputs.json"), info)
}

func TestHorizonHeatJournalRecovery(t *testing.T) {
	_, parentPath, out := heatPaths(t)
	var cut struct{ Selected, Executed int }
	s1Read(t, filepath.Join(out, "education.json"), &cut)
	saved := map[string]any{}
	for _, arm := range []string{"factual", "exposure", "swapped"} {
		checkpoint := filepath.Join(out, fmt.Sprintf("%s-%03d.json", arm, cut.Selected))
		incumbent := l1Load(t, checkpoint)
		replayed := l1Load(t, parentPath)
		first := replayed.LastSequence() + 1
		events, err := readEventSegment(filepath.Join(out, arm+".wal"), first)
		s1Check(t, err)
		events = slices.DeleteFunc(events, func(e LoggedEvent) bool { return e.Sequence > incumbent.LastSequence() })
		s1Check(t, replayEventLogFromSequence(replayed, events, first))
		left, err := incumbent.CompositionStatus()
		s1Check(t, err)
		right, err := replayed.CompositionStatus()
		s1Check(t, err)
		incumbentHash := u2Snapshot(t, incumbent)
		replayHash := u2Snapshot(t, replayed)
		if incumbentHash != replayHash || k.NativeDigest(left) != k.NativeDigest(right) ||
			k.NativeDigest(incumbent.processedEvents) != k.NativeDigest(replayed.processedEvents) {
			t.Fatal("replayed state differs from standalone checkpoint", arm, incumbentHash, replayHash)
		}
		saved[arm] = map[string]any{"state_sha256": replayHash, "events": len(events), "sequence": replayed.LastSequence()}
	}
	s1Write(t, filepath.Join(out, "journal-recovery.json"), saved)
}

func TestHorizonHeatRetentionAtNativeTime(t *testing.T) {
	_, parent, out := heatPaths(t)
	var selection struct{ Selected, Executed int }
	s1Read(t, filepath.Join(out, "education.json"), &selection)
	path := filepath.Join(out, fmt.Sprintf("factual-%03d.json", selection.Selected))
	at := heatEvaluationAt.Add(24 * time.Hour)
	cases := interactionHistoryPanel(t)
	result := filepath.Join(out, "clock-aligned-retention")
	s1Check(t, os.MkdirAll(result, 0700))
	for _, probe := range []struct {
		name, path string
		at         time.Time
	}{
		{"parent", parent, heatEvaluationAt},
		{"factual", path, heatEvaluationAt},
		{"delayed-parent", filepath.Join(out, "delayed-parent.json"), at.Add(time.Second)},
		{"delayed-factual", filepath.Join(out, "delayed-factual.json"), at.Add(time.Second)},
	} {
		branch := l1Load(t, probe.path)
		interactionHistory(t, branch, u2Env(t, branch), probe.at, cases, result, probe.name)
	}
}

func BenchmarkHorizonHeatLearning(b *testing.B) {
	_, parentPath, out := heatPaths(b)
	snapshot, err := readCheckpointForTest(parentPath)
	if err != nil {
		b.Fatal(err)
	}
	events, err := readEventSegment(filepath.Join(out, "factual.wal"), snapshot.Sequence+1)
	if err != nil {
		b.Fatal(err)
	}
	if len(events) < 2 {
		b.Fatal("factual journal must include two late-stage learning commands")
	}
	lessons := events[len(events)-2:]
	for _, event := range lessons {
		if event.Type != EventTypeCompositionExposure || event.CompositionExposure == nil {
			b.Fatal("last factual batch is missing a native composition lesson")
		}
	}
	setup := events[:len(events)-2]
	b.ReportAllocs()
	b.StopTimer()
	for i := 0; i < b.N; i++ {
		r := NewBrainRuntime(k.NewBrain())
		if err := r.RestoreCheckpoint(parentPath); err != nil {
			b.Fatal(err)
		}
		if err := replayEventLogFromSequence(r, setup, r.LastSequence()+1); err != nil {
			b.Fatal(err)
		}
		b.StartTimer()
		for _, e := range lessons {
			if _, receipt, err := r.LearnCompositionWithDiagnosis(*e.CompositionExposure, e.Timestamp); err != nil || receipt == nil {
				b.Fatalf("learning benchmark failed: %v", err)
			}
		}
		b.StopTimer()
	}
}

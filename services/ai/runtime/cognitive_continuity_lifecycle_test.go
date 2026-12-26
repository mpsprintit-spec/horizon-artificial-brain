//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

func TestHorizonCognitiveContinuityLifecycle(t *testing.T) {
	root, native, out := os.Getenv("HORIZON_CONTINUITY_PACKAGE"), os.Getenv("HORIZON_CONTINUITY_OUT"), os.Getenv("HORIZON_CONTINUITY_LIFECYCLE")
	if root == "" || native == "" || out == "" {
		t.Skip("requires passed native panel and output directory")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			t.Parallel()
			dir := filepath.Join(out, brain)
			s1Check(t, os.MkdirAll(dir, 0700))
			parent := filepath.Join(native, brain, "final.json")
			r := uncaLoad(t, parent)
			var expected struct{ Measurements []k.NodeID }
			s1Read(t, filepath.Join(root, "evidence/scoped", brain, "repeated.json"), &expected)
			walPath := filepath.Join(dir, "lifecycle.wal")
			wal := creditOpen(t, walPath, r)
			at := r.nowLocked().Add(time.Second)
			cue, _ := continuityFrames(continuityLessons[1], "lifecycle-change", "D", at)
			idtObservation(t, r, cue)
			r.SetClock(NewFixedClock(at))
			changed, err := r.CognitiveThink(2)
			s1Check(t, err)
			if changed.ThoughtAssessment != nil && slices.Equal(changed.ThoughtAssessment.NodeIDs, expected.Measurements) {
				t.Error("new episode used old cue continuation")
			}
			contextPath := filepath.Join(dir, "context.json")
			discoveryCheckpoint(t, r, contextPath, at)

			at = at.Add(24 * time.Hour)
			r.SetClock(NewFixedClock(at))
			stale, err := r.CognitiveThink(2)
			s1Check(t, err)
			if stale.ThoughtAssessment != nil || r.activation.SnapshotState().ThoughtContinuation != nil {
				t.Error("internal continuation outlived real cue eligibility")
			}
			dayPath := filepath.Join(dir, "day.json")
			discoveryCheckpoint(t, r, dayPath, at)

			at = at.Add(time.Second)
			cue, _ = continuityFrames(continuityLessons[0], "lifecycle-return", "D", at)
			idtObservation(t, r, cue)
			r.SetClock(NewFixedClock(at))
			returned, err := r.CognitiveThink(2)
			s1Check(t, err)
			if returned.ThoughtAssessment == nil || !slices.Equal(returned.ThoughtAssessment.NodeIDs, expected.Measurements) {
				t.Errorf("knowledge was unavailable after a new cue at 24h: %+v", returned.ThoughtAssessment)
			}
			resumedPath := filepath.Join(dir, "returned.json")
			discoveryCheckpoint(t, r, resumedPath, at)
			r.SetEventLog(nil)
			s1Check(t, wal.Close())
			s1Write(t, filepath.Join(dir, "lifecycle.json"), map[string]any{
				"context": changed.ThoughtAssessment, "24h_without_cue": stale.ThoughtAssessment, "24h_new_cue": returned.ThoughtAssessment,
				"replay_context": phase2Replay(t, parent, contextPath, walPath), "replay_day": phase2Replay(t, parent, dayPath, walPath),
				"replay_returned": phase2Replay(t, parent, resumedPath, walPath),
			})
		})
	}
}

func TestHorizonCognitiveContinuityPackageSmoke(t *testing.T) {
	root := os.Getenv("HORIZON_CONTINUITY_PACKAGE")
	if root == "" {
		t.Skip("requires archived parent checkpoint")
	}
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			t.Parallel()
			fixture := filepath.Join(root, "evidence/scoped", brain)
			var expected struct{ Measurements []k.NodeID }
			s1Read(t, filepath.Join(fixture, "repeated.json"), &expected)
			r := uncaLoad(t, filepath.Join(fixture, "repeated-final.json"))
			at := r.nowLocked().Add(time.Second)
			cue, _ := continuityFrames(continuityLessons[0], "package-smoke", "D", at)
			idtObservation(t, r, cue)
			r.SetClock(NewFixedClock(at))
			first, err := r.CognitiveThink(1)
			s1Check(t, err)
			if first.ThoughtAssessment == nil || len(first.ThoughtAssessment.NodeIDs) == 0 {
				t.Fatal("first step did not select a population")
			}
			// The caller owns the detached assessment and cannot edit the
			// neural population retained for the next thought.
			first.ThoughtAssessment.NodeIDs[0] = 0
			got, err := r.CognitiveThink(1)
			s1Check(t, err)
			if got.ThoughtAssessment == nil || !slices.Equal(got.ThoughtAssessment.NodeIDs, expected.Measurements) {
				t.Fatalf("did not select full continuation: %+v", got.ThoughtAssessment)
			}
		})
	}
}

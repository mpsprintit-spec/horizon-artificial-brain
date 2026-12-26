//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func TestHorizonEndToEndLegacyThoughtReplay(t *testing.T) {
	archive, out := os.Getenv("HORIZON_PHASE4_INPUT"), os.Getenv("HORIZON_PHASE4_LEGACY_OUT")
	if archive == "" || out == "" {
		t.Skip("requires the verified d9e52e1 snapshots and journal")
	}
	s1Check(t, os.MkdirAll(out, 0700))
	for _, brain := range []string{"raw", "edge"} {
		t.Run(brain, func(t *testing.T) {
			t.Parallel()
			parent := filepath.Join(archive, "evidence", "held", brain, "educated.json")
			revision := filepath.Join(archive, "evidence", "revision", brain)
			result := phase2Replay(t, parent, filepath.Join(revision, "revised-final.json"), filepath.Join(revision, "scoped-same-field.wal"))
			s1Write(t, filepath.Join(out, brain+".json"), result)
		})
	}
}

func TestHorizonEndToEndCorrectionLifecycle(t *testing.T) {
	base, out := os.Getenv("HORIZON_PHASE4_SENSOR_PARENT"), os.Getenv("HORIZON_PHASE4_TIME_OUT")
	if base == "" || out == "" {
		t.Skip("requires the corrected checkpoint")
	}
	for _, variant := range []string{"raw", "edge"} {
		t.Run(variant, func(t *testing.T) {
			dir := filepath.Join(out, variant)
			source := filepath.Join(base, variant, "revised-final.json")
			s1Check(t, os.MkdirAll(dir, 0700))
			var fixture struct{ Populations map[string][]k.NodeID }
			s1Read(t, filepath.Join(base, variant, "scoped-same-field.json"), &fixture)
			brain := uncaLoad(t, source)
			walPath := filepath.Join(dir, "correction-lifecycle.wal")
			wal := creditOpen(t, walPath, brain)
			at := brain.nowLocked()
			rows := make(map[string]any)
			points := []struct {
				name, expected string
				field          SensorField
			}{
				{"immediate", "E", idtField("initial", "revision-diagnostic/initial", .7)},
				{"context", "F", idtField("other-initial", "revision-diagnostic/other-initial", .7)},
				{"after-context", "E", idtField("initial", "revision-diagnostic/initial", .7)},
				{"after-day", "E", idtField("initial", "revision-diagnostic/initial", .7)},
			}
			for _, point := range points {
				at = at.Add(time.Second)
				if point.name == "after-day" {
					at = at.Add(24 * time.Hour)
				}
				read := continuityRevisionRead(t, brain, at, "phase4-correction-"+point.name, point.field)
				read["expected"] = fixture.Populations[point.expected]
				read["pass"] = slices.Equal(read["answer"].([]k.NodeID), fixture.Populations[point.expected])
				rows[point.name] = read
				discoveryCheckpoint(t, brain, filepath.Join(dir, point.name+".json"), at)
			}
			brain.SetEventLog(nil)
			s1Check(t, wal.Close())
			s1Write(t, filepath.Join(dir, "reads.json"), rows)
			replays := make(map[string]any)
			for _, point := range points {
				replays[point.name] = phase2Replay(t, source, filepath.Join(dir, point.name+".json"), walPath)
			}
			s1Write(t, filepath.Join(dir, "replay.json"), replays)
		})
	}
}

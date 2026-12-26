//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"fmt"
	"os"
	"path/filepath"
	goruntime "runtime"
	"testing"
	"time"
)

func TestHorizonCognitiveContinuityPerf(t *testing.T) {
	root, out, brain := os.Getenv("HORIZON_CONTINUITY_PACKAGE"), os.Getenv("HORIZON_CONTINUITY_PERF"), os.Getenv("HORIZON_CONTINUITY_BRAIN")
	if root == "" || out == "" || brain == "" {
		t.Skip("requires package and performance output file")
	}
	r := uncaLoad(t, filepath.Join(root, "evidence/scoped", brain, "repeated-final.json"))
	at := r.nowLocked()
	var rows []map[string]any
	for i := 0; i < 6; i++ {
		for _, cycles := range []int{1, 2, 4, 8} {
			at = at.Add(time.Millisecond)
			sensor, _ := continuityFrames(continuityLessons[0], fmt.Sprintf("perf-%d-%d", i, cycles), "D", at)
			idtObservation(t, r, sensor)
			r.SetClock(NewFixedClock(at))
			first := r.activation.Microsteps()
			var before, after goruntime.MemStats
			goruntime.ReadMemStats(&before)
			start := time.Now()
			res, err := r.CognitiveThink(cycles)
			elapsed := time.Since(start)
			s1Check(t, err)
			goruntime.ReadMemStats(&after)
			rows = append(rows, map[string]any{"replicate": i, "cycles": cycles,
				"latency_ns": elapsed.Nanoseconds(), "alloc_bytes": after.TotalAlloc - before.TotalAlloc,
				"alloc_count": after.Mallocs - before.Mallocs, "microsteps": r.activation.Microsteps() - first,
				"active_nodes": len(res.Activations), "predicted_nodes": len(res.Prediction.State),
				"pattern_index_size": len(r.brain.Patterns.All())})
		}
	}
	s1Write(t, out, rows)
}

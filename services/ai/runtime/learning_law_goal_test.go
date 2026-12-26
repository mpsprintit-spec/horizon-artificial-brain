//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training && horizon_native_credit_integration

package runtime

import (
	"os"
	"path/filepath"
	"testing"
)

func TestHorizonLearningLawGoalRetention(t *testing.T) {
	parent, out := os.Getenv("HORIZON_LAW_GOAL_PARENT"), os.Getenv("HORIZON_LAW_GOAL_OUT")
	if parent == "" || out == "" {
		t.Skip("requires restored Goal panel checkpoint")
	}
	s1Check(t, os.MkdirAll(out, 0700))
	ctGoalPanel(t, uncaLoad(t, parent), filepath.Join(out, "goal.json"))
}

//go:build horizon_universal_credit_experiment && horizon_block_experiment && horizon_retina_stream && horizon_s2r2 && horizon_direct_handoff && horizon_branch_route_training

package runtime

import (
	"encoding/json"
	a "github.com/project-horizon/horizon-core/services/ai/activation"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func TestDCConvergence(t *testing.T) {
	root, out := os.Getenv("UNCA_ARCHIVED_OUT"), os.Getenv("DC_OUT")
	if root == "" || out == "" {
		t.Skip("needs inputs")
	}
	for _, fixture := range []string{"raw", "edge"} {
		r := l1Load(t, filepath.Join(root, fixture+"-calibration.json"))
		wal, err := readEventSegment(filepath.Join(root, fixture+"-arm-0.wal"), r.LastSequence()+1)
		s1Check(t, err)
		id := wal[0].Event.ID
		d := a.NewConvergingTrace(id)
		base := dcProbe(t, fixture, wal, d, nil)
		uses, ok := d.JointPrediction()
		if !ok {
			t.Fatal("incomplete")
		}
		f, err := os.Create(filepath.Join(out, fixture+".jsonl"))
		s1Check(t, err)
		enc := json.NewEncoder(f)
		s1Check(t, enc.Encode(map[string]any{"base": base, "uses": uses}))
		n := 0
		for key := -1; ; key-- {
			g, ok := d.Groups[key]
			if !ok {
				break
			}
			if len(g.Members) < 2 {
				continue
			}
			n++
			oracle := a.NewDCTrace(id, false, nil)
			oracle.Cuts = map[a.DCAddress]a.DCMode{}
			for _, j := range g.Members {
				oracle.Cuts[d.Events[j-1].Address] = g.Mode
			}
			alt := dcProbe(t, fixture, wal, oracle, nil)
			s1Check(t, enc.Encode(map[string]any{"other": alt, "key": key, "group": g}))
			if len(d.Events) != len(oracle.Events) {
				t.Fatal("event support changed")
			}
			for j, p := range d.Events {
				q := oracle.Events[j]
				if p.Address != q.Address {
					t.Fatal("time drift")
				}
				if p.Address.Phase != "prediction" {
					continue
				}
				if math.Abs(p.Signed.V-q.Signed.V-p.Signed.D[key]) > 1e-10 || math.Abs(p.Confidence.V-q.Confidence.V-p.Confidence.D[key]) > 1e-10 {
					t.Fatal("joint prediction mismatch")
				}
			}
		}
		s1Check(t, f.Close())
		t.Logf("%s joint tests=%d uses=%d", fixture, n, len(uses))
	}
}

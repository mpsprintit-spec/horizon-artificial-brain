package knowledge

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestMembershipWindow(t *testing.T) {
	path := filepath.Join(t.TempDir(), "growth.json")
	var rows []any
	for _, mode := range []string{"stable", "rotate", "tiny", "reverse", "tie", "partial"} {
		b := NewBrain()
		ids := []NodeID{}
		for i := 0; i < 24; i++ {
			ids = append(ids, b.Store(fmt.Sprint("source", i)).ID)
		}
		dst := b.Store("destination").ID
		for j := 0; j < 129; j++ {
			m := map[NodeID]float64{}
			for i := 0; i < 12; i++ {
				a := i
				w := 1.
				switch mode {
				case "stable":
					if i >= 8 {
						continue
					}
				case "rotate":
					if i >= 8 {
						continue
					}
					a = (i + 4*j) % 24
				case "partial":
					if i >= 8 {
						continue
					}
					a = (i + 1*j) % 24
				case "tiny":
					w -= 1e-12 * float64((i+j)%12)
				case "reverse":
					w -= 1e-12 * float64((11-i+j)%12)
				}
				m[ids[a]] = w
			}
			if j == 128 {
				for _, id := range ids {
					m[id] = 1
				}
			}
			b.ConnectPopulationAt(m, []NodeID{dst, dst}, .95, .95, time.Unix(1800000000+int64(j), 0))
			count, active := 0, 0
			var freq int64
			weight := 0.
			var roles []int
			for i, id := range ids {
				if s := b.Registry.GetByID(id).FindDynamicSynapse(dst, false); s != nil {
					roles = append(roles, i)
					count++
					if m[id] > 0 {
						active++
					}
					freq += s.Dynamic.Frequency
					weight += s.Weight
				}
			}
			if j < 128 && active > 8 {
				t.Fatal(mode, active)
			}
			rows = append(rows, map[string]any{"mode": mode, "step": j + 1, "active": active, "union": count, "freq": freq, "sum": weight, "roles": roles})
		}
	}
	data, e := json.Marshal(rows)
	if e != nil {
		t.Fatal(e)
	}
	if e = os.WriteFile(path, data, 0600); e != nil {
		t.Fatal(e)
	}
}

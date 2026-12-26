package runtime

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"

	k "github.com/project-horizon/horizon-core/services/ai/knowledge"
)

// The continuation artifact is the exact authenticated raw research checkpoint,
// not a trained answer model, a graph export, or a second serving Brain.
// Keep its digest pinned independently of the manifest. Production journal
// activation is a separate contract; a detached checkpoint is not its WAL.
func TestPackagedIntegratedBrain(t *testing.T) {
	const checkpointSHA = "8812a0bc1856a51927133af5623fa4d49244689576351f2261087b410a83dc85"
	const gzipSHA = "634dd8d425d840f7567faf34dc5fc44f9e3e49e856b6904ea91611fddc40b8da"
	const sequence = 89689
	const size = 32922000
	dir := filepath.Join("..", "checkpoints")
	read := func(name string) []byte {
		t.Helper()
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		return data
	}
	check := func(data []byte, want string) {
		t.Helper()
		digest := sha256.Sum256(data)
		if hex.EncodeToString(digest[:]) != want {
			t.Fatal("packaged Brain digest mismatch")
		}
	}
	compressed := read("horizon-brain-89689.json.gz")
	check(compressed, gzipSHA)
	z, err := gzip.NewReader(bytes.NewReader(compressed))
	if err != nil {
		t.Fatal(err)
	}
	data, err := io.ReadAll(io.LimitReader(z, size+1))
	if err != nil || len(data) != size {
		t.Fatalf("invalid checkpoint length %d: %v", len(data), err)
	}
	if err = z.Close(); err != nil {
		t.Fatal(err)
	}
	check(data, checkpointSHA)
	var manifest struct {
		Identity    string    `json:"brain_identity"`
		Sequence    uint64    `json:"sequence"`
		Timestamp   time.Time `json:"timestamp"`
		Checkpoint  string    `json:"checkpoint_sha256"`
		GZIP        string    `json:"gzip_sha256"`
		RecallCases []struct {
			Case     string
			Cue      []k.NodeID
			Expected []k.NodeID
		} `json:"recall_cases"`
	}
	if err = json.Unmarshal(read("horizon-brain-89689.manifest.json"), &manifest); err != nil {
		t.Fatal(err)
	}
	if manifest.Identity != BrainIdentity || manifest.Sequence != sequence || manifest.Checkpoint != checkpointSHA || manifest.GZIP != gzipSHA || len(manifest.RecallCases) != 8 || manifest.Timestamp.IsZero() {
		t.Fatal("packaged Brain manifest mismatch")
	}
	path := filepath.Join(t.TempDir(), "brain.json")
	if err = os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	r := NewBrainRuntime(k.NewBrain())
	if err = r.RestoreCheckpoint(path); err != nil {
		t.Fatal(err)
	}
	if r.LastSequence() != sequence {
		t.Fatal("packaged Brain sequence mismatch")
	}
	r.SetClock(NewFixedClock(manifest.Timestamp))
	if err = r.Checkpoint(path); err != nil {
		t.Fatal(err)
	}
	restored, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(restored, data) {
		t.Fatal("default runtime changed the authenticated Brain", err)
	}
	now := manifest.Timestamp
	seen := map[string]bool{}
	for _, c := range manifest.RecallCases {
		if c.Case == "" || seen[c.Case] || len(c.Cue) == 0 || len(c.Expected) == 0 {
			t.Fatal("missing or repeated recall case")
		}
		seen[c.Case] = true
		now = now.Add(time.Millisecond)
		r.SetClock(NewFixedClock(now))
		id := c.Case + "held"
		_, err = r.CognitiveProcess(Event{ID: id, EpisodeID: id, Timestamp: now, ResetContext: true, Cycles: 1, NeuralTrace: &k.ObservationTrace{Stimulus: [][]k.NodeID{c.Cue}}})
		if err != nil {
			t.Fatal(err)
		}
		now = now.Add(time.Millisecond)
		r.SetClock(NewFixedClock(now))
		thought, err := r.CognitiveThink(2)
		if err != nil || thought.ThoughtAssessment == nil || !slices.Equal(thought.ThoughtAssessment.NodeIDs, c.Expected) {
			t.Fatalf("packaged Brain corrected recall %s failed: %v", c.Case, err)
		}
	}
	t.Log("exact checkpoint restore and corrected recall: 8/8")
}

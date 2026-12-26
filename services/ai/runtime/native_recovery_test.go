package runtime

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"
)

type executionRecoverySpec struct {
	Name            string
	Checkpoint      string
	Predecessor     string
	WAL             string
	Persistence     string
	Continued       string
	SourceWALSHA256 string
	SourceWALBytes  int64
}

func executionRecoveryHash(t *testing.T, path string) (int64, string) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	h := sha256.New()
	size, err := io.Copy(h, f)
	if err != nil {
		t.Fatal(err)
	}
	return size, hex.EncodeToString(h.Sum(nil))
}

func executionRecoverySnapshot(t *testing.T, path string) BrainSnapshot {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var snapshot BrainSnapshot
	if err := json.Unmarshal(raw, &snapshot); err != nil {
		t.Fatal(err)
	}
	return snapshot
}

func executionRecoveryPrefix(t *testing.T, path string, size int64) string {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.CopyN(h, f, size); err != nil {
		t.Fatal(err)
	}
	return hex.EncodeToString(h.Sum(nil))
}

func executionRecoveryReplay(t *testing.T, checkpoint, wal string, size int64) *BrainRuntime {
	t.Helper()
	dir := t.TempDir()
	logPath := filepath.Join(dir, "events.jsonl")
	src, err := os.Open(wal)
	if err != nil {
		t.Fatal(err)
	}
	dst, err := os.Create(logPath)
	if err != nil {
		src.Close()
		t.Fatal(err)
	}
	n, copyErr := io.CopyN(dst, src, size)
	srcErr, dstErr := src.Close(), dst.Close()
	if copyErr != nil || srcErr != nil || dstErr != nil || n != size {
		t.Fatalf("copy WAL for private runtime: %d of %d: %v %v %v", n, size, copyErr, srcErr, dstErr)
	}
	log, err := OpenEventLog(logPath)
	if err != nil {
		t.Fatal(err)
	}
	recovered, restoreErr := RebuildRuntimeFromCheckpointAndJournal(log, checkpoint)
	closeErr := log.Close()
	if restoreErr != nil || closeErr != nil {
		t.Fatalf("native recovery: %v %v", restoreErr, closeErr)
	}
	return recovered
}

// TestHorizonExecutionRecovery only restores and replays already committed events.
func TestHorizonExecutionRecovery(t *testing.T) {
	specPath, resultPath := os.Getenv("HORIZON_RECOVERY_CASE"), os.Getenv("HORIZON_RECOVERY_RESULT")
	if specPath == "" || resultPath == "" {
		t.Fatal("recovery case and output paths are required")
	}
	raw, err := os.ReadFile(specPath)
	if err != nil {
		t.Fatal(err)
	}
	var spec executionRecoverySpec
	if err := json.Unmarshal(raw, &spec); err != nil {
		t.Fatal(err)
	}
	target := executionRecoverySnapshot(t, spec.Checkpoint)
	anchor := executionRecoverySnapshot(t, spec.Predecessor)
	if anchor.Sequence >= target.Sequence {
		t.Fatalf("empty replay: predecessor %d, target %d", anchor.Sequence, target.Sequence)
	}
	expected := continuationBytes(t, orderedFixtureClone(t, spec.Checkpoint))
	checkpointBytes, checkpointSHA := executionRecoveryHash(t, spec.Checkpoint)
	anchorBytes, anchorSHA := executionRecoveryHash(t, spec.Predecessor)
	walBytes, walSHA := executionRecoveryHash(t, spec.WAL)
	prefixBytes, prefixSHA := walBytes, walSHA
	if spec.Persistence != "" {
		var boundary struct {
			Bytes int64  `json:"through_final_WAL_bytes"`
			Hash  string `json:"through_final_WAL_sha256"`
		}
		data, err := os.ReadFile(spec.Persistence)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(data, &boundary); err != nil {
			t.Fatal(err)
		}
		if boundary.Bytes <= 0 || boundary.Bytes >= walBytes {
			t.Fatalf("invalid final WAL boundary %d of %d", boundary.Bytes, walBytes)
		}
		if got := executionRecoveryPrefix(t, spec.WAL, boundary.Bytes); got != boundary.Hash {
			t.Fatalf("final WAL prefix SHA-256: got %s expected %s", got, boundary.Hash)
		}
		prefixBytes, prefixSHA = boundary.Bytes, boundary.Hash
	}
	if spec.SourceWALBytes > 0 {
		if spec.SourceWALBytes >= prefixBytes || executionRecoveryPrefix(t, spec.WAL, spec.SourceWALBytes) != spec.SourceWALSHA256 {
			t.Fatal("historical WAL bytes differ from authenticated predecessor's full WAL")
		}
	}
	started := time.Now()
	restored := executionRecoveryReplay(t, spec.Checkpoint, spec.WAL, prefixBytes)
	if restored.LastSequence() != target.Sequence || !bytes.Equal(continuationBytes(t, restored), expected) {
		t.Fatalf("restart differs at sequence %d", restored.LastSequence())
	}
	restoreSeconds := time.Since(started).Seconds()
	started = time.Now()
	replayed := executionRecoveryReplay(t, spec.Predecessor, spec.WAL, prefixBytes)
	if replayed.LastSequence() != target.Sequence || !bytes.Equal(continuationBytes(t, replayed), expected) {
		t.Fatalf("replay from %d differs at %d", anchor.Sequence, replayed.LastSequence())
	}
	exactSeconds := time.Since(started).Seconds()
	h := sha256.Sum256(expected)
	result := map[string]any{
		"case": spec.Name, "status": "PASS", "sequence": target.Sequence,
		"brain_identity": target.BrainIdentity, "schema_version": target.SchemaVersion,
		"native_checksum": target.Checksum, "checkpoint_sha256": checkpointSHA,
		"checkpoint_bytes": checkpointBytes, "journal_anchor": target.JournalPrefixHash,
		"predecessor_sequence": anchor.Sequence, "predecessor_sha256": anchorSHA,
		"predecessor_bytes": anchorBytes, "wal_bytes": walBytes, "wal_sha256": walSHA,
		"through_final_wal_bytes": prefixBytes, "through_final_wal_sha256": prefixSHA,
		"restored_state_sha256": hex.EncodeToString(h[:]), "native_restore_pass": true,
		"exact_suffix_replay_pass": true, "suffix_event_count": target.Sequence - anchor.Sequence,
		"restore_seconds": restoreSeconds, "suffix_replay_seconds": exactSeconds,
		"training_performed": false,
	}
	if spec.Continued != "" {
		want := executionRecoverySnapshot(t, spec.Continued)
		if want.Sequence <= target.Sequence {
			t.Fatal("continued checkpoint is not after the final checkpoint")
		}
		r := executionRecoveryReplay(t, spec.Checkpoint, spec.WAL, walBytes)
		gotState := continuationBytes(t, r)
		wantState := continuationBytes(t, orderedFixtureClone(t, spec.Continued))
		if r.LastSequence() != want.Sequence || !bytes.Equal(gotState, wantState) {
			t.Fatalf("recorded continuation does not match at %d", r.LastSequence())
		}
		full := executionRecoveryReplay(t, spec.Predecessor, spec.WAL, walBytes)
		if full.LastSequence() != want.Sequence || !bytes.Equal(continuationBytes(t, full), wantState) {
			t.Fatalf("replay of full original WAL from %d differs at %d", anchor.Sequence, full.LastSequence())
		}
		_, continuedSHA := executionRecoveryHash(t, spec.Continued)
		result["continued_checkpoint_sha256"] = continuedSHA
		result["continued_sequence"] = want.Sequence
		result["exact_saved_continuation_pass"] = true
		result["exact_full_wal_from_predecessor_pass"] = true
	}
	_, readbackCheckpointSHA := executionRecoveryHash(t, spec.Checkpoint)
	_, readbackWALSHA := executionRecoveryHash(t, spec.WAL)
	_, readbackAnchorSHA := executionRecoveryHash(t, spec.Predecessor)
	if readbackCheckpointSHA != checkpointSHA || readbackWALSHA != walSHA || readbackAnchorSHA != anchorSHA {
		t.Fatal("input bytes changed during recovery")
	}
	result["inputs_unchanged"] = true
	data, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(resultPath, append(data, '\n'), 0600); err != nil {
		t.Fatal(err)
	}
}

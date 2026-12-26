"""Package native checkpoints losslessly, with reproducible hashes."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def sha(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="execution root with results/, candidates/ and starts/")
    parser.add_argument("package", type=Path, help="fresh flat research package directory")
    parser.add_argument("phase1", type=Path, help="verified Discovery Phase I package")
    args = parser.parse_args()
    work, package = args.work.resolve(), args.package.resolve()
    package.mkdir(exist_ok=False, parents=True)
    manifest = {}

    def checkpoint(label, src, ref=None):
        assert src.is_file(), src
        compressed = "checkpoints/" + label + (".delta.zst" if ref else ".zst")
        dest = package / compressed
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["zstd", "-q", "-T1", "-9"]
        if ref:
            cmd.append(f"--patch-from={ref[1]}")
        subprocess.run([*cmd, str(src), "-o", str(dest)], check=True)
        manifest[label] = dict(sha256=sha(src), bytes=src.stat().st_size,
                               compressed=compressed, reference=ref[0] if ref else None)

    results = work / "results"
    for src in sorted(results.rglob("*")):
        if not src.is_file() or src.is_symlink():
            continue
        rel = src.relative_to(results)
        if rel.parts[0] not in ("raw", "edge", "historical") or src.name.endswith(".writer.lock"):
            continue
        if src.name == "final.json" or src.name in ("context.json", "delayed.json"):
            continue
        dest = package / "evidence" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)

    for brain in ("raw", "edge"):
        start = work / "starts" / f"{brain}.json"
        parent = work / "candidates" / f"{brain}.json"
        parent_key = f"{brain}/phase1-C400.json"
        start_key = f"{brain}/bcbfad6-D100.json"
        checkpoint(start_key, start)
        checkpoint(parent_key, parent, (start_key, start))
        r = results / brain
        for path in sorted(r.rglob("final.json")):
            if path.is_symlink():
                continue
            relative = path.relative_to(r).as_posix()
            if relative.startswith("context-education/") or relative.startswith("transfer/education-true-"):
                ref = (f"{brain}/C/final.json", r / "C/final.json")
            else:
                ref = (parent_key, parent)
            checkpoint(f"{brain}/{relative}", path, ref)
        retention = r / "post-retention" / "retention"
        for name in ("context.json", "delayed.json"):
            checkpoint(f"{brain}/retention/{name}", retention / name, (f"{brain}/C/final.json", r / "C/final.json"))
        original_wal = args.phase1 / "evidence" / brain / "C" / "education.wal"
        shutil.copyfile(original_wal, package / "evidence" / brain / "phase1-original.wal")
    (package / "checkpoint-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    run()

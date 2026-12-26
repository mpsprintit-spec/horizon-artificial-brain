"""Pack verified checkpoint deltas against the authenticated starting states."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def run(*args):
    subprocess.run(args, check=True)

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("runs", type=Path)
    cli.add_argument("parents", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--extra", action="store_true")
    args = cli.parse_args()
    manifest = {}
    for brain in ("raw", "edge"):
        start = args.parents / brain / "start.json"
        root = args.output / "checkpoints" / brain
        root.mkdir(parents=True, exist_ok=True)
        copy = root / "start.json.zst"
        run("zstd", "-q", "-5", "-T1", start, "-o", copy)
        name = f"{brain}/start.json"
        manifest[name] = {"sha256": digest(start), "bytes": start.stat().st_size,
                          "compressed": str(copy.relative_to(args.output)), "reference": None}
        for arm in "BCDEFG":
            files = ("stage-032.json.zst", "stage-064.json.zst", "stage-128.json.zst", "stage-256.json")
            if args.extra:
                files = ("introduced.json", "adapted.json", "retention-context.json", "retention-delay.json")
            for filename in files:
                source = args.runs / brain / arm / filename
                if not source.is_file() and args.extra:
                    continue
                with TemporaryDirectory() as tmp:
                    temp = Path(tmp)
                    raw = source
                    if source.suffix == ".zst":
                        raw = temp / "stage.json"
                        run("zstd", "-qd", source, "-o", raw)
                    key = f"{brain}/{arm}/{source.name.removesuffix('.zst')}"
                    delta = args.output / "checkpoints" / f"{key}.delta.zst"
                    delta.parent.mkdir(parents=True, exist_ok=True)
                    run("zstd", "-q", "-5", "-T1", f"--patch-from={start}", raw, "-o", delta)
                    restored = temp / "restore.json"
                    run("zstd", "-qd", "-T1", f"--patch-from={start}", delta, "-o", restored)
                    checksum = digest(raw)
                    if checksum != digest(restored) or raw.stat().st_size != restored.stat().st_size:
                        raise ValueError(f"checkpoint round-trip differs for {key}")
                    manifest[key] = {"sha256": checksum, "bytes": raw.stat().st_size,
                                     "compressed": str(delta.relative_to(args.output)), "reference": name}
    (args.output / "checkpoint-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

if __name__ == "__main__":
    main()

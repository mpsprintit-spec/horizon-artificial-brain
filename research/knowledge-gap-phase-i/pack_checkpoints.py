"""Save lossless checkpoints using the verified dd99975 packaging format."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def add(root, manifest, key, original, reference_key=None, reference=None):
    target = root / "checkpoints" / (key + (".delta.zst" if reference else ".zst"))
    target.parent.mkdir(parents=True, exist_ok=True)
    command = ["zstd", "-q", "-T1", "-f"]
    if reference:
        command.append(f"--patch-from={reference}")
    subprocess.run([*command, original, "-o", target], check=True)
    with original.open("rb") as stream:
        sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest[key] = {"bytes": original.stat().st_size, "sha256": sha256,
                     "compressed": target.relative_to(root).as_posix(), "reference": reference_key}


def pack(args):
    manifest = {}
    for brain in ("raw", "edge"):
        starting = args.starts / f"{brain}-context-education-final.json"
        start_key = f"{brain}/start.json"
        add(args.package, manifest, start_key, starting)
        for arm in args.arms:
            folder = args.results / brain / arm
            for path in sorted(folder.glob("stage-*.json")):
                key = f"{brain}/{arm}/{path.name}"
                add(args.package, manifest, key, path, start_key, starting)
        stage = args.results / brain / "D/stage-256.json"
        anchor_key = f"{brain}/D/stage-256.json"
        candidate = args.results / brain / "D/answer-final.json"
        if candidate.is_file() and anchor_key in manifest:
            add(args.package, manifest, f"{brain}/D/{candidate.name}", candidate, anchor_key, stage)
        retention = args.baseline / f"{brain}-trained/retention"
        for name in ("context.json", "delayed.json"):
            source = retention / name
            if source.is_file() and anchor_key in manifest:
                add(args.package, manifest, f"{brain}/retention/{name}", source, anchor_key, stage)
    (args.package / "checkpoint-manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("starts", "results", "baseline", "package"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--arms", default="BCDEF")
    pack(parser.parse_args())

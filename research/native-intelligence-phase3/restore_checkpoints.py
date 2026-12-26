"""Recover the three authenticated Phase II inputs for each Brain."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


def restore(source, destination, all_snapshots=False):
    held = {
        f"{family}-{lineage}/{name}.json"
        for lineage in ("raw", "edge")
        for family, name in (
            ("contrasts", "meter-trained"),
            ("precision", "fluid-factual-025"),
            ("final", "cumulative-delayed"),
        )
    }
    manifest = json.loads((source / "checkpoints/manifest.json").read_text())
    destination.mkdir(parents=True, exist_ok=True)
    verified = 0
    for row in manifest:
        keep = row["path"] in held
        if not keep and not all_snapshots:
            continue
        with TemporaryDirectory(dir=destination) as temporary:
            path = Path(temporary) / "checkpoint.json"
            stored = source / row["archive"]
            if row.get("basis"):
                subprocess.run(
                    ["zstd", "-q", "-d", "--patch-from", source / row["basis"], stored, "-o", path],
                    check=True,
                )
            else:
                shutil.copyfile(stored, path)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if digest != row["sha256"] or path.stat().st_size != row["bytes"]:
                raise ValueError(f"checkpoint mismatch: {row['path']}")
            if keep:
                target = destination / row["path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise FileExistsError(target)
                path.rename(target)
            print(digest, row["bytes"], row["path"], flush=True)
            verified += 1
    print(f"{verified} snapshots verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase2", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--verify-all", action="store_true")
    args = parser.parse_args()
    restore(args.phase2.resolve(), args.destination.resolve(), args.verify_all)

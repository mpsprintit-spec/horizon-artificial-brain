"""Write a manifest-bearing tar stream without staging expanded checkpoints."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile


class HashedReader:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()
        self.count = 0

    def read(self, count=-1):
        data = self.stream.read(count)
        self.hash.update(data)
        self.count += len(data)
        return data


def package(root, entries, out):
    entries = sorted({item for entry in entries for item in (
        [entry] if entry.is_file() else [f for f in entry.rglob("*") if f.is_file()]
    )})
    assert entries and all(p.is_file() and not p.is_symlink() for p in entries)
    index = []
    names = set()
    with tarfile.open(fileobj=out, mode="w|") as archive:
        for path in entries:
            name = path.relative_to(root).as_posix()
            override = None
            if name.endswith(".json.gz"):
                # The manifest belongs to the original JSON before backup compression.
                name = name[:-3]
                manifest = (root / name).with_suffix(".json.manifest.json")
                override = json.loads(manifest.read_text())
            info = tarfile.TarInfo(name)
            info.size = override["uncompressed_bytes"] if override else path.stat().st_size
            info.mode = path.stat().st_mode & 0o777
            info.mtime = int(path.stat().st_mtime)
            assert name not in names, name
            names.add(name)
            with (gzip.open(path, "rb") if override else path.open("rb")) as stream:
                reader = HashedReader(stream)
                archive.addfile(info, reader)
                assert reader.count == info.size and not reader.read(1), name
            digest = reader.hash.hexdigest()
            if override:
                assert digest == override["uncompressed_sha256"], name
            index.append(dict(path=name, bytes=info.size, sha256=digest))
        listing = json.dumps(index, indent=2).encode()
        entry = tarfile.TarInfo("PACKAGE_INDEX.json")
        entry.size = len(listing)
        archive.addfile(entry, io.BytesIO(listing))
        index.append(dict(path=entry.name, bytes=len(listing), sha256=hashlib.sha256(listing).hexdigest()))
        sums = "".join(f'{row["sha256"]}  {row["path"]}\n' for row in index).encode()
        entry = tarfile.TarInfo("SHA256SUMS")
        entry.size = len(sums)
        archive.addfile(entry, io.BytesIO(sums))
    print(json.dumps({"files": len(index), "expanded_bytes": sum(row["bytes"] for row in index)}), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("entries", nargs="+")
    args = parser.parse_args()
    root = args.workspace.resolve()
    files = [root / name for name in args.entries]
    for path in files:
        assert path.exists(), path
    package(root, files, sys.stdout.buffer)


if __name__ == "__main__":
    main()

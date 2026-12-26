"""Verify a portable causal-credit archive, then recompile and rerun retention."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import time


FILES = ("readers.json", "integrated.json", "one-cycle.json", "ae.json")
BRAINS = ("raw", "edge")
TOOLCHAIN = "tooling/go1.22.12.linux-amd64.tar.gz"
TOOLCHAIN_SHA256 = "4fa4f869b0f7fc6bb1eb2660e74657fbf04cdd290b5aef905585c86051b34d43"
TAGS = ("horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff "
        "horizon_branch_route_training horizon_universal_credit_experiment")
TOLERANCE = 1e-10


def content_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def candidate_path(kind):
    return f"runs/confirmed-{kind}/0/run-0-D/checkpoint-100-after-other-context.json"


def verify_archive(path, target):
    selected = {
        TOOLCHAIN, "source/research.bundle", "source/shallow", "FINAL_REVISION",
        "restore_source.py", *(candidate_path(kind) for kind in BRAINS),
        *(f"runs/retention-{kind}/{file}" for kind in BRAINS for file in FILES),
    }
    seen = set()
    digests = {}
    manifest = {}
    unpack = subprocess.Popen(["zstd", "-qdc", "--long=28", str(path)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=unpack.stdout, mode="r|") as archive:
            for member in archive:
                name = member.name
                key = PurePosixPath(name)
                assert member.isfile() and not key.is_absolute() and ".." not in key.parts and name not in seen, name
                seen.add(name)
                source = archive.extractfile(member)
                assert source is not None
                if name == "SHA256SUMS":
                    for line in source.read().decode().splitlines():
                        digest, file = line.split("  ", 1)
                        assert file not in manifest
                        manifest[file] = digest
                    continue
                extract = name in selected or name.startswith("fixtures/")
                if extract:
                    dest = target / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    out = dest.open("wb")
                else:
                    out = None
                hashed = hashlib.sha256()
                try:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        hashed.update(chunk)
                        if out is not None:
                            out.write(chunk)
                finally:
                    if out is not None:
                        out.close()
                digests[name] = hashed.hexdigest()
        # Drain the remaining tar record before checking the decompressor.
        shutil.copyfileobj(unpack.stdout, _Discard())
        assert unpack.wait() == 0
    finally:
        if unpack.poll() is None:
            unpack.terminate()
            unpack.wait()
    assert digests == manifest, "archive contents differ from manifest"
    assert selected.issubset(digests)
    return len(digests)


class _Discard:
    def write(self, data):
        return len(data)


def compare(x, y, path):
    if isinstance(x, bool) or isinstance(y, bool):
        assert x is y, path
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
        assert math.isclose(x, y, rel_tol=0, abs_tol=TOLERANCE), (path, x, y)
    elif isinstance(x, list):
        assert isinstance(y, list) and len(x) == len(y), path
        for i, (a, b) in enumerate(zip(x, y)):
            compare(a, b, path + "/" + str(i))
    elif isinstance(x, dict):
        assert isinstance(y, dict) and x.keys() == y.keys(), path
        for key in x:
            compare(x[key], y[key], path + "/" + key)
    else:
        assert x == y, (path, x, y)


def run_logged(command, cwd, env, path):
    with path.open("w") as log:
        subprocess.run(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    start = time.monotonic()
    archive, target = args.archive.resolve(), args.directory.resolve()
    digest = content_hash(archive)
    assert digest == args.sha256, "archive SHA-256 mismatch"
    target.mkdir(parents=True, exist_ok=False)
    files = verify_archive(archive, target)
    assert content_hash(target / TOOLCHAIN) == TOOLCHAIN_SHA256
    subprocess.run(["tar", "-xzf", str(target / TOOLCHAIN), "-C", str(target / "tooling")], check=True)
    repo = target / "horizon"
    revision = (target / "FINAL_REVISION").read_text().strip()
    subprocess.run([sys.executable, str(target / "restore_source.py"), str(target / "source/research.bundle"),
                    str(target / "source/shallow"), str(repo), revision], check=True)
    env = dict(os.environ, PATH=str(target / "tooling/go/bin") + ":" + os.environ["PATH"],
               GOCACHE=str(target / "gocache"), DC_FIX=str(target / "fixtures"),
               TEMPORAL="0", JOINT="1", GOMAXPROCS="2")
    out = target / "rechecked"
    out.mkdir()
    binary = out / "runtime.test"
    run_logged(["go", "test", "-count=1", "-v", "./services/ai/activation", "-run",
                "^Test(DCAssessmentCausalBoundary|DCControlled|CPSJointNative)$"],
               repo, env, out / "activation.log")
    run_logged(["go", "test", "-c", "-vet=off", "-tags", TAGS, "./services/ai/runtime", "-o", str(binary)],
               repo, env, out / "build.log")
    for kind in BRAINS:
        stage = out / kind
        stage.mkdir()
        local = dict(env, GOMAXPROCS="1", P2_NATIVE_OUT=str(stage), P2_RETENTION=str(target / candidate_path(kind)))
        run_logged([str(binary), "-test.v", "-test.run", "^TestUNCAAuthenticRetention$", "-test.timeout", "15m"],
                   repo / "services/ai/runtime", local, stage / "cli.log")
        for file in FILES:
            a = json.loads((stage / file).read_text())
            b = json.loads((target / f"runs/retention-{kind}" / file).read_text())
            compare(a, b, f"{kind}/{file}")
    result = {
        "status": "passed",
        "verified_files": files,
        "source_revision": revision,
        "archive_sha256": digest,
        "archive_bytes": archive.stat().st_size,
        "restored_checkpoints": [candidate_path(kind) for kind in BRAINS],
        "historical_metric_files_matched": len(FILES) * len(BRAINS),
        "absolute_tolerance": TOLERANCE,
        "wall_seconds": time.monotonic() - start,
    }
    (target / "restore-verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

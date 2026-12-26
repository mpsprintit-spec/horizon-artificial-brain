#!/usr/bin/env python3
"""Create, restore and verify the compressed native credit checkpoints."""
import argparse
import hashlib
import json
import pathlib
import shutil
import subprocess
import tempfile


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def unpack_original(src, dest):
    if src.suffix == '.zst':
        subprocess.run(['zstd', '-q', '-d', src, '-o', dest], check=True)
    else:
        shutil.copyfile(src, dest)


def run_zstd(src, dest, reference=None, decompress=False):
    cmd = ['zstd', '-q', '-T1']
    if decompress:
        cmd.append('-d')
    if reference is not None:
        cmd.append(f'--patch-from={reference}')
    subprocess.run([*cmd, src, '-o', dest], check=True)


def pack(run, parents, package):
    checkpoint_root = package / 'checkpoints'
    checkpoint_root.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for brain in ('raw', 'edge'):
        base = parents / f'{brain}.json'
        study = run / brain / 'credit'
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            temporary = tmp / 'input.json'
            initial = study / 'start.json'
            candidates = [(f'{brain}/parent.json', base, None), (f'{brain}/start.json', initial, f'{brain}/parent.json')]
            for name in ('A', 'B', 'C', 'D', 'G'):
                for file in sorted((study / name).glob('stage-*.json*')):
                    candidates.append((f'{brain}/{name}/{file.name.removesuffix(".zst")}', file, f'{brain}/start.json'))
            candidates.append((f'{brain}/delayed.json', study / 'delayed.json', f'{brain}/start.json'))
            for key, src, ref in candidates:
                if key in manifest:
                    raise ValueError(f'duplicate checkpoint {key}')
                target = checkpoint_root / (key + ('.delta.zst' if ref else '.zst'))
                target.parent.mkdir(parents=True, exist_ok=True)
                unpack_original(src, temporary)
                anchor = base if key.endswith('/start.json') else initial
                run_zstd(temporary, target, anchor if ref else None)
                manifest[key] = {'sha256': digest(temporary), 'bytes': temporary.stat().st_size,
                                 'compressed': target.relative_to(package).as_posix(), 'reference': ref}
                temporary.unlink()
    (package / 'checkpoint-manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')


def restore(package, key, path, entries):
    item = entries[key]
    src = package / item['compressed']
    path.parent.mkdir(parents=True, exist_ok=True)
    # Independently check the anchor and the final reconstructed native snapshot.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        tmp = pathlib.Path(tmp)
        ref = None
        if item['reference']:
            ref = tmp / 'ref.json'
            restore(package, item['reference'], ref, entries)
        decoded = tmp / 'decoded.json'
        run_zstd(src, decoded, ref, True)
        if decoded.stat().st_size != item['bytes'] or digest(decoded) != item['sha256']:
            raise ValueError(f'checkpoint identity mismatch for {key}')
        shutil.copyfile(decoded, path)


def verify(package, entries):
    with tempfile.TemporaryDirectory() as tmp:
        point = pathlib.Path(tmp) / 'verified.json'
        for key, item in entries.items():
            restore(package, key, point, entries)
            print(f"{item['sha256']}  {item['bytes']}  {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest='mode', required=True)
    create = mode.add_parser('pack')
    for name in ('run', 'parents', 'package'):
        create.add_argument(name, type=pathlib.Path)
    extract = mode.add_parser('restore')
    extract.add_argument('package', type=pathlib.Path)
    extract.add_argument('key')
    extract.add_argument('path', type=pathlib.Path)
    check = mode.add_parser('verify')
    check.add_argument('package', type=pathlib.Path)
    args = parser.parse_args()
    if args.mode == 'pack':
        pack(args.run, args.parents, args.package)
        return
    entries = json.loads((args.package / 'checkpoint-manifest.json').read_text())
    if args.mode == 'verify':
        verify(args.package, entries)
    else:
        restore(args.package, args.key, args.path, entries)


if __name__ == '__main__':
    main()

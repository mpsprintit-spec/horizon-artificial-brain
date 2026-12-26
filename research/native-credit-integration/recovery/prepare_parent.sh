#!/usr/bin/env bash
set -euo pipefail
# Arguments are the user-supplied 8d83d45 archive and a fresh work directory.
archive="$(realpath "${1:?8d83d45 input archive}")"
work="$(realpath -m "${2:?fresh work directory}")"
mkdir -p "$work"
expected='3d6e8c7be2a87d1a59a3e3651843bab2809a5d30f80b0a6ac169b44fe10920f3'
printf '%s  %s\n' "$expected" "$archive" | sha256sum -c -
mkdir "$work/phase3" "$work/phase3-work" "$work/starts" "$work/verified-input"
tar --zstd -xf "$archive" -C "$work/verified-input"
pkg="$work/verified-input/Horizon-UNCA-Phase-II"
(cd "$pkg" && sha256sum -c SHA256SUMS) > "$work/input-manifest.log"
(
  cd "$pkg/phase3-input"
  sha256sum -c Horizon-Native-Phase-III-76aab6b.tar.zst.sha256
  tar --zstd -xf Horizon-Native-Phase-III-76aab6b.tar.zst -C "$work/phase3"
  cd "$work/phase3"
  sha256sum -c SHA256SUMS > "$work/phase3-manifest.log"
)
python3 "$work/phase3/protocol/restore_checkpoints.py" "$work/phase3/phase2-assets" "$work/phase2-restored"
for brain in raw edge; do
  for mode in education single; do
    dest="$work/phase3-work/$brain/$mode"
    mkdir -p "$dest"
    for file in "$pkg/start/$brain/$mode/"*; do
      name="$(basename "$file")"
      case "$name" in
        *.zst) zstd -q -d "$file" -o "$dest/${name%.zst}" ;;
        *) cp "$file" "$dest/$name" ;;
      esac
    done
  done
  python3 "$pkg/scripts/restore_checkpoint.py" "$pkg" "$brain/learn/D/stage-100.json" "$work/starts/$brain.json"
done

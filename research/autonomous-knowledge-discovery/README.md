# Horizon · Autonomous Knowledge Discovery Phase I

Eksperimen ini memakai checkpoint arm D tahap 100 dari kandidat `bcbfad6305fc081d8fca2d411ac72a99b9d103de`. Checkpoint raw serta edge berbagi silsilah. Go 1.22.12, Python 3.11 atau lebih baru, Git dan Zstandard diperlukan.

## Pulihkan sumber dan fixture

Verifikasi SHA-256 paket dan semua entri `SHA256SUMS`. Jalankan perintah berikut dari root paket distribusi.

```bash
python3 scripts/restore_source.py source/Horizon-Discovery.bundle source/shallow /path/new/horizon "$(cat source/REVISION)"
python3 scripts/checkpoints.py verify .
mkdir -p /path/new/starts
for brain in raw edge; do
  python3 scripts/checkpoints.py restore . "$brain/parent.json" "/path/new/starts/$brain.json"
done
bash scripts/prepare_parent.sh /path/Horizon-UNCA-Phase-II-Resumption-8d83d45.tar.zst /path/new/historical
```

Paket Phase II dibutuhkan hanya untuk panel retensi historis. SHA-256 input dan manifest bertingkat diperiksa oleh `prepare_parent.sh`. Untuk menjalankan eksperimen utama gunakan panel yang disertakan di Git. `environment.py` menghasilkan ulang panel sebagai pemeriksaan terpisah. Runner memeriksa manifest panel sebelum membaca data.

## Jalankan pada checkout terpisah

```bash
repo=/path/new/horizon
runner="$repo/research/autonomous-knowledge-discovery/run.sh"
export HORIZON_GO=/path/to/go1.22.12/bin/go
export HORIZON_DISCOVERY_RETENTION_ASSETS=/path/new/historical
export HORIZON_DISCOVERY_BIN=/path/new/runtime-discovery.test
"$runner" build
base_bin="$HORIZON_DISCOVERY_BIN"
export HORIZON_DISCOVERY_BIN=/path/new/runtime-explicit-control.test
HORIZON_EXPLICIT_CONTROL_BUILD=1 "$runner" build
positive_bin="$HORIZON_DISCOVERY_BIN"

for brain in raw edge; do
  export HORIZON_DISCOVERY_BASE="/path/new/starts/$brain.json"
  export HORIZON_DISCOVERY_OUT="/path/new/results/$brain"
  export HORIZON_DISCOVERY_BIN="$base_bin"
  "$runner" train "$brain"
  "$runner" held "$brain"
  "$runner" reversal "$brain"
  HORIZON_DISCOVERY_RETENTION_MODE=baseline "$runner" retention "$brain"
  "$runner" retention "$brain"
  export HORIZON_DISCOVERY_BIN="$positive_bin"
  "$runner" positive-train "$brain"
  "$runner" positive-held "$brain"
done
python3 "$repo/research/autonomous-knowledge-discovery/summarize.py" /path/new/results /path/new/summary.json
```

Gunakan direktori keluaran baru saat mengulang pelatihan. WAL adalah jurnal suffix yang mulai sesudah revisi checkpoint induk. Runner memutar ulang WAL dan memeriksa state neural serta continuation. `reproduce` menjalankan ulang arm fakta dan pembacaan tertahan dari induk pada direktori keluaran baru. Saat membandingkan jejak ulang, keluarkan pengukuran waktu dan jumlah byte alokasi, tetapi pertahankan putusan, populasi, ketidakpastian, mikrostep dan status numerik.

## Interpretasi kontrol

Eksperimen utama hanya mengirim paket sensor. `L1` memakai pasangan populasi penuh melalui API pengajaran yang sudah ada. B menjalankan paparan lengkap di salinan transien ber-WAL lalu membuang state baru dari evaluasi. E memakai build terpisah yang menaikkan batas query 34 menjadi 35 untuk pengajaran eksplisit. Karena E menerima operand dan alamat query, E diukur sebagai kontrol kapasitas numerik. Paket juga merekam hasil uji anggaran saat query baru diajukan ke batas 34.

Hasil kompilasi AI dan suite target disimpan dalam direktori `logs`. Suite runtime tanpa tag memiliki kegagalan kompilasi yang diwarisi di tiga referensi `S2R2Probe` pada `oracle_test.go`.

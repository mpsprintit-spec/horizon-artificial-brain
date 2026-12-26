# Reproduksi penelitian kredit native Horizon

Repositori berasal dari `mpsprintit-spec/horizon-artificial-brain` pada `8d83d458a51763747ec224ab62f3ad464602b445`. Cabang riset memakai Go 1.22.12, Python 3.11, Git dan Zstandard. Semua pilihan, pemanggilan dan adaptasi dijalankan oleh Brain serta Engine dari checkout. Harness menyediakan lingkungan virtual, panel tetap, pembacaan meter, dan kontrol intervensi.

## Periksa dan pulihkan

Dari root paket, jalankan `sha256sum -c SHA256SUMS`. Pulihkan source dari bundle dengan `python3 scripts/restore_source.py source/Horizon-Native-Credit.bundle source/shallow /path/terpisah/horizon "$(cat source/REVISION)"`. Script juga memeriksa `git fsck --full`. Gunakan checkout terpisah dan branch lokal.

Daftar checkpoint asli, ukuran, SHA-256 dan relasi delta tersedia pada `checkpoint-manifest.json`. Verifikasi dengan `python3 scripts/checkpoints.py verify .`. Untuk memulihkan satu checkpoint, jalankan `python3 scripts/checkpoints.py restore . raw/D/stage-100.json /path/terpisah/raw-D-100.json`.

## Jalankan dari awal

Arsip asli yang memuat fixture Phase III dan panel historis tersedia di tautan input penelitian. Dengan paket ini sebagai direktori kerja, jalankan `bash scripts/prepare_parent.sh /path/Horizon-UNCA-Phase-II-Resumption-8d83d45.tar.zst /path/terpisah/prepared`. Script memeriksa SHA-256 arsip sumber dan semua manifest serta memulihkan checkpoint.

```bash
export HORIZON_GO=/path/go1.22.12/bin/go
export HORIZON_PHASE2_PACKAGE=/path/terpisah/prepared/phase3/phase2-assets
export HORIZON_PHASE2_SNAPSHOTS=/path/terpisah/prepared/phase2-restored
export HORIZON_PHASE3_WORK=/path/terpisah/prepared/phase3-work
export HORIZON_CREDIT_STARTS=/path/terpisah/prepared/starts
export HORIZON_CREDIT_OUT=/path/terpisah/hasil
runner=/path/terpisah/horizon/research/native-credit-integration/run.sh
"$runner" build
for brain in raw edge; do
  for stage in audit integrate controls retain replay bench; do
    "$runner" "$stage" "$brain"
  done
done
```

Pelajaran V6 pilihan memakai flag TrainingOnly pada WAL. Pengajaran menyimpan parameter dan provenance. Adegan dari pengamatan sensor aktif tetap berada di jalur observasi sensor. Pilot awal mengisi adegan aktif melalui pengajaran dan menambah satu pembacaan pada panel struktural historis. Ukuran keberhasilan asli dipertahankan ketika memperbaiki batas itu.

Runner memverifikasi hash panel sebelum memakai binari bertag. Build riset membawa `horizon_native_credit_integration` untuk daya tampung 34 query, dengan parent berisi 30. Batas build biasa 32. Kompilasi uji runtime lama tanpa tag sudah diketahui gagal pada referensi `S2R2Probe` di `oracle_test.go`. Paket `activation`, `knowledge` dan `learning` dapat diuji tanpa tag.

## Replay hasil yang disimpan

Buat root output tersendiri. Salin `evidence/raw/credit` dan `evidence/edge/credit` ke lokasi `HORIZON_CREDIT_OUT/raw/credit` dan `edge/credit`. Pulihkan `start.json`, semua `stage-100.json` dan, jika diperlukan, `delayed.json` ke direktori hasil yang sama menggunakan `scripts/checkpoints.py`. Jalankan `"$runner" replay raw` dan `"$runner" replay edge`. Replay menguji state, urutan log, hash keluaran satu siklus per kasus, dan kesetaraan materi V6 lengkap C dan D. Untuk menggandakan panel tertahan gunakan direktori output baru.

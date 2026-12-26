# Horizon Phase III

Riset terisolasi memakai checkpoint kumulatif raw dan edge dari `a0ada1b383bf3f177fcb5f8848b24edaef3e3edd`. Raw dan edge berkaitan melalui silsilah pendidikan. Simpan hasil per Brain.

## Pemulihan dan reproduksi

Verifikasi arsip dan berkas internal dengan `sha256sum -c`. Arsip Phase III membawa salinan input Phase II yang diperlukan oleh runner, panel, Git bundle dengan batas riwayat aslinya, checkpoint, log dan WAL. Gunakan arsip Phase II asli bila memverifikasi semua berkas fase asal.

```bash
sha256sum -c SHA256SUMS
python3 source/restore_source.py source/Horizon-Phase-III.bundle source/shallow /absolute/checkout "$(cat source/REVISION)"
export HORIZON_PHASE2_PACKAGE="$PWD/phase2-assets"
export HORIZON_PHASE2_SNAPSHOTS=/absolute/restored-phase2
export HORIZON_PHASE3_WORK=/absolute/new-output
export HORIZON_GO=/absolute/path/to/go1.22.12/bin/go
repo=/absolute/checkout
run="$repo/research/native-intelligence-phase3/run.sh"
python3 "$repo/research/native-intelligence-phase3/restore_checkpoints.py" "$HORIZON_PHASE2_PACKAGE" "$HORIZON_PHASE2_SNAPSHOTS"
"$run" build
for brain in raw edge; do
  "$run" baseline "$brain"
  "$run" education "$brain"
  "$run" panel "$brain"
  "$run" replay "$brain"
  "$run" retention-immediate "$brain" "$HORIZON_PHASE3_WORK/$brain/education/factual-050.json"
  "$run" retention-delay "$brain" "$HORIZON_PHASE3_WORK/$brain/panel/cumulative-delayed.json"
  "$run" single "$brain"
  "$run" retention-single "$brain" "$HORIZON_PHASE3_WORK/$brain/single/single-050.json"
  "$run" bench "$brain"
done
```

Jalankan pendidikan di direktori kosong sehingga WAL baru memiliki offset asli. Opsi `--verify-all` pada pemulih checkpoint memerlukan seluruh arsip Phase II. Uji historis tanpa tag membawa tiga referensi `S2R2Probe` yang dikompilasi hanya dengan tag riset. Runner memeriksa SHA panel, menjalankan binary Go bertag, merekam CPU dan RSS dan menganggap uji yang dilewati sebagai gagal.

## Batas inferensi dan alat

`ExecuteLearnedNumerical` menerima seed sensor/sasaran, observasi teralamat, revisi dan waktu. Format pengukuran memakai kanal V6. Satu pengamatan mengizinkan sampai 16 frame, 16 pemanggilan pembaca, enam koordinat hasil per frame, batas langkah L1 yang sudah ada, dan satu kali eksekusi per alamat pembaca. Model virtual boleh menerima hasil sebagai perintah energi dan mengukur respons. Perintah nyata berada di luar eksperimen ini.

Panel A dan B menguji handoff eksplisit. Panel C menerima paket sensor lengkap sekaligus dan memanggil Engine sekali untuk mendapatkan hasil native dari Brain. Kontrol D–H dan cabang donor dibuat dari pemulihan checkpoint terpisah. Nilai yang terpakai dan parameter fitur merujuk pembacaan V6. Jejak numerik serta penghitung langkah tidak ditafsirkan sebagai atribusi sinaptik individual.

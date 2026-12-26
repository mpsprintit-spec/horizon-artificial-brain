**Horizon UNCA Phase II — bukti eksekusi dan pemulihan**

Induk: `cd886bd6fd68c2df1eeae0b8e0b6956f6488bf63`. Sumber akhir ada pada `source/research.bundle`, dengan commit di `FINAL_REVISION`. Cabang penelitian terisolasi; Engine dan Brain resmi tidak diubah atau di-merge. Seluruh eksperimen lanjutan memakai matcher temporal asli (`TEMPORAL=0`).

Paket induk tetap menjadi arsip kode dan bukti penelitian sebelumnya, termasuk alternatif 1–5 yang tidak dilanjutkan: [Horizon-CPSA-Phase-II-cd886bd.tar.zst](https://chatgpt.com/library?file_id=libfile_d44f6812aabc81919cef8e0731f79703&account_id=personal). SHA-256: `98263d70ef20005df9ac8b7a70140375bc4896f901f753e1fe247f725447abad`.

| Isi | Lokasi dalam paket |
| --- | --- |
| Source dan riwayat kandidat sampai batas asli | `source/research.bundle`, `source/shallow` |
| Dua checkpoint induk autentik | `inputs/*-calibration.json` |
| Sensor dan panel historis | `fixtures/` |
| Parent sensor yang dipakai semua perlakuan | `evidence/authentic-raw-setup`, `evidence/authentic-edge-setup-corrected` |
| 6.400 pengalaman sirkuit dan A–H | `evidence/circuit/` |
| 4.800 pengalaman utama autentik A–H | `evidence/authentic-raw`, `evidence/authentic-edge-corrected` |
| Intervensi konteks dan kredit prediksi | `evidence/boundary-*` |
| Pemajuan jam native dan konteks lain | `evidence/delayed-*` |
| Audit pembacaan sinyal yang tersimpan | `evidence/signal-use-*` |
| Atribusi individual/kolektif | `evidence/attribution/` |
| Retensi sebelum/sesudah koreksi | `evidence/retention/`, `evidence/delayed-*` |
| Hasil ringkas dan kurva angka | `evidence/results.json`, `evidence/curves.csv` |
| Benchmark dan resource | `evidence/benchmark-*.log`, `*.resources.json` |
| Hasil gagal dan interupsi yang dikecualikan | `evidence/failed/`, log awal dan catatan harness |
| Laporan, matematika dan plot | `reports/` |
| Integritas semua berkas | `SHA256SUMS`, `PACKAGE_INDEX.json` |

Checkpoint tetap berformat JSON native. Pada workspace penelitian, salinan cadangan dikompres gzip setelah pemulihan putar-balik. Paket tar ini mengembalikan byte JSON aslinya tanpa mengubah serializer, struktur Brain, atau fungsi. `PACKAGE_INDEX.json` mencatat sumber dan digest. Ini pengemasan cadangan, bukan pengembangan penyimpanan biner Engine.

**Verifikasi seluruh arsip dan pemulihan kandidat**

Persyaratan: Linux amd64, Python 3.11+ (3.12+ untuk filter ekstraksi), Git dan zstd dengan jendela 512 MiB. Go 1.22.12 beserta checksum resminya disertakan. Ekstraksi penuh berisi banyak checkpoint native dan memerlukan beberapa GiB; verifikator berikut membaca seluruh arsip secara streaming tetapi hanya menulis source, toolchain, fixture dan kandidat yang dibutuhkan.

```bash
zstd -dc --long=29 PACKAGE.tar.zst | tar -xOf - restore_verify.py > /tmp/horizon-restore-verify.py
zstd -dc --long=29 PACKAGE.tar.zst | tar -xOf - restore_source.py > /tmp/restore_source.py
python3 /tmp/horizon-restore-verify.py PACKAGE.tar.zst /absolute/new-isolated-directory
```

Verifikator memeriksa setiap SHA-256, memulihkan bundle Git bersama batas riwayat aslinya dan kedua kandidat faktual sesudah jeda/konteks lain, mengompilasi ulang, menjalankan fixture DCCT serta audit informasi, kemudian mengulang 512 pembacaan numerik, 432 rute/STOP dan A–E1 per kandidat. Delapan berkas metrik harus cocok dengan rekaman pada toleransi 1e-10. Ia menghasilkan `restore-verification.json` dan log aktual. Jangan menunjuk direktori yang sudah ada. Riwayat sebelum commit 7196c8a memang tidak tersedia pada sumber induk; metadata batas ini mempertahankan commit asli tanpa menulis ulang sejarah. `git clone` langsung dari bundle saja tidak cukup.

**Mengulang eksperimen ke direktori baru**

Setelah ekstraksi penuh dan clone bundle, atur `PATH` ke toolchain yang disertakan dan kompilasi:

```bash
python3 restore_source.py source/research.bundle source/shallow horizon
tar -xf tooling/go1.22.12.linux-amd64.tar.gz -C tooling
export PATH="$PWD/tooling/go/bin:$PATH"
cd horizon
go test -c -vet=off -tags 'horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment' ./services/ai/runtime -o ../runtime.test
go test -c ./services/ai/activation -o ../activation.test
```

Gunakan direktori output kosong. Di root source, `P2_OUT=/absolute/new-circuit-output ../activation.test -test.v -test.run '^TestUNCAPhase2Accumulation$'` mengulang laboratorium. `TestUNCAPhase2InformationAudit` membuat parent audit sebelum `TestUNCAPhase2SignalProjectionCollision`. `TestUNCAPhase2CommonProjection` memerlukan checkpoint D yang dihasilkan laboratorium.

Untuk autentik, jalankan binary dari `horizon/services/ai/runtime` agar `testdata` native ditemukan. Atur `DC_FIX` ke `fixtures` hasil ekstraksi; `P2_GROUNDED` ke parent grounded raw atau edge; `P2_PORTS` ke `ports.json` dari folder parent yang sama; `P2_NATIVE_OUT` ke output baru; `TEMPORAL=0`, `JOINT=1`, `GOMAXPROCS=1`. Jalankan `-test.run '^TestUNCAAuthenticAccumulation$' -test.timeout 30m`. Ini menjalankan tiga seed, delapan perlakuan, seluruh titik pengalaman dan probe retensi. Complete marker hanya dipakai untuk melanjutkan pekerjaan yang telah selesai pada direktori output yang sama.

Dengan variabel parent yang sama, `TestUNCAConsequenceBoundary` mengulang lima diagnosis kontrak konteks. Untuk `TestUNCAStoredSignalUse`, `TestUNCADelayedContext`, dan `TestUNCAAuthenticRetention`, `P2_RETENTION` menunjuk JSON kandidat. `TestUNCADelayedContext` juga memakai parent grounded dan ports, lalu menulis kandidat setelah pemajuan jam nyata dan observasi lain. Tidak ada mode temporal alternatif pada perintah ini.

Skrip `research/unca-phase2/analyze.py WORKSPACE --final` memeriksa kelengkapan 48 kondisi autentik, 100 pengalaman tiap kondisi, seluruh titik pengukuran, dan multiset feedback tertukar sebelum menghasilkan hasil ringkas. `report.py` membuat laporan dan gambar dari hasil lengkap. Environment variable di atas adalah konfigurasi harness, bukan keadaan atau hukum pembelajaran baru.

Keberhasilan pemulihan tidak berarti penelitian lulus. Hasil positif sirkuit dan hasil negatif autentik sama-sama merupakan bukti utama. Target >=10 poin manfaat autentik tetap belum tercapai; tidak ada kandidat yang dipromosikan.

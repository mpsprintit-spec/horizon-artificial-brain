# Horizon Training Standard — HTS-1.0

Berlaku untuk program pendidikan neural native Horizon. Pendidikan ditujukan pada kemampuan yang dapat diuji. Laporan memisahkan kualitas engine, kondisi Brain, mutu dataset, metode pendidikan, konfigurasi, dan kepekaan evaluasi. Kesimpulan tentang penyebab membutuhkan bukti tersendiri.

## 1. Rancangan sebelum eksekusi

Setiap program menetapkan dan menyegel 17 komponen berikut sebelum efek pelatihan utama diketahui.

| Komponen | Bukti minimum |
| --- | --- |
| 1. Kemampuan target | Perilaku terukur, konteks pemakaian, dan keluaran yang dapat diamati |
| 2. Prasyarat | Peta dependensi dan syarat masuk materi |
| 3. Kurikulum | Urutan, variasi mudah hingga sulit, dan aturan transisi |
| 4. Spesifikasi dataset | Unit, normalisasi, distribusi, sumber outcome, asumsi ambiguitas |
| 5. Generator pengalaman | Versi, seed, simulator, dan cara reproduksi |
| 6. Validasi kualitas | Skema, kelengkapan, label, rentang, temporal, aliasing dan pemisahan |
| 7. Baseline | Identitas Brain, kemampuan awal dan kontrol positif native |
| 8. Konfigurasi | Revisi engine, codec, parameter native, dan batas plastisitas |
| 9. Anggaran | Fit unik efektif, Native Check, jam eksekusi dan anggaran pemulihan |
| 10. Koreksi dan pengulangan | Umpan balik faktual, variasi kasus baru, dan kriteria pengulangan |
| 11. Kurva | Titik ukur fit, native check, dev normal dan shifted, liputan dan biaya |
| 12. Penguasaan | Ambang per jenis target, stabilitas, dan status konfirmasi |
| 13. Generalisasi | Distribusi tergeser, konteks, urutan, dan faktor pengganggu relevan |
| 14. Retensi | Oracle asli, waktu setara, keputusan terima atau rollback |
| 15. Evaluasi akhir | Protokol independen, holdout terkunci, kontrol dan ketidakpastian |
| 16. Pemulihan | Pasangan checkpoint dan journal, checksum, lineage, dan replay |
| 17. Diagnosis | Keterbatasan per komponen dengan bukti yang dapat diperiksa |

Readiness mencakup integritas restore, versi engine, kapasitas dan jalur representasi, input-output, native learning, kontrol positif, retensi, sumber daya, serta kontrak evaluasi. Kontrol positif dan ablasi berjalan pada salinan evaluasi. Readiness berakhir setelah syarat yang relevan terukur atau hambatan konkret terdokumentasi.

## 2. Data dan waktu ketersediaan

Satu pengalaman mempunyai identitas, episode, lingkungan, konteks, seed, waktu sebelum dan sesudah, observasi mentah, encoding, antecedent, informasi tersedia, jenis outcome, outcome aktual, ketidakpastian, split, provenance dan SHA-256. Adapter hanya mengirim kanal yang sudah tersedia pada waktu prediksi. Outcome aktual menjadi umpan balik setelah observasi terkait. Untuk koreksi, catat rezim lama, peristiwa perubahan dan rezim baru. Untuk pengalaman belajar, kunci informasi sebelum tindakan, catat tindakan, lalu catat efek dan biaya aktual. Biaya atau efek yang sudah terjadi boleh digunakan dalam pembelajaran retrospektif dengan batas klaim yang sesuai.

Latihan sintetis memerlukan generator yang transparan, label yang tervalidasi, dan kondisi pembeda yang bisa diamati. Deteksi duplikasi dan konflik baik pada input mentah maupun encoding. Input identik dengan outcome berbeda memerlukan klasifikasi tentang perubahan konteks yang absen, noise, kehilangan representasi, kesalahan data, atau target yang ambigu. Pisahkan keterbatasan codec dari benturan representasi setelah encoding.

| Split | Peran |
| --- | --- |
| Training Fit | Pengalaman untuk mengusulkan perubahan neural |
| Native Check | Seleksi atau admission oleh mekanisme native |
| Development Validation | Pengukuran read-only dan aturan pendidikan |
| Final Holdout | Uji satu arah setelah penguncian kandidat |
| Transfer Evaluation | Keluarga dan episode baru untuk menguji kemampuan belajar |

Pisahkan episode dan trajectory sebagai satu kelompok. Pakai stream seed, rentang, struktur keluarga dan konteks yang sesuai dengan klaim independensi. Seal data final sebelum pelatihan. Audit dataset dapat mengetahui label tanpa menggunakan holdout untuk pemilihan model. Jika hasil holdout memengaruhi tuning, perlakukan dataset itu sebagai development dan segel uji akhir baru.

## 3. Kecukupan, biaya, dan penguasaan

Anggaran awal per materi adalah 256, 512, 1.024 dan 2.048 Fit unik kumulatif dengan perluasan terencana sampai 4.096. Native Check independen berawal sekitar 25% ukuran Fit yang bersangkutan. Development dan Final Holdout masing-masing menargetkan sedikitnya 256 kasus normal dan 256 tergeser per materi. Untuk temporal, hitung episode independen di samping frame. Bagi sesi bila perlu dan dokumentasikan penguasaan dini dengan bukti stabilitas.

Pisahkan contoh dibuat, valid, diberikan, fit, check, evaluasi, pengulangan, unik, diterima, ditolak, rollback, dan dipertahankan. Efektif berarti Fit unik yang berada dalam lesson dengan commit neural dan checkpoint lineage yang lolos retensi. Angka itu mengukur paparan yang ikut suatu commit, tanpa mengatribusikan kontribusi kausal individual kepada setiap contoh. Native Check dapat berperan pada admission tetapi tidak dihitung sebagai Fit efektif. Anggaran pemulihan dan lesson yang ditolak dilaporkan sebagai biaya tersendiri.

Mulai dari paparan sederhana, beri latihan berbeda, koreksi menggunakan outcome faktual, uji generalisasi, kemudian kuatkan materi. Ajarkan materi yang independen sambil menghormati prasyarat. Pertahankan ambang lama pada audit perbandingan. Pradaftarkan ambang baru menurut skala, ketidakpastian dan kebutuhan pemakaian. Regresi memakai RMSE, MAE, galat relatif, liputan, distribusi dan kalibrasi bila relevan. Klasifikasi memakai akurasi, precision, recall, Macro-F1 dan confusion matrix. Keputusan memakai reward aktual, net return, biaya, kualitas keputusan dan konsistensi konteks.

Catat fit loss, check loss, dev normal, dev shifted, cakupan, receipt, perubahan neural, waktu, memori dan status retensi. Gunakan sekurang-kurangnya tiga interval baru yang beragam untuk indikasi plateau. Penguasaan sementara adalah satu titik yang lolos. Penguasaan stabil memerlukan dua evaluasi berturut-turut dengan pengalaman berbeda yang lolos, generalisasi, retensi dan bukti neural native. Konfirmasi independen menyusul sesudah penguncian kandidat.

## 4. Satu lineage dan retensi

Gunakan checkpoint autentik dan oracle A–E1, S1 dan S2 pada waktu setara untuk L1. Uji retensi setelah blok pendidikan sebelum checkpoint diterima. Jaga histori kegagalan asli. Simpan checkpoint, journal dan bukti percobaan yang gagal untuk setiap rollback. Kelanjutan memakai checkpoint aman, dengan pengalaman rollback dilaporkan terpisah.

Opsi PreserveShared yang sudah ada boleh melindungi fitur bersama pada proposal yang kompatibel. Laporkan apa yang boleh berubah dan apa yang tidak dapat diperbarui oleh opsi itu. Dengan engine FROZEN, perubahan engine memerlukan otorisasi. Promosi kandidat, merge, dan tahap yang sedang dijeda masing-masing mengikuti otorisasi pengguna.

## 5. Evaluasi kapasitas belajar

Uji minimal tiga keluarga baru, dengan sedikitnya enam seed independen per keluarga jika kapasitas memungkinkan. Terapkan konfigurasi benchmark dan alokasi yang sama pada Brain sebelum pendidikan, Brain sesudah, serta kontrol aktif dengan paparan dan komputasi sebanding. Laporkan waktu mencapai kualitas, kualitas akhir, generalisasi, retensi, biaya, transfer positif dan negatif, serta interval kepercayaan. Hitung efisiensi pada pasangan yang komparabel dengan target minimal 20%. Laporkan kegagalan mencapai kualitas sebagai tersensor dan sertakan kurva aktual.

Bukti recall, penguasaan satu tugas, atau readout retrospektif tidak cukup untuk menyatakan peningkatan kemampuan belajar. Klaim kendali pembelajaran harus didukung jalur tindakan native yang dapat memengaruhi pembelajaran dan konsekuesi aktual yang dapat diatribusikan.

## 6. Gerbang dan status

| Gate | Syarat |
| --- | --- |
| T-A | Dataset valid dan representatif |
| T-B | Informasi pembeda sah dan tersedia |
| T-C | Fit unik efektif mencukupi atau ada penguasaan dini stabil |
| T-D | Cakupan kurikulum dan prasyarat terpenuhi |
| T-E | Konfigurasi native kompatibel |
| T-F | Kurva cukup rinci dan checkpoint terukur |
| T-G | Retensi valid pada checkpoint yang diterima |
| T-H | Evaluasi independen sensitif dan telah dijalankan |
| T-I | Kapasitas representasi dan pembatasan tercatat |
| T-J | Integritas Brain dan journal terverifikasi |

Laporkan status pendidikan (TRAINING COMPLETED atau TRAINING INCOMPLETE), status data, perolehan pengetahuan, dan status kemampuan belajar secara terpisah. DATASET INADEQUATE, CONFIGURATION BLOCKED dan CAPACITY LIMITED memerlukan bukti lingkup masing-masing. KNOWLEDGE ACQUIRED dan KNOWLEDGE PARTIALLY ACQUIRED memakai bukti perilaku. LEARNING CAPABILITY NOT DEMONSTRATED digunakan bila evaluasi atau pendidikan belum memadai. LEARNING CAPABILITY NOT IMPROVED WITHIN TESTED SCOPE memerlukan pendidikan memadai dan uji independen terukur. LEARNING CAPABILITY IMPROVED memerlukan hasil yang memenuhi protokol. FUNDAMENTAL ENGINE LIMITATION memerlukan bukti kausal yang relevan.

Simpan standar versi ini, lock protokol, data, kurva, ledger, pemeriksaan retensi, checkpoint dan journal di direktori program. Setiap segmen memberikan metadata induk, checksum, dan instruksi melanjutkan dari cursor autentik. Ambang yang telah dikunci berlaku untuk pelaporan segmen dan evaluasi akhir.

# Horizon Engine Standard · HES-1.0

HES menilai operasi dan fondasi engine. HKS menilai ketepatan, kedalaman, generalisasi, dan kematangan pengetahuan Brain. HKS masih memerlukan formalisasi sendiri. HTS-1.0 menilai pendidikan, provenance, dan kecukupan pengalaman. Tiga verdict diterbitkan secara independen. Dalam HES, kasus berlabel atau solusi analitis hanya berfungsi sebagai kontrol eksperimen.

| Dimensi | Bukti yang diperlukan |
|---|---|
| HES-01 Functionality | Jalur operasi normal menjalankan fungsi dasarnya. |
| HES-02 Correctness | Hasil memenuhi kontrak formal dan konsisten dengan struktur neural. |
| HES-03 Universality | Kontrak berlaku untuk kelas kondisi yang didukung. Gunakan lebih dari satu topologi, konteks, atau parameter jika relevan. |
| HES-04 Numerical Precision | Batas, satuan, galat yang diukur, dan ketidakpastian tersedia. |
| HES-05 Reliability | Kasus sah yang berulang, pengurutan legal, dan variasi ukuran memberi hasil sesuai kontrak. |
| HES-06 Stability | Perturbasi dan perubahan validasi tidak mengakibatkan drift di luar batas yang relevan. |
| HES-07 Information Integrity | Provenance, keterbedaan yang relevan, dan rute informasi yang dibutuhkan dapat ditelusuri. |
| HES-08 Composability | Interaksi mekanisme dibuktikan melalui jalur native dan kontrol kausal. |
| HES-09 Scalability | Laporkan biaya terhadap ukuran dan domain ukuran yang benar-benar diuji. |
| HES-10 Efficiency | Laporkan waktu, alokasi, anggaran, dan pembanding dengan kerja setara. |
| HES-11 Persistence | Restore, journal prefix, replay berdasarkan versi, dan native checksum cocok. |
| HES-12 Causal Validity | Ablasi atau intervensi membedakan efek mekanisme dari perubahan data, anggaran, atau model. |
| HES-13 Boundary Safety | Input cacat, kapasitas penuh, penolakan, dan kegagalan transaksi teramati dan konsisten. |
| HES-14 Backward Compatibility | Oracle autentik lulus pada waktu evaluasi setara. |

Status yang sah ialah VERIFIED, FUNCTIONAL, PARTIAL, FAILED, NOT TESTED, BLOCKED, dan NOT REQUIRED. Gunakan VERIFIED setelah seluruh gate dimensi dalam cakupan dinyatakan lulus. Gunakan FUNCTIONAL jika fungsi dasar berjalan. Gunakan PARTIAL untuk sebagian cakupan, FAILED untuk kontrak yang dilanggar pada kondisi sah, NOT TESTED untuk fungsi yang belum dicapai, BLOCKED untuk prasyarat yang belum tersedia, dan NOT REQUIRED untuk dimensi yang tidak berlaku. Matriks tetap per mekanisme dan per dimensi. Gunakan bukti matematis, empiris, atau historis berlabel.

Sebelum perubahan engine, catat masalah, variabel, satuan, domain, prasyarat, transformasi, hukum pembaruan, ketidakpastian, galat, batas validitas, stabilitas, kegagalan, invariant, biaya waktu dan ruang, dampak skala, alternatif, prediksi, falsifikasi, dan gate penerimaan. Tentukan domain dan prasyarat sebelum menilai universalitas. Catat defisit data, infeasibility, dan kegagalan algoritme secara terpisah.

Ambang kompatibilitas bersumber dari oracle autentik. C harus 6/6. E1 sedikitnya 35/36. Batas drift A–E1 dan S2-R2 adalah 1e-7. Batas S1, Level, dan Mix adalah 1e-12 menurut harness historis. Signed parameter tetap dalam ±7,99. Gate baru didasarkan pada identitas diskret, struktur graph, anggaran eksplisit, atau batas galat yang diturunkan. Ketidaksesuaian terhadap asumsi dicatat sebagai temuan teknik.

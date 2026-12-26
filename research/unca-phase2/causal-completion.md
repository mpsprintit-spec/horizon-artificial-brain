# UNCA Phase II · pelacakan sampai assessment

Checkout penelitian berinduk 938022030d00b919aa38d12520cffc7077fb6edd. Gunakan matcher temporal asli, DCCT individual dan kolektif, batas episode pengamatan fisik terpisah, serta dua Brain autentik dengan sensor yang sudah tersedia.

## Kontrak eksperimen

Tahap A mengulang sirkuit 6.400 pengalaman, batas fisik 500 episode per Brain dan verifikasi delapan keluaran retensi dari paket induk.

Tahap B mengamati 12 masukan aktual per Brain. Tiga kasus awal mencakup ketiga antecedent historis. Kasus itu mendapat potongan pulsa individual dan kelompok konvergen serta potongan transmisi prediksi satu per satu. Pada semua kasus, uji juga potongan seluruh pulsa, setiap fase, dan hubungan yang benar-benar tercatat pada receipt lama. Kelompok dapat berisi lebih dari satu kejadian sinaps yang sama. Intervensi mengubah operand fisik pada alamat lengkap di Engine. Cakupan langsung, perubahan dukungan, isi assessment, identitas yang dilepas, dan efek alat dicatat sendiri-sendiri.

Uji representasi mengubah satu pengukuran atau bit fisik pada cue yang selain itu identik. Uji penggantian konteks juga memakai antecedent warisan. Uji tanpa antecedent memeriksa apakah sensor alat sendiri membangkitkan alternatif yang eligible. Seluruh variasi tersebut merupakan diagnosis pada salinan induk. Kontrol rasa ingin tahu menjalankan satu siklus kognisi native sesudah pengamatan dan mencatat readout yang dipersistenkan.

Tahap C menelusuri prediksi dan readout native. Bandingkan kembali terhadap potongan tahap B yang dijalankan dengan source induk. Kontribusi kontinu dibandingkan pada toleransi absolut 1e-10. Kelompok dengan anggota identik dihitung sekali. Laporkan precision dan recall hanya bila penyebutnya tersedia. Dua fixture dengan sirkuit eksplisit memberi kontrol positif, negatif, dan inhibisi kolektif. Bobot fixture ditentukan untuk memisahkan kondisi ambang. Bobot Brain autentik tidak disetel.

Tahap D mengulang LocalAlignment, efek magnitudo witness, dan tabrakan proyeksi feedback. Tahap E membedakan perubahan pengukuran dan konteks pada binding yang sudah ada. Tahap F mengulang intervensi yang dapat dipulihkan pada proyeksi detektor bersama dari paket induk. Perbaikan proyeksi atau generalisasi baru harus mempunyai jalur penggunaan yang terukur ke pilihan autentik.

Pengulangan autentik menggunakan tiga seed per Brain, delapan kontrol A–H, 100 episode untuk setiap kombinasi, dan pengukuran 0, 1, 5, 10, 25, 50, 100. A tidak menerima feedback. B menerima O. C menerima R. D menerima O+R faktual. E menerima rotasi multiset D. F menerima pengulangan R tanpa binding. G menerima O+R faktual tanpa binding. H menerima kondisi D dengan ablasi conductance hanya selama probe. Pada kandidat, adapter mengakui populasi yang benar-benar mengeksekusi pembacaan. Konsumsi default saat abstain tidak mengirim pengakuan. Pembacaan numerik dalam pelaksanaan tindakan memakai pembaca native. Tidak ada route label yang disuntikkan ke observasi sebagai jawaban.

Retensi memakai checkpoint D sesudah pemajuan waktu dan pengamatan konteks lain melalui runtime. Gate tetap +10 poin persentase minimum terhadap G pada 96 kasus, generalisasi positif terhadap G pada 32 kasus, 432/432 rute L1 dan STOP, serta 512 nilai numerik identik dengan induk. Hasil A–E1 dibandingkan dengan skor induk.

## Bentuk kontrafaktual

Untuk kunci $g$, fase DCCT menyimpan selisih $D_g(v)=v-v_g$ dari pemotongan yang ditetapkan. Gerbang pola legacy memakai indikator $1[x_j>T]$ dalam keadaan aktual dan kontrafaktual. Setiap floor memakai maksimum yang sama dengan komputasi Engine. Baris ordered/recurrent menggunakan frame dan histori eksplisit yang diberikan runtime. Assessment mengikuti alternatif yang eligible dari baris tersebut. Untuk populasi $U$, operand aktivasi adalah rata-rata nilai pada $U$ setelah dibatasi ke $[0,1]$. Fungsi skor dan urutan pemenang sama dengan assessment native. Selisih kontrafaktual digunakan hanya untuk kunci yang mencapai operand. Penelusuran operasional memakai selisih yang dibawa oleh satu lintasan Engine.

Saat identitas tetap, skor populasi masih dapat berbeda. Massa bukti, kualitas konteks, dan confidence berasal dari operand pendukung yang terpisah. Mengubah skor satu populasi yang tetap positif dapat mempertahankan seluruh keluaran assessment. Peristiwa yang memengaruhi angka internal tersebut belum memenuhi syarat pengaitan terhadap keputusan fisik.

## Reproduksi

Gunakan Go 1.22.12. Set TEMPORAL=0 JOINT=1 GOMAXPROCS=1 untuk eksperimen runtime dan DC_FIX ke fixtures paket induk. Kompilasi binary runtime dari root repo.

    go test -c -vet=off -tags 'horizon_block_experiment horizon_retina_stream horizon_s2r2 horizon_direct_handoff horizon_branch_route_training horizon_universal_credit_experiment' ./services/ai/runtime -o /absolute/runtime.test
    go test ./services/ai/activation ./services/ai/knowledge

Jalankan binary runtime dari services/ai/runtime. Tetapkan P2_GROUNDED ke checkpoint grounded, P2_PORTS ke ports yang cocok, dan P2_NATIVE_OUT ke direktori keluaran baru. Audit B dijalankan pada commit 9250b8228d02b1f58e49717ae0d979478bca3c5b. TestUNCAVerifyNativeAssessmentTrace membutuhkan UNCA_CAUSAL_ORACLE yang menunjuk causal-path.jsonl dari audit B. TestUNCAAuthenticInformationOperands membutuhkan P2_RETENTION yang menunjuk checkpoint kandidat tahap sebelumnya dengan 100 receipt. TestUNCAConfirmedAuthenticAccumulation menjalankan keseluruhan panel kontrol. TestUNCAAuthenticRetention membutuhkan checkpoint kandidat setelah waktu dan konteks lain. UNCA_CAUSAL_LAB digunakan untuk menyimpan TestDCAssessmentCausalBoundary. Jalankan audit stimulus terpisah dengan P2_OUT pada TestUNCAPhase2InformationAudit dan TestUNCAPhase2SignalProjectionCollision.

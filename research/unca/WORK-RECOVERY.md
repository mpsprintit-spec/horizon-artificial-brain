# Horizon UNCA — audit Work

Paket ini memulihkan branch eksperimen beserta riwayat Git yang tersedia sejak batas shallow 7196c8a. Direktori inputs berisi bagian asli paket independent-sensor yang diperlukan oleh empat tes. Direktori checkpoints berisi hasil sesudah probe 24 jam simulasi dan kontrol paparan yang setara. Waktu tersebut dimajukan di jam simulasi. Setiap probe dimulai dari pemulihan terpisah.

## Reproduksi

Jalankan dari direktori hasil ekstraksi. Go 1.22 atau toolchain proyek diperlukan. Variabel GO dapat menunjuk biner Go.

```bash
sha256sum -c SHA256SUMS
git clone --no-local -b experiment/unca-work Horizon-UNCA-work.git horizon-unca-work
horizon-unca-work/research/unca/run-archived.sh inputs reproduction
```

Runner mengharuskan direktori keluaran baru. Panel historis menggunakan fixture historis Horizon dari workspace proyek. Hasil mentah panel tersebut disertakan di branch pada research/unca/evidence/work. Seluruh pengukuran dan ablasi berasal dari salinan eksperimental. Uji sensor memakai ProcessSensorObservation, uji sirkuit memakai Process. Tidak ada perubahan runtime produksi di commit audit ini.

## Batas bukti

WAL mentah merekam dua sampel simulator, satu pemicu dan satu pengukuran. Pada kedua lengan, penguji menentukan terminal setelah emisi dari intensitas awal lampu dan konfigurasi meter. Nilai prediksi tidak menentukan terminal. Penguji tidak menjalankan tindakan terpilih Horizon yang kemudian mengubah dunia. Dua lengan memiliki terminal yang berbeda dan masing-masing hanya satu pengamatan umpan balik. Paket ini menguji kontribusi dan asosiasi, tanpa mengukur manfaat tindakan atau membuktikan pemilihan universal.

Pola 1174 menyimpan populasi neural yang dilepas dan populasi pengukuran berempat secara utuh untuk sampel arsip ini. WAL menyimpan vektor sensor asli. Uji ini tidak menetapkan bahwa setiap muatan kontinu, temporal, atau konteks sensor dapat dipulihkan dari representasi itu.

Sirkuit native arsip memiliki dua masukan menuju satu simpul dan satu sinaps menuju detektor hilir. Keduanya diperlukan untuk kontras antarlengan di keluaran hilir. Menghapus tautan kredit hilir menghapus kontras, menghapus dua tautan kredit hulu mempertahankannya. Uji sensor mentah melokalisasi kontras pada satu sinaps diri bersama. Tiga unit khusus detektor dan urutan populasi tidak berubah antarperlakuan. Keempat probe transfer memakai intensitas atau kanal baru, tanpa perubahan urutan. Tidak ada uji dua detektor yang membalik urutan melalui adapter mentah di paket sumber ini.

## Retensi historis

Pada masing-masing checkpoint 24 jam, 432 dari 432 keputusan STOP historis lolos dan 512 dari 512 bacaan delapan pembaca numerik identik dengan induk pembanding. Metrik lengkap A, B, C, D, dan E1 masing-masing berbeda dari induk. Akurasi E1 tetap 35/36. Regret E1 berubah dari 0,018596 ke 0,009579. Perbandingan ini mencakup seluruh riwayat sejak checkpoint induk dan berlalunya waktu. Penyebab tiap perbedaan belum diisolasi.

## Angka uji kausal

Selisih aktivasi hilir faktual dikurangi tertukar pada sirkuit native adalah 0,093909 setelah satu detik dan 0,016697 setelah 24 jam. Pada kedua waktu, selisih menjadi nol bila masukan kiri diputus, masukan kanan diputus, atau ikatan kredit hilir dihapus.

Pada adapter mentah, selisih aktivasi di neuron bersama adalah 0,039058 setelah satu detik dan 0,014882 setelah 24 jam. Ketiga unit khusus detektor mempunyai selisih nol, demikian pula efek pada empat probe transfer. Angka transfer hanya berlaku pada sampel yang diuji. Kontrol dengan paparan sensor sama tanpa pengikatan kredit menghasilkan 1,132913 di kedua lengan setelah 24 jam, dengan urutan asli yang sama.

Dua percobaan diagnostik pada salinan sementara juga tidak membalik urutan: percobaan bercabang pertama mencatat satu sinaps diri, dan rangkaian observasi pasif kedua tidak mencatat konduktor. Checkpoint baru dalam paket ini seluruhnya berasal dari pemulihan dan evaluasi artefak arsip. Usulan kalibrasi tambahan tidak dijalankan.

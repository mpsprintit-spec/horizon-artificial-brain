# Protokol interaksi pengetahuan native

Validasi eksperimental terisolasi pada 19bac022 dan dua checkpoint autentik. Panel dibekukan pada berkas JSON dan dicatat SHA-256 sebelum menjalankan A/B/C. Kode baru hanya pengujian. Source produksi dan berkas checkpoint masukan digunakan sebagai referensi yang dapat diperiksa melalui digest.

## Panel sebelum hasil

- Semua 108 pasangan dari panel arsip untuk setiap Brain. Perlakuan A/B/C pada kedua ujung. Subset yang dapat diselesaikan di kedua ujung dan memiliki aksi minimum yang berbeda juga diulang dengan sensor alat saja, 13 pasangan per Brain.
- Sembilan keadaan panel utama yang membutuhkan gabungan Ordering dan Distance. Ukur keberhasilan gabungan pada subset dengan pembacaan native yang berhasil di alat kalibrasi.
- Empat keadaan dengan dua operand baru, terjemahan yang mempertahankan urutan dan jarak, pembesaran jarak dengan urutan tetap, dan pertukaran operand dengan jarak tetap. Alat dan sasaran sama.
- Enam keadaan terpapar dari checkpoint arsip observed-action diuji sebelum, di sela, dan setelah urutan Data dengan satu gangguan netral yang sama. Uji enam angka baru dan enam perubahan relay. Ini memakai pendidikan dari arsip yang sudah ada. Tidak ada pemanggilan learner untuk menambah pengalaman.
- Kontrol masukan lama, pembaruan timestamp adegan saja, tanpa query tertulis, dan Process tanpa pemasukan persepsi dijalankan pada pasangan indeks 0 tiap jenis. Swap menggunakan ujung pasangan yang lain pada waktu dan bank yang sama. Swap komponen koordinat dan komponen fitur diuji terpisah pada empat pasangan numerik pertama.
- Jejak DCCT non-estimatif pada kedua ujung pasangan indeks 0, satu kontras relasi dan sampel gangguan. Batas satu siklus ialah satu revisi kognitif dan satu forecast dari observasi. Setiap frame melakukan mikrostep native. Penerimaan CompositionPerception mencatat revisi observasi numerik tanpa perambatan dan tanpa pendidikan.

## Perlakuan dan pengukuran

A memakai Process. B memakai CognitiveProcess setelah ObserveCompositionInput. C menjalankan pembacaan komposisi faktual dan CognitiveProcess pada salinan identik, memutus pengiriman aktivitas dari pembacaan ke konteks. A/B/C menerima masukan serta revisi persepsi yang sama. A tanpa persepsi memeriksa kesetaraan dengan jalur warisan. Stale memakai buffer lama autentik. Scene-only memisahkan kesegaran adegan dari kesegaran sekuens.

Sensor fisik menyediakan analog asli A, B, kondisi awal dan sasaran. Empat frame ADC identik dengan hasil encoder atas nilai ini dan dua bit relay didekode dari populasi yang masuk. Jalur numerik mempertahankan layout handInput yang sudah ada ditambah frame relay di lag lebih tua, sama untuk semua kasus. Query yang sudah tersimpan di checkpoint dipertahankan secara konstan sebagai konteks probe. Ini menguji integrasi sinyal V6 yang tersedia dan tidak mewakili pemilihan query secara otonom. Kontrol tanpa query menguji kebutuhan pengikatan query. Tidak ada aturan pemilihan Ordering atau Distance pada jalur ini. Gangguan Data berada di jalur temporal, sedangkan kanal numerik alat hanya memuat pengukuran alat yang telah terbaca pada port tetap.

U menyimpan nilai fisik terbaca dan jejak ADC. X menyimpan jejak kanonis, hasil aktivasi, confidence dan sumber forecast. C menyimpan keluaran V6 lengkap dengan kode fitur dan kontribusi parameter. A pada rantai berarti konteks hasil CompositionActivation. S mencakup dukungan recurrent, transmisi, Credit aktual, skor dan alternatif assessment. Y mencakup rilis, transaksi operasi dan lintasan fisik alat. Mesin memilih sebelum alat memanggil pembaca numerik yang dirilis.

Selisih numerik dianggap berbeda pada toleransi absolut 1e-10. Identitas alternatif, pilihan dan jejak dibandingkan secara diskret. Ketepatan memerlukan rilis dan aksi minimum yang mencapai toleransi fisik 0,035. Pasangan tertahan benar jika kedua ujung benar dan keputusan berbeda mengikuti kebutuhan. Gabungan benar jika kedua pembacaan dirilis dan alat mencapai toleransi pada kasus yang lolos kalibrasi. Ketahanan dihitung hanya pada keadaan benar tanpa gangguan dengan metrik yang sama. Efek kausal pada tindakan mensyaratkan perbedaan akibat B/C atau swap pada observasi fisik dan keadaan awal yang sama. Confidence dan skor yang berubah dicatat terpisah dari rilis serta operasi aktual.

Target dari rancangan penelitian berlaku utuh. Generalisasi dan gangguan minimum 90 persen. Retensi satu siklus minimum 343/804 segera dan setelah jeda. L1 dan STOP 432/432 dan numerik historis 512/512. Precision/recall atribusi aksi minimum 95 persen pada kejadian positif yang terverifikasi. Akumulasi UNCA memerlukan prasyarat tersebut dan selisih minimum 10 poin persentase dibanding kontrol tanpa kredit.

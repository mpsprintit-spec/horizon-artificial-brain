# Horizon · Kontinuitas berpikir dan belajar

Eksperimen memakai `ec8295a` dan dua checkpoint dd99975 sesudah pendidikan tujuan. Raw dan edge berbagi silsilah. Restore dan replay memakai source serta WAL dari Library. Kode diagnostik hanya diaktifkan dengan tag penelitian yang sudah dipakai Phase II.

## Kontrak pengujian

- Pada panel relay, A memakai mekanisme demonstrasi Phase II dan ruang proyeksi laboratorium pertanyaan pada pembacaan perangkat yang juga diterima arm lain. B mempertahankan identitas koordinat historis `virtual-instruments`, meskipun nama sumber dan adapter berubah. C menyamai B untuk relay. Perbedaan keadaan aktual B–C diperiksa pada simulator fisik terpisah melalui kontrol V6 sebelum menafsirkan pengaruhnya.
- D memakai observasi yang sama dengan B/C dan menggandeng jawaban relay aktual kepada receipt populasi prediksi yang sudah dirilis dan bisa dibaca penerima. E hanya mengikuti observasi sensor, termasuk plastisitas yang sudah otomatis terjadi. Seluruh demonstrasi yang berlaku memakai `gapLearn` native.
- Lima jenis keadaan perangkat, empat pengulangan, 20 episode. Dua observasi setiap episode. Kondisi berdemonstrasi mendapat satu transaksi belajar per episode. Jeda 121 detik waktu Brain mengosongkan slot receipt yang tak dikonsumsi dari jendela aktif. Tiap pasangan cue dan meter berjarak 100 ms.
- Setiap hasil panel utama merangkum lima konfigurasi. Masing-masing diuji pada nilai pendidikan serta dua amplitudo berbeda dengan tanda yang sama. Ketepatan pada amplitudo ini tidak membuktikan transfer ke konfigurasi baru. Episode koreksi memakai kanal relay yang semula berlawanan dengan pembacaan baru. Pembacaan alat tetap faktual dan terpisah dari prediksi.
- F mengubah pola pada salinan yang dimuat dari checkpoint. Uji receipt kedua memutus referensi konduktansi yang berasal dari receipt yang baru dibentuk. Pola dan bobot kandidat operasional dibiarkan mengikuti aturan native. Kondisi tanpa laporan penggunaan tetap menerima data meter identik.
- Uji scene aktual menggunakan pengamatan baru atas pose simulator yang sama, dengan instruksi numerik dari checkpoint tetap identik. Uji tersebut mengisolasi kesegaran scene dari isi pengukuran dan instruksi. Jalur Phase III diperiksa melalui panel retensi native yang sama dengan sejarah.
- Pilot bertanya menggunakan 12 baris terawal dari pendidikan Phase II. Simulator merespons hanya alamat yang benar-benar dikeluarkan Brain, dan receipt lengkap memerlukan seluruh alamat pada forecast diterima. Panel tertahan lama digunakan terpisah untuk retensi.

## Perintah

Siapkan Git, Python 3, Zstandard, dan Go 1.22.12. Tetapkan absolute path bagi `HORIZON_GO` bila Go tidak tersedia lewat PATH. Dokumentasi pemulihan paket menyertai source bundle.

~~~bash
export HORIZON_CONTINUITY_BIN=/path/to/continuity.test
export HORIZON_CONTINUITY_PARENT=/path/to/restored/parent.json
export HORIZON_CONTINUITY_OUT=/path/to/new/output
bash research/native-neural-continuity/run.sh build
bash research/native-neural-continuity/run.sh main
bash research/native-neural-continuity/run.sh feedback-only
~~~

Pakai `archive-E.json` sebagai parent, dan direktori output baru untuk masing-masing, guna menjalankan `education-d` (retensi kemampuan bertanya sesudah perlakuan relay) dan `inquiry` (pilot pengaitan jawaban). Gunakan runner Phase II `held` untuk memeriksa panel Phase I dan Phase II pada snapshot lanjutan E. Gunakan runner diferensiasi `retention raw` atau `retention edge` dengan aset historis yang dipulihkan untuk retensi numerik. Jalankan `audit_archive.py` terhadap folder hasil pemulihan induk, Arm E, dan panel arsip.

Pada perbandingan lintas mesin, abaikan latensi dan statistic memori proses. Kontinuitas WAL diverifikasi terhadap checksum state native pada titik akhir dan pencocokan continuation komposisi serta ID event yang sudah diproses.

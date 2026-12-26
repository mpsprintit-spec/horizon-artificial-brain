# Reproduksi kandidat terisolasi

Gunakan Linux amd64, Go 1.22.12, Python 3.11+, Git, GNU tar, coreutils, diffutils, bash, zstd. Tidak ada pendidikan atau akses ke layanan eksternal. Jam neural berasal dari data. Hasil benchmark dapat berubah menurut CPU dan beban sistem.

Ekstrak arsip audit utama ke direktori kosong dengan tar dan zstd. Dari akar hasil ekstraksi, periksa SHA lalu pilih satu direktori kerja baru di luar direktori itu.

```bash
sha256sum -c --quiet SHA256SUMS
bash restore.sh ../horizon-check check
bash restore.sh ../horizon-experiment full
```

Mode check memeriksa Git dan arsip sumber, mengompilasi runtime, memulihkan kedua checkpoint faktual, menjalankan kembali 512 pembacaan, 432 lintasan dan 804 soal per Brain lalu memeriksa angka dari log yang tersimpan. Mode full menjalankan panel versi akhir dari awal, termasuk kontrol, checkpoint baru, gangguan dan retensi, kemudian membandingkan ringkasan dengan arsip. Urutan baris peta Go tidak dijamin. Pembanding kontrol menggunakan kunci grup. Mesin pengujian mempunyai sembilan CPU logis. Skrip retensi menjalankan hingga sepuluh proses sekaligus, perlu ruang RAM beberapa GiB. Biaya waktu tidak diuji terhadap konstanta.

Untuk membandingkan implementasi awal, klon ulang tanpa menulis ke induk. Bangun di root ekstraksi, arahkan output ke direktori baru.

```bash
git clone --no-local -b experiment/unca-work restore/Horizon-UNCA-work.git ../horizon-base
git -C ../horizon-base rev-parse HEAD
bash ../horizon-base/research/unca/run-archived.sh restore/inputs ../baseline-output
```

Skor metrik disimpan menurut tingkat dan jenis intervensi. Dalam effects.jsonl pasangan angka adalah [estimasi jejak, pengukuran langsung]. Huruf A menandai aktivasi dan C confidence. Nama dengan any menghitung satu kasus per intervensi yang memengaruhi minimal satu koordinat. Kolom null berarti tidak ada penyebut yang dapat dinilai. Kelas chosen mengukur perubahan pilihan internal. Kelas accepted menerapkan gerbang asli hanya untuk menilai ketersediaan hasil. Berkas endpoints.json memeriksa pengukuran tambahan batas observasi dan kelompok otomatis. Waktu di resources.json adalah jumlah per proses, bukan waktu kalender.

Perbandingan isi memakai arsip dan bundle yang dipulihkan dari d476206. Git sebelum batas shallow 7196c8a tidak diperlukan. Seluruh modifikasi berada pada cabang eksperimen. Jangan menyalin kandidat ke runtime resmi.

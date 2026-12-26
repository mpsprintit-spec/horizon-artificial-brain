# Horizon · Pendidikan bertanya Phase I

Jalur eksperimen dimulai dari checkpoint pendidikan tujuan di paket dd99975. Raw dan edge berbagi silsilah. Program menambahkan pengujian dan data riset ke repository. Eksperimen memakai batas input sensor dan pembelajaran pengalaman yang sudah tersedia.

Panel digenerasikan secara deterministik sebelum pendidikan. Jalankan python3 make_panel.py lalu sha256sum -c FROZEN.sha256 untuk memeriksa reproduksinya. Runner tidak meneruskan label evaluasi ke Horizon. Nilai dan identitas medan yang hadir masuk sebagai sensor. Kanal permintaan mendeskripsikan keluaran yang diperagakan guru selama pendidikan. Respon eksperimen dibaca dari populasi keluaran yang dipilih runtime, dengan alamat entitas dan relasi dari populasi itu.

| Arm | Empat pengamatan per pengalaman | Pasangan eksplisit |
|---|---|---:|
| A | Baseline, tanpa pengalaman | 0 |
| B | Paparan adegan dan fakta pada salinan. Evaluasi memakai checkpoint awal agar pembaruan paparan tidak terbawa | 0 |
| C | Adegan, demonstrasi permintaan, ulangan permintaan, status selesai | 3 |
| D | Adegan, demonstrasi permintaan, adegan berisi jawaban, demonstrasi lanjutan | 3 |
| E | Adegan dan fakta dengan pengamatan berulang serta anggaran pasangan yang sama dengan D | 3 |
| F | D dengan permintaan diganti pada keluarga yang sama dan adegan jawaban untuk identitas donor | 3 |

Setiap arm yang dididik mempunyai titik ukur 0, 16, 32, 64, 128, dan 256 pengalaman. Setiap pengalaman terdiri atas empat pengamatan. Tiga pasangan per pengalaman untuk C–F berarti 768 percobaan pembaruan eksplisit. Asosiasi lapangan yang dipelihara runtime dan perubahan state lainnya dapat terlihat di WAL dan inventaris. Semua evaluasi utama diberi satu adegan per siklus. Pengamatan sensor tetap maju secara native selama evaluasi.

~~~bash
export HORIZON_GO=/path/to/go1.22.12/bin/go
export HORIZON_GAP_BIN=/absolute/path/gap.test
export HORIZON_GAP_PARENT=/absolute/path/raw-start.json
export HORIZON_GAP_OUT=/absolute/path/reproduction/raw
runner=research/knowledge-gap-phase-i/run.sh
bash "$runner" build
bash "$runner" education
bash "$runner" held
bash "$runner" answer
bash "$runner" answer-quality
bash "$runner" diagnostics
bash "$runner" replay
~~~

Ulangi untuk edge dengan direktori hasil baru. Untuk baseline historis gunakan fixture di README paket dan protokol research/information-differentiation/run.sh. Replay menguji kesamaan state native dan hash. Latensi perlu diukur ulang per host. Ablasi dilakukan setelah pemuatan checkpoint pada salinan diagnostik.

Kurikulum ini memakai simulator dengan dua kanal utama per keluarga. Kanal permintaan yang didemonstrasikan dapat dipilih berdasarkan bukti dalam adegan. Kemampuan untuk mempelajari kebutuhan di luar kanal simulasi, memahami parafrasa, menyimpulkan dari fakta yang pernah dilihat, atau menemukan hubungan berikutnya tanpa contoh harus diuji tersendiri.

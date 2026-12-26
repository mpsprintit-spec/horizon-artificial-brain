# Horizon · Pendidikan bertanya berdasarkan keadaan, Phase II

Kode riset berjalan dalam cabang eksperimen lokal. Instruksi reproduksi paket Library memakai source Git, checkpoint dd99975 pascapendidikan tujuan, aset panel Phase I, dan korpus native historis. Raw dan edge merepresentasikan satu silsilah. Seluruh perubahan berada di kode pengujian, kurikulum, dan alat penelitian.

## Jalankan ulang

Siapkan Go 1.22.12, Python 3.11, Git, Zstandard dan Bash. Dari checkout pastikan panel Phase I dan Phase II lolos hash. Program `generate.py` dapat mereproduksi ketiga file JSON kurikulum dan panel dari seed. Gunakan satu direktori kerja per varian dan arm. Variabel parent mengarah ke checkpoint awal yang sudah diverifikasi.

~~~bash
export HORIZON_GO=/path/to/go1.22.12/bin/go
export HORIZON_STATE_INQUIRY_BIN=/absolute/path/state-inquiry.test
export HORIZON_STATE_INQUIRY_PARENT=/absolute/path/raw/start.json
export HORIZON_STATE_INQUIRY_OUT=/absolute/path/raw/E
export HORIZON_STATE_INQUIRY_ARM=E
runner=research/state-oriented-inquiry-phase-ii/run.sh
bash "$runner" build
bash "$runner" education
bash "$runner" replay
bash "$runner" held
bash "$runner" answers
bash "$runner" diagnostic
bash "$runner" adaptation
bash "$runner" retention
~~~

Jalankan kembali untuk edge dan arm yang sesuai. Arm A memakai induk pada uji tertahan. Untuk audit dialek, ekspor JSON model historis dari models/grounded-dialogue-v1 ke direktori fixture termasuk codec.json dan request.json. Tetapkan HORIZON_DIALOGUE_MODEL ke direktori itu kemudian jalankan langkah language. Model lama dipakai untuk pembanding audit dan tidak dimuat ke kandidat. Metrik dari arms dapat dibuat ulang dengan summarize.py. Gunakan skrip checkpoint paket untuk rekonstruksi header dan jangkar.

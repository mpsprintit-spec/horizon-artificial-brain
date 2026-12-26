# Reproduksi kontinuitas native

Gunakan Go 1.22.12, Git, Python 3, Bash dan zstd. Raw dan edge berbagi silsilah. Bukti standar disimpan per Brain.

1. Cocokkan SHA-256 paket dan manifest isinya. Pulihkan checkout dari bundle, file shallow, dan revision yang disertakan memakai source/restore_source.py. Untuk build tanpa metadata Git bagi checkout terpisah, gunakan pengaturan Go buildvcs=false.
2. Ekstrak arsip induk ke direktori parent. Verifikasi SHA256SUMS induk. Bukti diagnosis dan panel dasar membaca evidence/scoped/{raw,edge}/repeated-final.json di arsip tersebut.
3. Cocokkan research/native-cognitive-continuity/FROZEN.sha256 sebelum membuka kurikulum held. Pulihkan fixture historis dengan source/prepare_parent.sh milik paket induk dan arsip historis 8d83d45 yang dirujuk oleh paket induk. Fixture dipakai untuk panel retensi.
4. Pakai direktori output baru untuk setiap pengulangan. Jangan mencampur output eksperimen dengan hasil asli di paket.

~~~bash
export HORIZON_GO=/absolute/go1.22.12/bin/go
export HORIZON_CONTINUITY_PACKAGE=/absolute/parent
export HORIZON_CONTINUITY_OUT=/absolute/out/native
export HORIZON_CONTINUITY_HELD_OUT=/absolute/out/held
export HORIZON_CONTINUITY_LEARNING_OUT=/absolute/out/learning
export HORIZON_CONTINUITY_LIFECYCLE=/absolute/out/lifecycle
export HORIZON_DISCOVERY_BIN=/absolute/out/runtime.test
export GOMAXPROCS=3 GOGC=85 GOMEMLIMIT=950MiB TEMPORAL=0 JOINT=1
bash research/autonomous-knowledge-discovery/run.sh build
cd services/ai/runtime
"$HORIZON_DISCOVERY_BIN" -test.run '^TestHorizonCognitiveContinuityNative$' -test.parallel 2 -test.v -test.timeout 25m
"$HORIZON_DISCOVERY_BIN" -test.run '^TestHorizonCognitiveContinuityLifecycle$' -test.parallel 2 -test.v -test.timeout 30m
"$HORIZON_DISCOVERY_BIN" -test.run '^TestHorizonCognitiveContinuityHeld$' -test.parallel 2 -test.v -test.timeout 25m
"$HORIZON_DISCOVERY_BIN" -test.run '^TestHorizonCognitiveContinuityLearning$' -test.parallel 2 -test.v -test.timeout 30m
~~~

Jalankan Held sesudah panel dasar lulus, dan Learning sesudah Held lulus. Replay checkpoint/WAL yang diminta tiap tes dilakukan dari fixture yang terpisah.

Diagnosis perlakuan A–C memakai TestHorizonCognitiveContinuityDiagnosis. Untuk pembanding yang persis, salin file tes diagnostics dan perf ke checkout bersih c645322 atau pasang sebagai overlay Go. Build dengan skrip yang sama dan pakai direktori hasil terpisah. TestHorizonLearningLawThoughtTrace asli membaca repeated.json dan repeated-final.json dari HORIZON_LAW_POPULATION_OUT/{raw,edge}; arahkan output ke salinan direktori agar hasil asli tetap utuh. Gunakan compare byte-per-byte dengan thought-trace.json asli.

Sampel biaya memakai TestHorizonCognitiveContinuityPerf dengan HORIZON_CONTINUITY_BRAIN=raw atau edge dan HORIZON_CONTINUITY_PERF mengarah ke satu file hasil. Hasil alat ukur mencatat biaya panggilan CognitiveThink, tanpa mengikutkan overhead pemulihan checkpoint dan pembuatan cue.

Retensi historis memakai skrip research/information-differentiation/run.sh pada checkpoint yang dicantumkan di Retensi.json. Set HORIZON_IDT_BIN, HORIZON_IDT_OUT, HORIZON_IDT_PARENT, dan HORIZON_DISCOVERY_RETENTION_ASSETS. Panggil baseline dengan argumen raw atau edge. Uji pergantian tujuan memakai TestHorizonLearningLawGoalRetention, dengan HORIZON_LAW_GOAL_PARENT dan HORIZON_LAW_GOAL_OUT dari checkpoint yang sama.

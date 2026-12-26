**Horizon UNCA Phase II — hukum yang diaudit dan batas bukti**

Induk penelitian adalah `cd886bd6fd68c2df1eeae0b8e0b6956f6488bf63`. Seluruh persamaan di bawah memetakan implementasi yang sudah ada. Tidak ada hukum pencocokan temporal, perambatan, atau adaptasi baru yang dimasukkan ke Engine. Versi sumber akhir dicatat pada `FINAL_REVISION` dalam paket bukti.

**1. Keadaan yang benar-benar dibaca**

Abstraksi pengguna dapat diperinci tanpa menambahkan keadaan Engine:

\[
\theta_s^{n+1}=F(\theta_s^n,E_s^n,L^n,H^n).
\]

Di sini \(H\) mencakup konteks, pola observasi, referensi conductance, jumlah observasi, aktivitas sumber pada lag yang diperlukan, dan keadaan native lain. Dua pengalaman tidak boleh dinyatakan identik hanya karena memiliki amplitudo yang sama. Audit membandingkan Brain induk yang dipulihkan dari berkas identik, bukan dua konstruksi baru yang mempunyai timestamp berbeda.

`forwardCredit` memilih origin dari pengaruh finite contrast yang mencapai pulsa pada langkah prediksi pertama setelah producer. Origin individual dan kolektif dipertahankan. `ApplyConsequence` memvalidasi pending dan menyimpan receipt; `BindConsequence` menerima **Group, Cue, Observation, Output, waktu, ID, dan versi**. Fungsi ini tidak menerima magnitude `DCOrigin.Signed`, `Confidence`, `Uses`, atau `Joint.Delta` sebagai argumen pembelajaran.

Detail tersebut tetap penting secara tidak langsung: ia menentukan apakah suatu origin termasuk kelompok penerima. Setelah kelompok ditetapkan, besarnya detail witness tidak mengubah pembaruan conductance. Intervensi pada witness yang tetap lolos validasi, dengan seluruh argumen binding lain identik, menghasilkan Brain adaptif dan perambatan berikutnya yang sama. Receipt berbeda dan tetap menyimpan witness yang berbeda. Bukti ini menunjukkan **detail tersimpan tetapi belum dibaca oleh hukum tersebut**, bukan bahwa seluruh trace tidak berguna.

**2. Perambatan dan kontribusi**

Pada operasi perambatan yang diuji,

\[
p_s=x_iw_sc_s\rho a_sg_s,\qquad
x_j^+=\sigma\left(r_j+(1-\delta)x_j+\sum_{s:i\to j}\eta_sp_s\right),
\]

\(\eta_s=1\) untuk eksitasi dan \(-\iota\) untuk inhibisi. Default Engine memakai \(\delta=.12,\rho=.65,\iota=.55\). Confidence keluaran mengikuti maksimum kanal masukan. Conductance mengalikan pulsa amplitudo; kanal confidence pada sinaps tidak langsung dikalikan gain yang sama.

\[
\sigma(v)=\begin{cases}0&v<0\\v&0\leq v\leq1\\2-1/v&v>1.\end{cases}
\]

DCCT membawa finite contrast \(C_E=f(X)-f(X^{(-E)})\). Untuk kelompok, kontras dihitung pada intervensi kelompok yang sebenarnya, bukan sebagai jumlah kontras individual. Saturasi dan maksimum confidence memungkinkan \(C_a=C_b=0\) tetapi \(C_{\{a,b\}}\ne0\). Fixture inhibisi, redundansi, pembatalan tanda, saturasi, jalur terputus, pulsa kecil dan rekuren diuji dengan pemotongan pulsa terpisah. Precision/recall koordinat tidak dihitung sebagai jumlah percobaan neural yang independen.

Kontribusi terhadap keadaan internal tidak sama dengan manfaat bagi lingkungan. Pada laboratorium, ketiga kandidat dapat berkontribusi terhadap perambatan internal meskipun hanya satu payload melewati shutter lingkungan. Pada validasi autentik, keputusan Brain sendiri mengendalikan pembacaan yang dijalankan dan keadaan aktuator. Kedua lingkup ini dilaporkan terpisah.

**3. Representasi konsekuensi dan referensi**

Untuk binding versi 1, observasi yang sudah tersedia disusun sebagai

\[
T.C=\operatorname{Cue}.C\Vert\operatorname{Cue}.S,
\quad T.D=\operatorname{Cue}.D\Vert O.C\Vert O.D,
\quad T.S=[\operatorname{Output}]\Vert O.S.
\]

Urutan frame dan anggota populasi dipertahankan. Setiap hubungan menyimpan `ConductanceRef{Outcome,Slot}`; pola observasi menyediakan isi dan kelompok hubungan. `ObservationBinding.Observations` mengakumulasi pengalaman. Tidak ada daftar sinaps dari evaluator dan tidak ada reward skalar evaluator pada jalur ini.

| Informasi | Keadaan aktual | Pemakaian dan batas |
| --- | --- | --- |
| Identitas sinaps | `Event.Edge`, jenis, tanda, lag; referensi Registry | Tersedia dan dipakai untuk relasi penerima serta readiness |
| Identitas kejadian | Episode, K, Step, Slot, phase pada witness | Tersimpan; diperlukan validasi/alamat, magnitude kejadian tidak dibaca gain |
| Waktu dan urutan | At per event, Step/K dan ProducerEnd | Urutan mikrostep tersedia; timestamp fisik terpisah untuk setiap frame dalam satu event tidak tersedia |
| Amplitudo dan confidence | Signed/Confidence origin dan Uses; trace penuh pada bukti eksternal | Tersedia pada witness terpilih; bukan representasi lengkap isi informasi |
| Isi populasi | `Pending.Cue`, `Consequence`, pola observasi | Identitas diskret dan urutan tersedia; gain kemudian memproyeksikannya menjadi alignment |
| Representasi vektor | Registry dan populasi Brain melalui NodeID | Dapat direferensikan tanpa menyalin ke witness; representasi historis persis memerlukan versi/checkpoint bila vektor telah berubah |
| Nilai sensor kontinu | Ada di operasi/observasi mentah sebelum encoding | Tidak seluruhnya berada di ObservationTrace; ADC pada eksperimen autentik beresolusi .001, bukan float kontinu lossless |
| Konteks | Cue.Context, Cue.Data, ContextFrames, CueDataFrames | Tersedia dan dibaca melalui pencocokan sufiks native |
| Transformasi | Delta individual/kelompok pada consumer; frame DCTrace eksternal | Witness menyimpan endpoint terbatas, bukan seluruh graf transformasi atau makna operasi |
| Pemakaian berikutnya | `DCOrigin.Uses` dan Joint.Consumer | Mencakup pulsa langkah prediksi pertama; belum menyambungkan seluruh dukungan pola ke pilihan pengetahuan |
| Kolektif | Joint, anggota, consumer dan delta | Tersimpan dan dapat mengikat konsekuensi; gain membaca union kelompok serta readiness, bukan besar Joint.Delta |
| Hasil eksternal | Pengakuan Output, observasi aktual, receipt | Pengiriman diverifikasi; receipt pulsa tidak membuktikan atribusi lengkap terhadap pilihan assessment |

Keadaan yang sama tidak digandakan ke substrat baru. Arsip menyimpan input, trace dan checkpoint untuk audit eksternal. Kompresi gzip atas berkas cadangan mempertahankan JSON native beserta SHA-256 byte aslinya; serializer Brain tidak diubah.

**4. Hukum conductance versi 1 yang berlaku**

Misalkan binding \(b\) cocok dengan cue dan seluruh sumber kelompoknya ready. `LocalAlignment` untuk receiver \(j\) dan frame \(U\) adalah

\[
\ell_j(U)=\frac1{|U|}\sum_{u\in U}\left[\mathbf1_{u=j}+\mathbf1_{u\ne j}\max_{j\to u,\,\mathrm{eksitasi}}\operatorname{clip}(w)\operatorname{clip}(c)\right].
\]

Maksimum atas himpunan kosong bernilai nol. Tidak ada nama pengetahuan yang dibaca. Hubungan inhibisi tidak dipakai sebagai tuning alignment positif pada fungsi ini. Informasi feedback yang berbeda dapat mempunyai proyeksi identik, khususnya ketika kedua sensor belum mempunyai hubungan tuning dengan receiver.

Untuk frame konsekuensi stimulus \(U_1,\dots,U_m\),

\[
z_j=\frac{\sum_{i=1}^m i\ell_j(U_i)}{m(m+1)/2},\qquad
\phi_{jb}=\frac{z_j+\sum_{V\in\mathrm{payload}_b}\ell_j(V)}{1+|\mathrm{payload}_b|}.
\]

Payload adalah bagian Data setelah prefix Cue.Data. Gain aktual menjadi

\[
g_j=1+\frac{\sum_b n_b(\phi_{jb}-1)}{1+\sum_bn_b}
=\frac{1+\sum_bn_b\phi_{jb}}{1+\sum_bn_b}.
\]

Untuk versi ini, \(\phi\in[0,1]\) sehingga \(1/(1+N)\leq g\leq1\). Ia dapat mengubah pilihan dengan menekan jalur yang berbeda secara relatif. Pengulangan tidak berarti penguatan bobot di atas baseline. Pada satu kelas pengalaman yang sama,

\[
g(N)=\frac{1+N\phi}{1+N}\longrightarrow\phi.
\]

`Observations` dipakai langsung oleh gain. Frequency, Weight dan Confidence pola konsekuensi juga berubah melalui learner pola yang tersedia, tetapi bukan faktor langsung pada rumus gain versi 1 ini. Keadaan tersebut dapat berpengaruh pada pembacaan pola lain bila pola tersebut eligible. Native activity/predictive plasticity tetap memiliki jalurnya sendiri.

Versi 0 mempunyai hukum overlap sensory yang berbeda dan dapat memberi gain di atas satu. Runtime aktual menandai feedback baru sebagai versi 1. Penelitian tidak mengganti versi atau membuat varian baru untuk mengejar skor.

**5. Mengapa R membantu dan mengapa O+R kadang lebih buruk**

Pada sirkuit native tiga sumber, context menentukan shutter fisik yang terbuka. Payload yang terukur, bukan daftar relevansi evaluator, membentuk R. O adalah detektor bersama. C memakai payload itu; D memakai detektor lalu payload. Informasi biasa tanpa pengakuan penggunaan dan paparan identik tanpa binding menjadi kontrol.

Skor laboratorium memakai decoder argmax tetap pada tiga aktivasi receiver hasil preview native, bukan PredictionAssessment atau gerbang pelepasan runtime. Decoder ini dideklarasikan sebagai instrumen tugas; peningkatan skornya tidak sendirian membuktikan seluruh pemilihan manfaat native. Setelah 100 pengalaman bervariasi, C mencapai 100% pada dua panel; D mencapai 97,5% pada panel utama dan 50% pada amplitudo baru. Paparan tanpa kredit masing-masing 35% dan 35,4167%. Menambah O menambah informasi tetapi juga menambah alignment bersama bagi seluruh receiver. Dengan \(a=\ell_j(O)\) yang mirip antarpenerima,

\[
\phi_{\mathrm{benar}}=(a+2)/3,\qquad
\phi_{\mathrm{lain}}=a/3.
\]

Ketika native coactivity memperbesar proyeksi receiver ke detektor bersama, batas rasio gain tetap terbatas meskipun N membesar. Pada amplitudo yang sangat berbeda, jalur yang salah dapat tetap menang. Karena itu D tidak meningkat monoton pada seluruh tahap.

Intervensi setelah baseline menghapus sementara proyeksi receiver→detektor hanya selama probe. Pada langkah probe pertama receiver belum merupakan sumber aktif, sehingga penghapusan ini mengisolasi pembacaan tuning detektor pada gain, tanpa mengatur bobot manual. Pada checkpoint D n=100, hasil panel amplitudo baru berubah dari 120/240 menjadi 240/240. Semua proyeksi kemudian dipulihkan dan hash Brain/Engine diperiksa. Ini melokalisasi dilusi melalui tuning bersama; intervensi tersebut tidak dijadikan kandidat permanen atau klaim pembelajaran baru.

**6. Kegagalan prediksi native dan perbaikan konteks yang terbatas**

Prediksi native menyimpan populasi pengetahuan berikutnya dalam `ObservationPrediction`. Pengamatan fisik sesudah pengetahuan itu benar-benar dipakai bukan selalu kejadian neural yang diprediksi tadi. Jika kedua proses disambung sebagai penerus observasi yang sama, `ApplyObservedPatternFeedback` menerapkan

\[
\Delta w_k=-\gamma\,\operatorname{clip}(\mathrm{error})\operatorname{clip}(\mathrm{credit}_k)
\]

ketika neuron result pola tidak hadir pada observasi fisik. Pada feedback pertama yang disejajarkan, bobot empat pola lama turun sekitar .062248 pada Brain raw dan .086212 pada Brain edge. Confidence turun separuh delta bobot. Nilai ini berasal dari pengukuran, bukan parameter yang diatur penguji.

Ablasi hanya pada peta `ObservationPrediction.Patterns` mencegah penurunan tersebut sambil membiarkan sumber, prediksi, plastisitas sinaps/representasi, pending dan pengaitan konsekuensi tetap berjalan. Penggunaan batas episode fisik yang sudah tersedia juga mencegah penurunan. Feedback tetap menunjuk producer melalui `ObservedFeedbackTo`, sehingga pengaitan UNCA tidak hilang. Perbaikan yang diterapkan pada kontrak pengalaman adalah batas konteks tersebut, bukan hukum adaptasi baru.

Kontrak awal menurunkan keberhasilan autentik dari 24/96 menjadi 0/96; kontrol paparan juga turun. Setelah koreksi, faktual, tertukar dan tanpa binding tetap 24/96; generalisasi tetap 10/32. Melindungi kemampuan awal bukan peningkatan kemampuan. Selisih faktual terhadap kontrol yang sama-sama memakai batas fisik yang benar adalah nol.

**7. Batas pengaitan operasional pada Brain autentik**

Trace `DCUse` mengukur pemakaian pulsa, sedangkan assessment pengetahuan membaca dukungan pola. Pada pilot dan audit kandidat, relasi fisik yang terikat harus dilaporkan apa adanya. Tidak boleh memberikan kredit kepada semua neuron pembaca hanya karena ID-nya muncul dalam pola. `Group.Patterns` pada jalur DCCT yang diamati kosong, sehingga pola pemilih tidak otomatis memperoleh conductance. CPSA preview yang diwarisi belum merupakan pengaitan operasional seluruh asal sinaptik dukungan pola.

Pencocokan Cue.Data versi 1 juga mensyaratkan sufiks populasi lengkap. Detail nilai kontinu telah tersedia dalam frame ADC, tetapi record nilai yang berbeda tidak otomatis menjadi binding eligible pada keadaan baru. Audit `stored-signal-use.json` menghitung gain terhadap cue pengalaman dan cue panel baru, dengan callback readiness yang selalu true untuk menghilangkan ketidakpastian readiness. Gain satu pada batas atas eligibility tersebut tidak dapat dibuat nonunit dengan menyaring kelompok lebih lanjut.

Dengan demikian ada tiga tingkat yang berbeda: trace dapat benar terhadap pulsa yang diukurnya; binding dapat menerima observasi lengkap; pembaca pilihan tetap dapat tidak terpengaruh. Hasil ini tidak membenarkan menambahkan seluruh sinaps atau membuang DCCT individual/kolektif. Pekerjaan yang belum terbukti adalah pengaitan kausal antara dukungan yang dipakai assessment dan hukum adaptasi yang membaca informasi itu.

Audit aktual kandidat yang memakai batas fisik benar menemukan 100 receipt pada setiap Brain, semuanya mengikat relasi 371→371. Proyeksi seluruh frame konsekuensinya ke receiver tersebut bernilai nol. Gain untuk cue pengalaman yang sama adalah .5, sedangkan seluruh 128 cue panel baru memberi gain satu bahkan ketika readiness dipaksa lolos. Brain raw tidak mempunyai conductance pola; Brain edge mempertahankan 32 conductance pola yang sudah ada pada induknya. Jalur DCCT ini tidak menambahkan penerima pola pemilih. Jadi informasi konsekuensi tersimpan, tetapi isi faktual dan tertukar runtuh ke proyeksi lokal yang sama; pada keadaan baru binding numerik itu juga tidak eligible.

**8. Inferensi, retensi, dan biaya**

\(\Delta A\), \(G_{isi}\), \(G_{kredit}\), dan \(G_{konfirmasi}\) dihitung oleh evaluator eksternal. Delapan aliran latihan laboratorium dan tiga aliran per Brain autentik merupakan unit pengulangan; ratusan baris probe dan ribuan koordinat trace tidak diperlakukan independen. Dua Brain mempunyai leluhur pendidikan bersama. Bootstrap mengondisikan pada topologi serta panel tetap dan tidak membuktikan transfer lintas topologi.

Pola dukungan native, matcher temporal asli dan plafon numeriknya tidak diubah. Retensi setelah perbaikan konteks mempertahankan seluruh 512 nilai pembacaan, 432 rute L1 dan 432 STOP. Kontrak awal merusak rute/STOP menjadi 264/432 walaupun seluruh 512 nilai tetap identik. E1 mempertahankan 35/36, bukan dinaikkan menjadi 36/36 dalam pelaporan. Semua kegagalan tetap dicatat.

Penambahan receipt tertutup bertumbuh linier pada N yang diuji. Pembacaan gain memindai referensi yang tersedia dan memeriksa konteks serta readiness; biayanya bergantung jumlah binding, panjang frame dan anggota kelompok. Snapshot mengklon receipt yang sudah ada. Pengulangan tidak membuktikan batas memori jangka panjang. Benchmark memisahkan perambatan, pengaitan tanpa serialisasi receipt, dan biaya proses lengkap yang mencakup probe/pemulihan. Tidak ada optimasi atau arsitektur penyimpanan baru pada Engine.

Keputusan matematis dan eksperimen: **pembelajaran penggunaan informasi diterima terbatas pada sirkuit native yang diuji; UNCA Phase II pada pemilihan Ordering/Distance masih perlu perbaikan dan belum lulus**.

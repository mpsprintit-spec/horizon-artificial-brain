# Matematika pembelajaran manfaat pilihan Horizon

## Observasi dan konsekuensi fisik

Untuk dua reservoir, $x_i$ adalah pembacaan pra-tindakan dan $g_i$ sasaran. Sensor pilihan mengirim $z_i=(x_i-g_i)^2$. Pengkodean yang sama berlaku pada kedua kanal. Nilai ini kontinu. Biaya, hasil prakiraan dan pilihan optimal belum tersedia pada input sensor. Kanal termal memakai fungsi pertukaran kalor Phase I. Kanal fluida memakai transisi volume Phase II. Masing-masing menghasilkan $y_i$ pada saat aktuasi. Jika hasil pembaca dirilis dan dipakai oleh aktuator, prakiraan V6 adalah $\hat y_i$.

$$
 a_i=\begin{cases}\operatorname{clip}_{[-1,1]}(g_i-\hat y_i)&i\in S,\\0&i\notin S,\end{cases}\qquad
 e_i=y_i+a_i-g_i,\qquad U=-\frac12\sum_i e_i^2-0{,}04 n_{\rm baca}.
$$

$S$ mencatat pembaca yang dirilis dan $n_{\rm baca}$ menghitung pembacaan aktual yang dicoba. Simulator mengamati $e_i$ dan jumlah operasi. Nilai manfaat yang dijurnal berasal dari pengamatan tersebut. Evaluator menghitung $S^*=\{i\mid (y_i-g_i)^2/2>0{,}04\}$ untuk subpanel instrumen tersedia dan mengukur selisih $U^*-U$ terhadap aksi dengan prakiraan sempurna. Evaluator memakai $y_i$ setelah aksi. Simulasi mengirim $U$ ke learner tanpa identitas $S^*$. Panel dengan sensor dilepas membatasi pembanding ideal pada kanal yang tersedia.

## Dukungan dan estimasi

Kualitas pencocokan pola $j$ adalah $q_j=m_jb_j$, perkalian kecocokan data dan konteks. Pola dengan $q_js_j=\max_k q_ks_k>0$ masuk ke peta kredit L1, dengan $s_j$ jumlah bingkai spesifik. Dukungan relatif adalah $q_j(q_js_j/\max_k q_ks_k)^4$. L1 memilih penerus berdasarkan rerata aktivasi.

Kode membaca himpunan affordance L1 yang telah dikalibrasi merata sebelum pengamatan hasil. Setiap alternatif $a$ memiliki hubungan L1 eksak ke operasi dan kepala V6 yang memprediksi konsekuensinya. Tiap kepala mengikuti hukum V6 yang sama.

$$
 \hat U_a(x)=\mathrm{clip}_{[-1,1]}\bigl(b_a+\textstyle\sum_j w_{aj}f_j(x)\bigr), \qquad
 \widehat B_a=\min(2,m_a+\textstyle\sum_j|w_{aj}|\epsilon_j+\epsilon_{\rm fp}).
$$

Sparse precision meminimalkan galat kuadrat ditambah penalti $\sum_j\lambda_j|w_j|$, dengan $\lambda_j=\mathrm{toleransi}(\mathrm{RMS}_j+\epsilon_{j,\max})/32$. Pemecahan dilakukan lewat koordinat terbatas pada $[-7{,}99,7{,}99]$. Galat diukur ulang pada data Check, dan proposal hanya masuk Brain melalui pemeriksaan retensi V6. Arm E memilih $\arg\max_a\hat U_a$ ketika semua opsi teralamat dan kepala memenuhi ambang toleransi 0,065. Ketika perkiraan belum lengkap jalur memilih lewat pembacaan L1 yang tersedia. Perbandingan memakai estimasi titik setelah setiap kepala lolos gate presisi.

## Atribusi, pengaitan dan adaptasi

1. Atribusi. Intervensi memutus pengaruh perkiraan manfaat pada pilihan atau menghilangkan koefisien terdidik pada salinan eksperimen. Perbedaan keputusan atas input yang sama mengukur pengaruh komponen terhadap skor akhir.
2. Pengaitan. Receipt membawa populasi pilihan, bukti pembacaan V6 dan jejak operand, serta identitas observasi pra-tindakan, revisi dan outcome. Tiket mengikuti eksekusi native. Pengakuan mendahului pembacaan meter. C mempunyai pasangan angka yang sama pada dunia tertib. D mengikatnya ke identitas episode dan aksi.
3. Adaptasi. Pasangan fitur dan manfaat teramati masuk ke CompileNumericalTransitionTarget dan LearnCompositionWithDiagnosis. Jalur E memakai perkiraan itu di pemilihan sebelum aktuasi baru, dengan checkpoint yang sama dengan D. G memakai hasil donor yang terukur dan sengaja salah alamat. B memakai tanda deviasi. A mendapat paparan yang sama tanpa materi fitting.

## C dan E1 dalam notasi yang sama

Untuk operasi komputasi $a_t$ pada fitur pra-tindakan $x_t$, nilai kontrol native adalah $Q_a=b_a+w_a^\top x_t$. Kode memakai $G_T=r-c_T$ dan $G_t=-c_t+\gamma[(1-\lambda)Q_{a_{t+1}}(x_{t+1})+\lambda G_{t+1}]$. Residual $\delta_t=G_t-Q_{a_t}(x_t)$ memberi pembaruan pada sinaps keluaran aksi sebesar $\alpha\delta_t x_t/\max(1,\lVert x_t\rVert^2)$, dijumlahkan per tepi dan dibatasi ke wilayah bobot yang diizinkan. Kontras fitur memperbarui berdasarkan $(G_A-G_B)-(Q_A-Q_B)$ dan $x_A-x_B$. Kontras aksi memberi pembaruan bertanda berlawanan pada dua operasi dari keadaan yang sama. Alamat operasi C/E1, PatternID L1, query V6 dan indeks lane mengikuti kontrak masing-masing.

## Kriteria penerimaan

Ambang beku ialah 80% pada panel tertahan, selisih minimal 10 poin persentase bila ruang perbaikannya mencukupi, penurunan minimal 10 poin pada ablasi, dan 95% precision serta recall pengaitan. Hilangnya retensi historis menggugurkan penerimaan kandidat. Performa dekat batas biaya, kanal absen, dan transfer antarpengetahuan diperiksa terpisah.

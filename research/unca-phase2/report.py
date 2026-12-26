"""Generate the report and a scientific figure from completed raw results."""
import json,pathlib,re,statistics,subprocess,sys
root=pathlib.Path(sys.argv[1]).resolve();e=root/'evidence';r=json.loads((e/'results.json').read_text())
assert r['authentic_raw']['complete'] and r['authentic_edge']['complete']
def curve(ex,panel,n,arm):return next(x for x in r[ex]['curves'] if x['phase']=='immediate' and x['panel']==panel and x['n']==n and x['arm']==arm)
def score(x):return f"{100*x['mean']:.2f}%"
def retention(kind,condition):
 p=e/f'delayed-{kind}'/condition;assert (p/'complete.json').exists()
 b=json.loads((e/f'baseline-{kind}/readers.json').read_text());a=json.loads((p/'readers.json').read_text());routes=json.loads((p/'integrated.json').read_text());ae=json.loads((p/'ae.json').read_text());base=json.loads((e/f'baseline-{kind}/ae.json').read_text())
 return dict(numeric_identical=sum(x['supported']==y['supported'] and x['value']==y['value'] for x,y in zip(b,a)),max_numeric_drift=max(abs(x['value']-y['value']) for x,y in zip(b,a)),routes=sum(x['matchingRoute'] for x in routes),STOP=sum(x['result']['Why']=='learned-stop' for x in routes),C_correct=round(ae['ad']['C']['Accuracy']*6),E1_correct=round(ae['e1']['Accuracy']*36),AD_min_margin=min(min(ae['ad'][q]) for q in ['A','B','D']),AD_max_margin_drift=max(abs(x-y) for q in ['A','B','D'] for x,y in zip(base['ad'][q],ae['ad'][q])),E1_regret=ae['e1']['Regret'])
ret={k:{c:retention(k,c) for c in ['ordinary','separate','separate-unbound']} for k in ['raw','edge']}
def benchmarks(p):
 groups={}
 for name,ns,byte,alloc in re.findall(r'^(Benchmark\S+)\s+\d+\s+([\d.]+)\s+ns/op\s+(\d+)\s+B/op\s+(\d+)\s+allocs/op',p.read_text(),re.M):groups.setdefault(name,[]).append((float(ns),int(byte),int(alloc)))
 return {k:dict(ns_median=statistics.median(v[0] for v in a),bytes_median=statistics.median(v[1] for v in a),allocations_median=statistics.median(v[2] for v in a)) for k,a in groups.items()}
bench=benchmarks(e/'benchmark-candidate.log');r['retention_after_actual_time_and_other_context']=ret;r['benchmarks']=dict(parent=benchmarks(e/'benchmark-parent.log'),candidate=bench)
signal={}
for k in ['raw','edge']:
 q=json.loads((e/f'signal-use-{k}/stored-signal-use.json').read_text());signal[k]=dict(receipts=q['receipts'],physical_relations=q['credited_physical_relations'],pattern_conductances=q['patterns_with_conductance'],novel_gains=sorted({x['gain_with_all_groups_ready'] for x in q['novel_probes']}),training_cue_gains=sorted({x['gain_with_all_groups_ready'] for x in q['stored']}),feedback_projection=sorted({v for x in q['stored'] for v in x['local_projection']}))
r['stored_signal_audit']=signal;(e/'results.json').write_text(json.dumps(r,indent=2))
revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root/'horizon',text=True).strip()
arm_names={'A':'Tanpa feedback','B':'Hasil aktual O','C':'Bukti penggunaan R','D':'O + R faktual','E':'Feedback tertukar','F':'Pengulangan R tanpa binding','G':'Paparan D tanpa binding','H':'D, conductance diablasi saat probe'}
arms='\n'.join(f"| {a} | {arm_names[a]} | {score(curve('circuit','primary',100,a))} | {score(curve('circuit','held',100,a))} |" for a in 'ABCDEFGH')
learning='\n'.join(f"| {n} | {score(curve('circuit','primary',n,'C'))} | {score(curve('circuit','primary',n,'D'))} | {score(curve('circuit','primary',n,'G'))} | {score(curve('circuit','held',n,'D'))} |" for n in [0,1,5,10,25,50,100])
ret_rows='\n'.join(f"| {k}, {c} | {v['numeric_identical']}/512 | {v['routes']}/432 | {v['STOP']}/432 | {v['C_correct']}/6 | {v['E1_correct']}/36 |" for k,cc in ret.items() for c,v in cc.items())
bench_rows='\n'.join(f"| {name.replace('BenchmarkUNCAPhase2','')} | {v['ns_median']:,.0f} | {v['bytes_median']:,.0f} | {v['allocations_median']:,.0f} |" for name,v in bench.items() if name.startswith('BenchmarkUNCAPhase2'))
ci=next(x for x in r['circuit']['contrasts'] if x['phase']=='immediate' and x['panel']=='primary' and x['n']==100 and x['name']=='credit')
max_margin=max(v['AD_max_margin_drift'] for v in [ret[k]['separate'] for k in ret])
doc=f'''**Horizon — UNCA Phase II: contribution trace, learning signal dan akumulasi pengalaman**

Eksperimen sudah dijalankan. Adaptasi sinaps pada sirkuit native memperbaiki prediksi pada readout tiga port yang ditetapkan sebelum pengujian. Manfaat tersebut belum tercapai pada pemilihan Ordering/Distance di dua Brain autentik. **Phase II belum lulus.**

Induk sumber: `cd886bd6fd68c2df1eeae0b8e0b6956f6488bf63`. Sumber penelitian akhir: `{revision}`. Seluruh perubahan sumber berada pada harness penelitian dan dokumentasi; hukum Engine, matcher temporal asli, DCCT individual/kolektif, serta Brain resmi dipertahankan. Tidak ada merge atau promosi kandidat.

| Penilaian | Bukti dan keputusan |
| --- | --- |
| Tujuan | Memisahkan mutu trace, isi feedback, pembacaan adaptasi, serta pengalaman berulang |
| Implementasi | Komponen native dijalankan langsung, kemudian seluruh pipeline runtime dipakai pada Brain autentik |
| Pengujian | A–H; 0/1/5/10/25/50/100 pengalaman; 8 aliran laboratorium; 3 aliran per Brain autentik; kontrol konteks, ablasi, atribusi dan retensi |
| Keputusan | Pembelajaran sirkuit diterima dalam cakupan panel; pengaitan konteks fisik diperbaiki; pemilihan manfaat autentik perlu perbaikan |
| Langkah berikutnya | Menghubungkan kontribusi yang benar-benar dipakai assessment dengan adaptasi yang membaca isi konsekuensi; tidak mengganti DCCT yang sudah benar pada pulsa |

**Pemulihan dan kontrak percobaan**

SHA-256 arsip induk cocok: `98263d70ef20005df9ac8b7a70140375bc4896f901f753e1fe247f725447abad`. Seluruh 2.608 entri manifest awal lolos, Git dipulihkan dan diperiksa, lalu source dikompilasi dengan Go 1.22.12. Pengembangan dilakukan pada clone terisolasi. Arsip induk serta semua bukti mode temporal 1–5 tetap tersedia sebagai arsip; penelitian lanjutan memakai hukum asli.

Panel, seed, toleransi 1e-10 untuk efek numerik, target kelulusan dan metode pengukuran dibekukan sebelum hasil utamanya dibaca. Evaluasi tidak menjadi pendidikan tambahan: preview memeriksa hash Brain/Engine, dan checkpoint dipulihkan ke salinan terpisah. Tidak ada label relevansi, daftar sinaps, jawaban panel tersembunyi, atau reward skalar evaluator yang diberikan sebagai feedback.

Laboratorium memakai tiga sumber, tiga receiver dan consumer bersama dengan bobot awal homogen sebagai konstruksi fixture. Lingkungan shutter terpisah menjalankan Engine native dengan inhibisi dan membaca payload yang benar-benar lewat. R dihasilkan dari operasi tersebut. Skor laboratorium dibaca oleh decoder argmax tetap atas tiga aktivasi receiver hasil preview native. Decoder tersebut merupakan instrumen output, bukan PredictionAssessment atau pelepasan keputusan runtime; ambang/converge runtime tidak diuji oleh skor itu. Ini bukti adaptasi terhadap tugas readout yang dideklarasikan, bukan bukti seluruh pemilihan manfaat native. Tahap autentik berikutnya secara khusus menguji pilihan runtime dan lingkungan yang dipengaruhi keputusan Brain.

Pada Brain autentik, antecedent historis dikenali dipasangkan dengan keadaan alat secara independen dari jawaban. Nilai fisik, tujuan fisik dan kondisi perangkat tersedia melalui sensor sebelum pemilihan. Hanya populasi yang benar-benar dikeluarkan Brain memilih pembacaan native yang dieksekusi. Input/output pembacaan yang terlaksana membentuk R; keadaan, aliran dan kehilangan fisik membentuk O. Tidak ada operasi yang dipilih oleh evaluator sebagai pengganti keputusan Brain.

**Hasil laboratorium**

| Perlakuan | Isi pembelajaran | Utama, n=100 | Amplitudo baru, n=100 |
| --- | --- | --- | --- |
{arms}

| Pengalaman | C utama | D utama | G utama | D amplitudo baru |
| --- | --- | --- | --- | --- |
{learning}

D mengungguli G sebesar 62,50 poin persentase pada panel utama dan 14,58 poin pada panel amplitudo baru. Interval bootstrap kondisional untuk selisih utama: {100*ci['low']:.2f}–{100*ci['high']:.2f} poin. Interval akhir tersebut degenerat karena delapan skor akhir sama; ini tidak berarti ketidakpastian lintas topologi atau populasi kasus nol. C juga mengungguli pengulangan biasa F. Feedback tertukar merusak ketepatan dengan kelas feedback, jumlah kejadian dan panjang paparan yang sama. Pada sirkuit, histogram tiga payload dapat berbeda satu kejadian akibat rotasi 100 pengalaman; penyamaan multiset yang persis diverifikasi pada tahap autentik. Dengan demikian hasil tidak dapat diterangkan oleh pengulangan representasi saja.

Terdapat batas yang terukur: D lebih buruk daripada C pada amplitudo baru dan sedikit menurun setelah tahap 50. Observasi detektor bersama memberi alignment kepada semua receiver, sehingga mengaburkan informasi R yang membedakan mereka. Intervensi pada proyeksi bersama hanya selama probe mengubah hasil D n=100 dari 120/240 menjadi 240/240; hubungan dan hash kemudian dipulihkan. Ini bukti penyebab dilusi pada hukum yang ada, bukan kandidat yang menghapus koneksi secara permanen.

**Hasil Brain autentik dan pengaitan konteks**

Seluruh 4.800 pengalaman utama autentik selesai: delapan perlakuan × tiga aliran × dua Brain × 100 pengalaman. Pada keenam pasangan D/E, multiset feedback akhir identik. D/G juga menerima paparan faktual yang identik, dan D/H memiliki riwayat faktual identik. Jadi kegagalan membedakan perlakuan bukan sekadar akibat jumlah paparan yang berbeda.

Kontrak awal memperlakukan pengamatan fisik sebagai penerus langsung dari prediksi populasi pengetahuan. `ApplyObservedPatternFeedback` menurunkan confidence pola lama ketika populasi fisik berbeda dari populasi pengetahuan yang diprediksi. Akibatnya keberhasilan utama turun dari 24/96 menjadi 0/96 pada seluruh perlakuan berfeedback, termasuk kontrol tanpa binding. Tanpa feedback, hasil tetap 24/96.

Ablasi hanya pada kredit pola prediksi tersebut mencegah penurunan. Pengamatan fisik kemudian diberi batas episode yang sesuai memakai API yang sudah tersedia; receipt UNCA tetap mengikat producer aktual. Tidak ada hukum belajar baru atau pembekuan plastisitas. Setelah koreksi, hasil faktual, tertukar dan tanpa binding semuanya tetap 24/96; generalisasi pada dua keluarga alat baru tetap 10/32. Gain kemampuan terhadap kontrol adalah nol. Mempertahankan kemampuan awal tidak dihitung sebagai peningkatan belajar.

Eksperimen koreksi merupakan diagnosis satu aliran per Brain, dengan semua titik 0–100 dan kontrol terarah. Delapan perlakuan utama sebelumnya tetap dilaporkan lengkap. Tidak ada klaim validasi baru tiga aliran untuk kontrak yang telah dikoreksi. Operasi gabungan tidak muncul secara mandiri; pengalaman tindakan karena itu belum mencakup seluruh alternatif penggunaan kedua pengetahuan.

**Jawaban atas 12 pertanyaan penelitian**

1. **Jejak kontribusi cukup?** Cukup untuk efek pulsa individual/kolektif pada sirkuit yang diuji. Precision dan recall masing-masing 100% pada tujuh fixture dengan efek positif; galat finite contrast maksimum 2,23×10⁻¹⁶. Belum cukup sebagai atribusi seluruh pilihan pengetahuan autentik.
2. **Sinyal pembelajaran cukup?** R dan D cukup menghasilkan manfaat pada sirkuit; O saja pada lingkungan itu tidak membedakan sumber. Pada Brain autentik observasi fisik dan angka tersimpan, tetapi proyeksi yang dibaca sinaps tidak membedakan isinya.
3. **Informasi lama yang kembali sebagai bukti bermanfaat?** Ya, pada laboratorium: C dan D mengungguli pengulangan tanpa pengaitan. Belum ada manfaat autentik terhadap kontrol.
4. **Hukum adaptasi memakai informasi tersebut?** Ya secara terbatas melalui `LocalAlignment`, kecocokan cue dan jumlah observasi. Magnitude witness tersimpan tidak langsung dibaca setelah kelompok penerima ditetapkan. Dua witness berbeda dengan kelompok dan input binding sama menghasilkan adaptasi yang identik.
5. **Pengalaman berulang meningkatkan ketepatan?** Ya pada sirkuit; bukan monoton pada seluruh panel. Pada pemilihan autentik, 100 pengalaman tidak memberi keuntungan terhadap kontrol yang memakai batas konteks benar.
6. **Komponen penyebab kegagalan?** Salah penerapan prediksi native terhadap pengamatan fisik; proyeksi feedback menjadi alignment yang sama; pencocokan Cue.Data mengikat keadaan numerik spesifik; dan belum tersambungnya kredit pulsa dengan seluruh dukungan assessment. Variasi tindakan juga belum mencakup penggunaan gabungan mandiri.
7. **Perubahan berdasarkan bukti?** Batas konteks observasi fisik diperbaiki memakai mekanisme existing. Perubahan kode hanya menambah pengujian, audit, penyimpanan bukti dan reproduksi. Tidak ada perubahan hukum komputasi atau bobot/prioritas manual.
8. **Kemampuan yang meningkat?** Pemilihan payload pada sirkuit native tiga sumber. Pemilihan manfaat Ordering/Distance belum meningkat. Perbaikan retensi akibat kontrak konteks dilaporkan sebagai perlindungan kemampuan lama.
9. **Generalisasi?** D positif pada amplitudo baru dalam representasi/topologi tetap; C mencapai 100%. Pada keluarga alat baru autentik tidak ada peningkatan. Tidak ada klaim transfer lintas topologi atau universalitas.
10. **Kemampuan lama bertahan?** Sesudah koreksi dan pemajuan jam native nyata berikut observasi lain, 512 nilai numerik identik, L1/STOP 432/432, C 6/6 dan E1 35/36. Margin A/B/D tetap positif tetapi dapat berubah sampai {max_margin:.6f}; kesetaraan seluruh angka internal tidak diklaim.
11. **Biaya sumber daya?** Diukur lewat benchmark komponen dan resource proses; rincian di bawah dan hasil mentah. Receipt/observasi tetap tumbuh dengan pengalaman. Batas memori jangka panjang belum dibuktikan.
12. **Target kelulusan?** Belum. Selisih faktual terhadap kontrol autentik nol, generalisasi manfaat tidak meningkat, dan atribusi seluruh pilihan belum terbukti. Standar 10 poin tidak diturunkan.

Audit penyebab paling langsung pada kandidat autentik: 100 receipt mengikat relasi 371→371. Semua frame konsekuensi mempunyai alignment nol terhadap penerima tersebut. Gain pada cue lama adalah 0,5, tetapi seluruh 128 cue baru memberi gain satu bahkan bila readiness selalu diizinkan. Raw tidak memiliki conductance pola; edge mempertahankan 32 conductance pola yang sudah ada pada induk. Jalur DCCT ini tidak menambahkan conductance pada pola pemilih. Informasi tersedia dalam penyimpanan, tetapi jalur yang menentukan pilihan belum memakai informasi tersebut secara efektif.

**Retensi dengan waktu native benar-benar dimajukan**

| Brain dan kontrak | Nilai numerik identik | Rute L1 | STOP | C | E1 |
| --- | --- | --- | --- | --- | --- |
{ret_rows}

Semua baris di atas telah menerima jeda native yang sama dan observasi konteks lain pada salinan kandidat. Kontrak awal gagal retensi rute, walaupun angka numeriknya tetap. Nilai awal numerik sendiri hanya 477/512 dalam toleransi .025; mempertahankan 512 nilai bukan mengklaim semua 512 jawaban awal benar.

**Biaya aktual**

| Komponen/tahap | Median ns/op | B/op | alokasi/op |
| --- | --- | --- | --- |
{bench_rows}

Pada laboratorium D, canonical Brain meningkat 13.291→53.649 byte, enam pola terbentuk, receipt menjadi 161.483 byte dan witness 127.216 byte pada n=100. Delapan perlakuan × delapan aliran (6.400 pengalaman beserta probe, log dan checkpoint) memerlukan sekitar 7,09 detik; peak RSS 90,54 MiB. Ini biaya harness lengkap sirkuit kecil, bukan estimasi kebutuhan seluruh Brain.

Proses lanjutan autentik raw dan edge masing-masing 435,78 dan 618,60 detik, peak RSS sekitar 364,35 dan 362,51 MiB. Durasi tersebut mencakup tahap yang belum selesai sebelumnya, evaluasi, serialisasi, kompresi cadangan dan pemulihan; tidak diperlakukan sebagai latensi satu inferensi. CPU, RAM, waktu, byte dan alokasi per tahap tersedia pada berkas resource. Benchmark induk dan kandidat juga disertakan; kode komputasinya sama sehingga perbedaan waktu antarproses tidak dianggap peningkatan/penurunan hukum Engine.

Pada n=100 autentik, 100 pola observasi binding baru dan sekitar 0,73–0,74 MB receipt tercatat per perlakuan faktual. JSON native tidak diganti. Cadangan kerja dikompres secara lossless setelah round-trip restore; paket akhir mengembalikan byte JSON aslinya beserta manifest.

**Ketidakpastian, arsip dan reproduksi**

Delapan aliran latihan sirkuit memakai satu topologi dan satu panel tetap; bootstrap hanya menggambarkan variasi aliran itu. Tiga aliran per Brain adalah unit pengulangan autentik. Kedua Brain berbagi riwayat pendidikan. Ribuan koordinat atribusi serta ratusan baris dari trace yang sama tidak dihitung sebagai percobaan independen. Inhibisi, redundansi dan rekuren sudah diuji pada atribusi/pengaitan, belum pada seluruh jenis pembelajaran manfaat.

Konstruksi fixture yang semula mempunyai timestamp berbeda dikoreksi menjadi checkpoint induk identik. Sensor yang sudah ada pada Brain edge dipakai kembali setelah pemeriksaan identitas dan bit ADC. Pengujian yang terputus karena ruang kerja penuh disimpan sebagai kegagalan harness; hanya kondisi yang lengkap dihitung dan bagian lain dijalankan ulang dari induk. Semua catatan tersebut ada dalam paket. H pada Brain edge mengablasi seluruh conductance selama probe, termasuk riwayat yang diwarisi; kontrol G secara khusus mengisolasi binding baru dan paparan D/G telah diverifikasi identik.

Paket mencakup source commit/bundle, dua induk autentik, checkpoint kandidat, data dan feedback sebelum/sesudah encoding, trace, receipt, parameter, hasil mentah, kontrol, benchmark, matematika, SHA-256 dan pengujian pemulihan. `README.md` menjelaskan reproduksi dengan hukum temporal asli. `restore_verify.py` memverifikasi seluruh paket secara streaming, memulihkan source dan kedua kandidat setelah jeda/konteks lain, mengompilasi ulang, lalu membandingkan delapan berkas metrik historis pada toleransi 1e-10.

**Keputusan akhir: perlu perbaikan. Pembelajaran sinaps terbukti pada sirkuit native yang diuji; UNCA Phase II untuk manfaat pengetahuan autentik tetap terbuka.**
'''
report=root/'Horizon-UNCA-Phase-II-Validation-Laporan-13-Desember-2026.md';report.write_text(doc)
(root/'Horizon-UNCA-Phase-II-Validation-Matematika-13-Desember-2026.md').write_text((root/'horizon/research/unca-phase2/mathematics.md').read_text())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,2,figsize=(12,8),layout='constrained');colors={'C':'#1d9a78','D':'#285fc4','E':'#c94b45','G':'#777777'}
for panel,a,title in [('primary',ax[0,0],'Native circuit + fixed readout: primary'),('held',ax[0,1],'Native circuit + fixed readout: new amplitudes')]:
 for arm in ['C','D','E','G']:
  q=[curve('circuit',panel,n,arm) for n in [0,1,5,10,25,50,100]];xx=[x['n'] for x in q];yy=[100*x['mean'] for x in q]
  a.plot(xx,yy,'o-',label={'C':'R factual','D':'O + R factual','E':'Swapped','G':'Exposure, no binding'}[arm],color=colors[arm],ms=4);a.fill_between(xx,[100*x['low'] for x in q],[100*x['high'] for x in q],color=colors[arm],alpha=.10)
 a.set(title=title,xlabel='Varied experiences',ylabel='Correct (%)',ylim=(-2,103));a.grid(alpha=.2);a.legend(fontsize=8)
a=ax[1,0]
for arm,style,color in [('D','o-','#b24e48'),('G','--','#888888')]:
 q=[curve('authentic_raw','primary',n,arm) for n in [0,1,5,10,25,50,100]];a.plot([x['n'] for x in q],[100*x['mean'] for x in q],style,color=color,label='Same episode, factual' if arm=='D' else 'Same episode, unbound',ms=4)
q=[x for x in r['boundary_raw']['separate']['measurements'] if x['phase']=='immediate' and x['panel']=='primary'];a.plot([x['n'] for x in q],[100*x['correct']/x['total'] for x in q],'s-',color='#285fc4',label='Separate physical observation',ms=4)
a.set(title='Authentic Brain: primary panel',xlabel='Varied experiences',ylabel='Correct (%)',ylim=(-1,30));a.grid(alpha=.2);a.legend(fontsize=8)
a=ax[1,1];labels=['Parent','Same episode','Correct boundary'];values=[432,ret['raw']['ordinary']['routes'],ret['raw']['separate']['routes']];a.bar(labels,values,color=['#777777','#b24e48','#285fc4']);a.set(title='Historical L1/STOP after actual delay + interference',ylabel='Routes / 432',ylim=(0,470));a.grid(axis='y',alpha=.2)
for i,v in enumerate(values):a.text(i,v+7,str(v),ha='center')
fig.suptitle('Horizon UNCA Phase II — measured learning and remaining limits',fontsize=14)
fig.savefig(root/'Horizon-UNCA-Phase-II-Validation-Kurva.png',dpi=160)
print(json.dumps(dict(report=str(report),source_revision=revision,retention=ret),indent=2))

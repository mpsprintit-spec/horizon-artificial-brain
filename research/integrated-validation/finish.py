from analyse import *
from fromrows import score
from score_retention import panel
tag='Horizon-Integrated-Neural-Validation-'
parent='1362fbe9ea5d79e86e16e835663c581c3f45b9bf'
rev=subprocess.check_output(['git','-C','r','rev-parse','HEAD'],text=True).strip()
assert subprocess.check_output(['git','-C','r','rev-parse','HEAD^'],text=True).strip()==parent
ref=rd('Horizon-Cognitive-Law-Alignment-Retensi.json')
info=dict(parent=parent,revision=rev,date='2026-12-26 WIB',branch='research/integrated-validation',production_changes=False,UNCA=False,merge=False)
res=dict(info,design='Eight disjoint virtual cases per lineage. Paired runs across lineages. Repeated observations are not independent replicates. No held-out compound training.',growth=[x for x in rd('new/growth.json') if x['step']>=128])
ret=dict(info,question_lineage='Separate, no merge or retraining. Common origin 86035/86151.',comparison='All scored fields including row tallies against archived 1362fbe measured. Checkpoints reloaded. Replay verified independently.',differences=[])
for v in ['raw','edge']:
 base=ref[v]['measured'];ret[v]={};a=res[v]=rd(v+'.json')
 assert 'ledger' in a and len(a['recheck'])==7
 for k in ['recheck','ledger','trace','main']:
  assert P('new',v,k+'.log').read_text().strip().endswith('PASS')
 for s in ('measured','prior','corrected','later'):
  d=P('ret',s,v); q=P('audit','baseline' if s=='measured' else 'iv-'+s,v)
  assert (d/'run.log').read_text().strip().endswith('PASS') and (q.parent/'log').read_text().strip().endswith('PASS')
  cp=P('new',v,s+'.json');z=rd(cp);b=z['brain']
  m=dict(sequence=z['sequence'],time=z['timestamp'],bytes=cp.stat().st_size,sha256=sha(cp),neurons=len(b['neural_units']),synapses=len(b['synapses']),patterns=len(b['temporal_patterns']),populations=len(b['populations']))
  if s=='measured':assert m['sha256']==base['checkpoint']['sha256']
  assert 'seq='+str(m['sequence'])+' ' in (d/'run.log').read_text()
  if s!='measured':
   pop=rd(P('new',v,'ivpop.json'))
   m['HT_edges']=[sum(e['source_id'] in pop['iv%02dH'%i] and e['target_id'] in pop['iv%02dT'%i] and e['weight']>0 for e in b['synapses']) for i in range(8)]
  del b,z
  g=rd(q/'goals.json');data=panel(d)|dict(row_tallies=score(d),goals=[g['both_correct'],g['pairs']],continuity=rd(q/'held.json')['scores'])
  for k,x in data.items():
   if x!=base[k]:ret['differences'].append([v,s,k,x,base[k]])
  ret[v][s]=data|dict(checkpoint=m,resources=rd(d/'retention-baseline.resources.json'))
  print(v,s,m,flush=True)
 ret[v]['replay']=a['replay']
 assert a['replay']['sequence']==ret[v]['later']['checkpoint']['sequence']
print(ret['differences'])
write(tag+'Retensi.json',ret);write(tag+'Hasil.json',res)

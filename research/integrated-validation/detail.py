from analyse import *
tag='Horizon-Integrated-Neural-Validation-'
h=rd(tag+'Hasil.json');ret=rd(tag+'Retensi.json')
assert P('new/aligned.log').read_text().strip().endswith('PASS')
for v in ['raw','edge']:
 d=P('new',v);p=rd(d/'ivpop.json');a=h[v]
 for k in ['skip','h-prior','h-corrected','h-later']:
  assert (d/(k+'.log')).read_text().strip().endswith('PASS')
 a['skip_growth_HT']=[x['HT'] for x in by(rd(d/'skip.json'),'growth')]
 a['H_feedback']={}
 post=rd(d/'post.json');assert len(post)==96
 for s in ['measured','prior','corrected','later']:
  align={}
  for role in ['YQ','YQZ','Y']:
   for n in (0,64):
    z=[r for r in post if r['stage']==s and r['role']==role and r['cut']==n]
    assert len(z)==4
    align[role+'-cut'+str(n)]=dict(n=len(z),process_target=sum(x['p'] for x in z),thought_target=sum(x['t'] for x in z),process_abstain=sum(not x['process'].get('node_ids') for x in z),thought_abstain=sum(not x['thought'].get('node_ids') for x in z),same=sum(x['process'].get('node_ids')==x['thought'].get('node_ids') and x['process']['confidence']==x['thought']['confidence'] for x in z))
  ret[v][s]['alignment']=align
  if s=='measured':continue
  a['H_feedback'][s]={}
  for mode in ['measuredH','shamH']:
   z=[x for x in rd(d/('h-'+s+'.json')) if x['mode']==mode];assert len(z)==8
   a['H_feedback'][s][mode]=dict(n=len(z),delta_HT=avg(x['after']-x['before'] for x in z),activity_T=avg(x['activity'] for x in z),error=avg(x['error'] for x in z),T_predicted=sum(any(x['prior']['prediction'].get(str(j),0)>0 for j in p['iv%02dT'%x['case']]) for x in z))
 for k in ('main','cut','reverse'):
  z=a[k];z['observations_before_B']=[x['forecast_before_each_measurement'].index('B') for x in z['feedback']]
  z['mean_final_confidence']=avg(z['after']['confidence'])
  z['abstain_during_feedback']=sum(x['forecast_before_each_measurement'].count('-') for x in z['feedback'])
 print(v,a['skip_growth_HT'],a['H_feedback'],a['main']['observations_before_B'],a['cut']['observations_before_B'])
 print(ret[v]['later']['alignment'])
write(tag+'Hasil.json',h);write(tag+'Retensi.json',ret)
for v in ['raw','edge']:
 d=P('new',v);p=rd(d/'ivpop.json');a=h[v]
 for k in ['mixed','window-H','window-absent','window-refreshed']:
  assert (d/(k+'.log')).read_text().strip().endswith('PASS')
 a['history_control']={}
 for k in ['absent','refreshed']:
  rows=rd(d/('window-'+k+'.json'));z=a['history_control'][k]=arm(rows,p)
  z['recent_T_before_each_B']=[[r['data']['recent_T'] for r in rows if r['case']==i and r['op']=='feedback'] for i in range(8)]
 for m,label in [('measuredH','T_then_H_B'),('shamH','Y_then_H_B')]:
  rows=[r for r in rd(d/'window-H.json') if r['mode']==m]
  a['history_control'][label]=dict(delta_HT=[r['after']-r['before'] for r in rows],mean_T=avg(r['activity'] for r in rows),B=sum(r['B'] for r in rows))
 a['mixed']={};rows=rd(d/'mixed.json');pop=rd(d/'mixpop.json');plan=rd('new/plan.json')
 assert len(set(sum(pop.values(),[])))==32*36
 for choice in ['change','stable']:
  ids=[i for i,z in enumerate(plan) if z['change']==(choice=='change')]
  data=a['mixed'][choice]=dict(cases=ids)
  for k in ['pre','after','switch','day']:
   z=[r['data'] for r in rows if r['case'] in ids and r['op']==k];assert len(z)==len(ids)
   data[k]=metrics(z);data[k]['correct']=data[k]['B' if choice=='change' else 'T']
 print(v,[(k,z['after']['B']) for k,z in a['history_control'].items() if 'after' in z],[(k,z['day']['correct']) for k,z in a['mixed'].items()])
write(tag+'Hasil.json',h)

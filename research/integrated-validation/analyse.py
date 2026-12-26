from pathlib import Path as P
import json,statistics as S,hashlib,sys,subprocess,collections
def rd(p):return json.loads(P(p).read_bytes())
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def write(p,x):P(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def avg(x):return S.mean(list(x))
def by(a,k):return [r['data'] for r in a if r['op']==k]
def metrics(x):
 return dict(n=len(x),T=sum(r['T'] for r in x),B=sum(r['B'] for r in x),steps=[r.get('steps') for r in x],confidence=[r['last']['confidence'] for r in x],mass=[r['last']['evidence_mass'] for r in x],support=[r['last']['context_support'] for r in x],alternatives=[len(r['last'].get('alternatives',[])) for r in x])
def arm(a,p):
 out={k:metrics(by(a,k)) for k in ['wrong','pre','after','switch','day'] if by(a,k)}
 out['read_ms_median']=S.median(r['data']['ns']/1e6 for r in a if r['op'] in out)
 if by(a,'growth'):
  out['growth_HT']=[r['HT'] for r in by(a,'growth')]
  lessons=[r['data'] for r in a if r['op'].startswith('teach')]
  out['learn_ms_mean']=sum(z[1] for z in lessons)/sum(z[0] for z in lessons)/1e6
  out['P_thought']=sum(r['data'].get('node_ids')==p['iv%02dP'%r['case']] for r in a if r['op']=='thought')
 c=by(a,'carry')
 out['carry']={k:avg(z[k] for z in c) for k in ['H','T']}
 out['carry']['grounded_T_only']=sum(sorted(map(int,r['data']['source']))==p['iv%02dT'%r['case']] for r in a if r['op']=='carry')
 out['carry']['thought_H']=sum(r['data']['internal'].get('node_ids')==p['iv%02dH'%r['case']] for r in a if r['op']=='carry')
 if by(a,'feedback'):
  out['alignment']=sum(x.get('node_ids')==y.get('node_ids') and x['confidence']==y['confidence'] for x,y in by(a,'alignment'))
  out['feedback']=[]
  for i in range(8):
   rows=by([r for r in a if r['case']==i],'feedback');assert len(rows)==20
   b=rows[0]['before'];f=rows[-1]['after']
   seq=['-' if not z['prior']['NodeIDs'] else 'B' if z['prior']['NodeIDs']==p['iv%02dB'%i] else 'T' if z['prior']['NodeIDs']==p['iv%02dT'%i] else '?' for z in rows]
   out['feedback'].append(dict(case=i,forecast_before_each_measurement=''.join(seq),delta={k:f[k]-b[k] for k in ['HT','XT','XB','ZQ']},T_before=b['T'][:3],T_after=f['T'][:3],B_unchanged=b['B']==f['B'],P_unchanged=b['P']==f['P']))
 return out
def ledger(a):
 assert len(a)==1280,len(a)
 names=['XT','XB','HT','ZQ','sum_pattern_XT'];groups=[a[i:i+8] for i in range(0,len(a),8)]
 assert all(len(set(z[0] for z in g))==1 for g in groups)
 out={}
 for i,k in enumerate(names,2):
  out[k]={}
  for j in range(1,8):
   vals=[g[j][i]-g[j-1][i] for g in groups]
   out[k][a[j][1]]=dict(sum=sum(vals),positive=sum(x>1e-13 for x in vals),negative=sum(x< -1e-13 for x in vals))
  out[k]['max_residual']=max(abs(g[-1][i]-g[0][i]-sum(y[i]-x[i] for x,y in zip(g,g[1:]))) for g in groups)
 return out
def line(v):
 d=P('new')/v;p=rd(d/'ivpop.json');out={}
 assert len(set(sum(p.values(),[])))==288
 for k in 'main cut pat both unrelated reset learncut none swap other reverse'.split():
  assert (d/(k+'.log')).read_text().strip().endswith('PASS'),k
  pop=p if k!='reverse' else {'iv%02d%s'%(7-int(key[2:4]),key[4:]):val for key,val in p.items()}
  rows=rd(d/(k+'.json'))
  for z in rows:
   if z['op']=='wrong':assert z['data']['last']['node_ids']==pop['iv%02dT'%z['case']]
  out[k]=arm(rows,pop)
  z=out[k]; print(v,k,z['pre']['T'],z['pre']['B'],z.get('after',{}).get('B'),z['carry']['T'],z.get('alignment'))
 out['replay']=rd(d/'iv-replay.json')
 if (d/'ledger.json').exists():out['ledger']=ledger(rd(d/'ledger.json'))
 if (d/'recheck.json').exists():
  a=rd(d/'recheck.json');out['recheck']={}
  for m in sorted(set(z['mode'] for z in a)):
   x=[z for z in a if z['mode']==m];out['recheck'][m]=metrics(x)|{'P':sum(z['last'].get('node_ids')==p['iv%02dP'%z['case']] for z in x),'abstain':sum(not z['last'].get('node_ids') for z in x),'delta_HT':avg(z['after']-z['before'] for z in x),'activity_T':avg(z['activity'] for z in x)}
   print(m,out['recheck'][m]['T'],out['recheck'][m]['B'],out['recheck'][m]['delta_HT'],out['recheck'][m]['activity_T'])
 return out
if __name__=='__main__':
 for v in ['raw','edge']:write(v+'.json',line(v))

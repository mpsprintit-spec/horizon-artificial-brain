from pathlib import Path as P
import json
def tally(a,f):return [sum(bool(f(r)) for r in a),len(a)]
def score(path):
 d=path/'retention/baseline'
 def items(name):
  f=d/name
  return json.load(f.open()) if name.endswith('.json') else [json.loads(r) for r in f.open()]
 x=items('integrated.json')
 out=dict(numeric_readers=tally(items('readers.json'),lambda r:r['supported']),one_cycle=tally(items('one-cycle.json'),lambda r:r['Correct']),L1=tally(x,lambda r:r['matchingRoute']),STOP=tally(x,lambda r:r['result']['Why']=='learned-stop'),L1_final=tally(x,lambda r:r['result']['Why']=='learned-stop' and abs(r['result']['Last']-r['target'])<=.025))
 for name,key in [('use-single-educated.jsonl','new_selection'),('use-historical.jsonl','historical_selection'),('structural-native.jsonl','structural'),('structural-cut-lane.jsonl','structural_cut')]+[('retention-'+k+'.json',k) for k in ['thermal-1','thermal-2','fluid-1','fluid-2']]:
  out[key]=tally(items('numeric/'+name),lambda r:r.get('correct',r.get('Correct')))
 for k in ['phase2','phase3']:
  out[k]=tally([r for r in items('numeric/historical-composition.jsonl') if r['panel']==k],lambda r:r['action']['Actuated'] and r['abs_error']<=.012)
 return out
if __name__=='__main__':
 for run in ['orig','ret']:
  for v in ['raw','edge']: print(run,v,score(P('retention')/run/v),flush=True)

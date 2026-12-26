"""Summarize actual UNCA experiments. Repeat units are whole training streams."""
import collections, csv, json, math, pathlib, random, statistics, sys

ROOT = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else pathlib.Path(__file__).resolve().parents[3]/'evidence'
FINAL='--final' in sys.argv

def rows(path):
    if not path.exists(): return []
    out=[]
    for line in path.read_text().splitlines():
        try: out.append(json.loads(line))
        except json.JSONDecodeError:
            if FINAL: raise
    return out

def interval(values):
    if not values: return None
    r=random.Random(34008261)
    boot=sorted(statistics.mean(r.choices(values,k=len(values))) for _ in range(4000))
    return dict(mean=statistics.mean(values),low=boot[100],high=boot[3899],independent_streams=len(values),scope='conditional on fixed topology and fixed evaluation panel')

def circular():
    data=rows(ROOT/'circuit/measurements.jsonl')
    groups=collections.defaultdict(dict); resources=[]
    for x in data:
        if x.get('resource'): resources.append(x); continue
        groups[x['phase'],x['panel'],x['n'],x['arm']][x['run']]=x['correct']/x['total']
    curves=[]
    for (phase,panel,n,arm),v in sorted(groups.items()):
        curves.append(dict(phase=phase,panel=panel,n=n,arm=arm,**interval(list(v.values()))))
    contrasts=[]
    for phase,panel,n in sorted(set(k[:3] for k in groups)):
        d=groups[phase,panel,n,'D'];c=groups[phase,panel,n,'C']
        for name,left,right in [('content',d,groups[phase,panel,n,'E']),('credit',d,groups[phase,panel,n,'G']),('confirmation',d,groups[phase,panel,n,'B']),('D_vs_repetition',d,groups[phase,panel,n,'F']),('C_vs_repetition',c,groups[phase,panel,n,'F']),('operational_link',d,groups[phase,panel,n,'H'])]:
            common=sorted(left.keys()&right.keys()); contrasts.append(dict(phase=phase,panel=panel,n=n,name=name,**interval([left[i]-right[i] for i in common])))
        for arm in 'ABCDEFGH':
            current=groups[phase,panel,n,arm];base=groups['immediate',panel,0,arm]
            contrasts.append(dict(phase=phase,panel=panel,n=n,name='delta_'+arm,**interval([v-base[i] for i,v in current.items()])))
    return dict(curves=curves,contrasts=contrasts,resources=resources,common_projection=[{k:v for k,v in row.items() if k!='rows'} for row in rows(ROOT/'circuit/common-projection-intervention.jsonl')])

def authentic(dirname):
    base=ROOT/dirname;data=[];operations=[];resources=[];completed=[]
    for folder in sorted(base.glob('run-*-*')):
        _,run,arm=folder.name.split('-');run=int(run)
        if not (folder/'complete.json').exists(): continue
        completed.append([run,arm])
        for x in rows(folder/'measurements.jsonl'):
            if x.get('resource'): resources.append(dict(run=run,arm=arm,**x)); continue
            rr=x['rows'];data.append(dict(run=run,arm=arm,n=x['n'],phase=x['phase'],panel=x['panel'],correct=sum(q['correct'] for q in rr),physical_success=sum(q['physical_success'] for q in rr),recognized=sum(q['choice']>=0 for q in rr),both=sum(q['choice']==3 for q in rr),total=len(rr)))
        ex=rows(folder/'experiences.jsonl')
        operations.append(dict(run=run,arm=arm,experiences=len(ex),captured=sum(x['has_pending'] for x in ex),receipts=sum(x.get('receipt') is not None for x in ex),actual_reads=sum(len(x['actual']['Reads'] or []) for x in ex),origins=sorted(set((e['source'],e['target']) for x in ex for e in (x['pending'].get('group') or {}).get('edges',[]))),capture_states=dict(collections.Counter(x['capture']['State'] for x in ex))))
    groups=collections.defaultdict(dict)
    for x in data:groups[x['phase'],x['panel'],x['n'],x['arm']][x['run']]=x['correct']/x['total']
    curves=[dict(phase=phase,panel=panel,n=n,arm=arm,**interval(list(v.values()))) for (phase,panel,n,arm),v in sorted(groups.items())]
    contrasts=[]
    for phase,panel,n in sorted(set(k[:3] for k in groups)):
        for name,a,b in [('content','D','E'),('credit','D','G'),('confirmation','D','B'),('D_vs_repetition','D','F'),('operational_link','D','H')]:
            left=groups.get((phase,panel,n,a),{});right=groups.get((phase,panel,n,b),{});common=left.keys()&right.keys()
            if common: contrasts.append(dict(phase=phase,panel=panel,n=n,name=name,**interval([left[i]-right[i] for i in sorted(common)])))
    if FINAL:
        assert set(map(tuple,completed))=={(r,a) for r in range(3) for a in 'ABCDEFGH'}
        assert all(x['experiences']==100 for x in operations)
        assert all(sum(x['run']==r and x['arm']==a for x in data)==18 for r,a in completed)
        for r,a in completed:
            for panel in ['primary','held']:
                assert {x['n'] for x in data if x['run']==r and x['arm']==a and x['panel']==panel and x['phase']=='immediate'}=={0,1,5,10,25,50,100}
    pairing=[]
    for run in range(3):
        condition={a:rows(base/f'run-{run}-{a}/experiences.jsonl') for a in ['D','E','G','H']}
        if not all(len(v)==100 for v in condition.values()):continue
        encoded=lambda rr:[json.dumps(x['after_encoding'],sort_keys=True) for x in rr]
        d=encoded(condition['D']);permuted=encoded(condition['E']);g=encoded(condition['G']);h=encoded(condition['H'])
        pairing.append(dict(run=run,swapped_feedback_multiset_identical=sorted(d)==sorted(permuted),unbound_factual_exposure_identical=d==g,ablation_factual_history_identical=d==h))
        if FINAL:assert sorted(d)==sorted(permuted)
    return dict(complete=len(completed)==24,completed_conditions=completed,curves=curves,contrasts=contrasts,operations=operations,resources=resources,exposure_pairing=pairing)

def boundary(dirname):
    out={}
    for folder in (ROOT/dirname).glob('*'):
        if not folder.is_dir():continue
        summary=[]
        for x in rows(folder/'measurements.jsonl'):
            rr=x['rows'];summary.append(dict(n=x['n'],phase=x['phase'],panel=x['panel'],correct=sum(q['correct'] for q in rr),recognized=sum(q['choice']>=0 for q in rr),total=len(rr)))
        experience=rows(folder/'experiences.jsonl');changes=[]
        for x in experience:
            before={p['id']:p for p in x['active_patterns_before']};after={p['id']:p for p in x['active_patterns_after']}
            changes.append(dict(n=x['n'],weights_decreased=sum(after[i]['weight']<v['weight']-1e-12 for i,v in before.items()),weights_increased=sum(after[i]['weight']>v['weight']+1e-12 for i,v in before.items()),confidence_decreased=sum(after[i]['confidence']<v['confidence']-1e-12 for i,v in before.items()),bound=x['bound']))
        out[folder.name]=dict(experiences=len(experience),measurements=summary,pattern_changes=changes)
    return out

def attribution():
    counts=collections.defaultdict(lambda:collections.Counter()); errors=collections.defaultdict(list)
    for row in rows(ROOT/'attribution/controlled.jsonl'):
        key=str(row['key']);circuit=row['circuit']
        for f,g in zip(row['base'],row['other']):
            for ch in ['A','C']:
                for node,v in f['Field'][ch].items():
                    pred=v.get('D',{}).get(key,0);actual=v['V']-g['Field'][ch].get(node,{'V':0})['V'];p=abs(pred)>1e-10;a=abs(actual)>1e-10
                    counts[circuit]['TP' if p and a else 'FP' if p else 'FN' if a else 'TN']+=1;errors[circuit].append(abs(pred-actual))
    out={}
    for c,n in counts.items():
        out[c]=dict(n,precision=n['TP']/(n['TP']+n['FP']) if n['TP']+n['FP'] else None,recall=n['TP']/(n['TP']+n['FN']) if n['TP']+n['FN'] else None,max_abs_effect_error=max(errors[c]),scope='related coordinates of the same controlled circuit; not independent trials')
    return out

result=dict(circuit=circular(),authentic_raw=authentic('authentic-raw'),authentic_edge=authentic('authentic-edge-corrected'),boundary_raw=boundary('boundary-raw'),boundary_edge=boundary('boundary-edge'),attribution=attribution())
(ROOT/'results.json').write_text(json.dumps(result,indent=2))
with (ROOT/'curves.csv').open('w') as f:
    writer=csv.DictWriter(f,fieldnames=['experiment','phase','panel','n','arm','mean','low','high','independent_streams','scope']);writer.writeheader()
    for exp in ['circuit','authentic_raw','authentic_edge']:
        for row in result[exp]['curves']:writer.writerow(dict(experiment=exp,**row))
print(json.dumps(dict(circuit_runs=8,authentic_raw_complete=result['authentic_raw']['complete'],authentic_edge_complete=result['authentic_edge']['complete'],raw_conditions=len(result['authentic_raw']['completed_conditions']),edge_conditions=len(result['authentic_edge']['completed_conditions'])),indent=2))

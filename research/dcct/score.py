"""Offline analysis only. Run with the experiment root as current directory."""
from pathlib import Path
from collections import defaultdict, Counter
import json, math, statistics, itertools, hashlib
R=Path('artifacts')
OUT=Path('metrics')
OUT.mkdir(exist_ok=True)
T=1e-10
def read(path):
    with open(path) as f: return json.load(f)
def rows(path):
    with open(path) as f:
        for line in f: yield json.loads(line)
def dump(name,x):
    (OUT/(name+'.json')).write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n')
def emit(f,x):
    print(json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False),file=f)
def size(x):return len(json.dumps(x,separators=(',',':')).encode())
def div(x,y):return x/y if y else None
def nz(x):return abs(x)>T
def nonzero(v):return any(map(nz,v))
def gap(x):return max(map(abs,x),default=0.)
def sub(x,y):return [a-b for a,b in zip(x,y,strict=True)]
def count(p,x):return sum(bool(p(i)) for i in x)
def mode(m):return ['','amplitude','confidence','both'][m]
def label(g):return ('pair' if len(g['Members'])==2 else 'one')+'/'+mode(g['Mode'])
class Stats:
    def __init__(self):
        self.c=[0]*4;self.n=0;self.total=0.;self.worst=0.;self.unknown=0
    def add(self,p,a):
        if p is None or a is None:
            self.unknown+=1;return
        self.c[2*int(not nz(p))+int(not nz(a))]+=1
        v=abs(p-a);self.total+=v;self.n+=1;self.worst=max(self.worst,v)
    def report(self):
        tp,fp,fn,tn=self.c
        return dict(TP=tp,FP=fp,FN=fn,TN=tn,unknown=self.unknown,n=self.n,
            precision=div(tp,tp+fp),recall=div(tp,tp+fn),F1=div(2*tp,2*tp+fp+fn),
            MAE=div(self.total,self.n),maxAbs=self.worst if self.n else None)
stats=defaultdict(Stats)
def compare(prefix,key,est,truth):
    for a,b in zip(est,truth,strict=True):stats[prefix+'/'+key].add(a,b)
    stats[prefix+'/'+key+'/any'].add(nonzero(est),nonzero(truth))
def vectors(x,y,z,key):
    ids=sorted(set(x)|set(y)|set(z),key=int)
    return ids,[z.get(i,{}).get('D',{}).get(str(key),0.) for i in ids],[x.get(i,0.)-y.get(i,0.) for i in ids]
def vs(v):return {k:x['V'] for k,x in v.items()}
def channel(r,j,v):
    if j%2:return r['Forecasts'][j//2]['State' if v=='A' else 'Confidence'] or {}
    return r['States' if v=='A' else 'Confidence'][j//2] or {}
def pulsevec(a,b,key,where):
    ids=[];pred=[];real=[]
    for x,y in zip(a,b,strict=True):
        assert x['Address']==y['Address']
        if where(x['Address']):
            for u in ['Signed','Confidence']:
                ids.append(str(x['Address']['K'])+'.'+u)
                pred.append(x[u].get('D',{}).get(str(key),0.))
                real.append(x[u]['V']-y[u]['V'])
    return ids,pred,real
def rank(a,b):
    return [dict(order=x!=y,membership=set(x)!=set(y),top=x[:1]!=y[:1]) for x,y in zip(a,b,strict=True)]
def savevec(d,key,v):
    ids,p,a=v;d[key]=dict(zip(ids,zip(p,a,strict=True),strict=True))
def joint(prefix,single,pair,log):
    # Store signed effects as [estimate, physical]. Marginal a given b absent = C_ab-C_b.
    summary={}
    for (m,i,j),d in sorted(pair.items()):
        e=single[m,i];f=single[m,j];out={}
        for key,g in d.items():
            out[key]={}
            for coord in sorted(set(g)|set(e[key])|set(f[key])):
                ab=g.get(coord,[0,0]);a=e[key].get(coord,[0,0]);b=f[key].get(coord,[0,0])
                cross=sub(sub(ab,a),b)
                stats[prefix+'/'+mode(m)+'/interaction/'+key].add(*cross)
                out[key][coord]=dict(I=cross,marginalA_withoutB=sub(ab,b),marginalB_withoutA=sub(ab,a))
            vals=list(out[key].values())
            hit=nonzero(i['I'][1] for i in vals)
            stats[prefix+'/'+mode(m)+'/interaction/'+key+'/any'].add(nonzero(i['I'][0] for i in vals),hit)
            if hit:summary[mode(m)+'/'+key]=summary.get(mode(m)+'/'+key,0)+1
        emit(log,dict(source=prefix,mode=mode(m),members=[i,j],interaction=out))
    return summary
def controlled(log):
    out={};pool=defaultdict(lambda:({},{},{}))
    for r in rows(R/'controlled/controlled.jsonl'):
        name=r['circuit'];s,p,addresses=pool[name];g=r['group'];k=r['key']
        where='controlled/'+label(g);v={};outid=str(r['out'])
        for ix,(x,y) in enumerate(zip(r['base'],r['other'],strict=True)):
            for c in 'AC':
                z=x['Field'][c];q=y['Field'][c]
                key=x['Name']+'/'+c
                u=vectors(vs(z),vs(q),z,k);savevec(v,key,u);compare(where,key,*u[1:])
                if ix==len(r['base'])-1:
                    v['terminal/'+c]={outid:v[key].get(outid,[0,0])}
                    stats[where+'/terminal/'+c].add(*v['terminal/'+c][outid])
        u=pulsevec(r['events'],r['other_events'],k,lambda x:x['Phase']=='next')
        savevec(v,'nextPulse',u);compare(where,'nextPulse',*u[1:])
        m=g['Mode'];members=g['Members'];(s if len(members)==1 else p)[(m,*members)]=v
        addresses.update(out=outid)
        emit(log,dict(source=name,group=g,delta=v))
    for name,(s,p,addr) in pool.items():
        joint('controlled/'+name,s,p,log)
        out[name]={}
        for k,i in [('local/A','3'),('terminal/A',addr['out']),('terminal/C',addr['out'])]:
            a,b,c=[z[k].get(i,[0,0])[1] for z in [s[1,1],s[1,2],p[1,1,2]]]
            out[name][k]=dict(Ca=a,Cb=b,Cab=c,I=c-a-b)
    return out
def authentic(kind,log):
    data=rows(R/'authentic-v2'/(kind+'.jsonl'));b=next(data)['base'];trace=b['Trace']
    assert trace['Complete'];s={};p={};table=[];struct=[]
    for r in data:
        y=r['other'];order=rank(b['Rank'],y['Rank'])
        if 'disconnected' in r:
            delta={}
            for i in range(6):
                for c in 'AC':
                    ids,_,v=vectors(channel(b,i,c),channel(y,i,c),{},0)
                    delta[str(i)+c]=dict(zip(ids,v))
            struct.append(dict(edge=r['disconnected'],rank=order,measured=delta));continue
        g=r['group'];members=g['Members'];m=g['Mode'];k=r['key']
        where=kind+'/'+label(g);d={}
        for i,f in enumerate(trace['Frames']):
            for c in 'AC':
                z=f['Field'][c];x=channel(b,i,c);other=channel(y,i,c)
                assert gap([x.get(a,0.)-h['V'] for a,h in z.items()])<=T
                key=f['Name']+str(i//2)+'/'+c
                u=vectors(x,other,z,k);savevec(d,key,u);compare(where,key,*u[1:])
        for phase in ('prediction','thought','thought-prediction'):
            u=pulsevec(trace['Events'],y['Trace']['Events'],k,lambda e:e['Phase']==phase)
            key='pulse/'+phase;savevec(d,key,u);compare(where,key,*u[1:])
        (s if len(members)==1 else p)[(m,*members)]=d
        emit(log,dict(source=kind,group=g,delta=d,rank=order))
        table.append(dict(mode=mode(m),K=members,rank=order,changed={a:[i for i,x in v.items() if nz(x[1])] for a,v in d.items()}))
    interactions=joint(kind,s,p,log)
    header=dict(origins=[q['Address'] for q in trace['Events'] if q['Address']['Phase']=='stimulus'],issues=trace['Issues'],
                fullTraceBytes=size(trace),interactions=interactions,channel=table,structural=struct)
    dump(kind+'-interventions',header)
    return b,s
def selection(kind):
    out={};counted=Counter();events=[];distinct=set()
    for r in rows(R/'selection-v2'/kind/'selection.jsonl'):
        if 'base' in r:
            assert r['patternSuppressed']
            counted['prefixes']+=1
            b=r['base'];a=r['assessment'];d=r['trace'];omit=r['omit']
            counted['omissionSelected']+=omit.get('node_ids')!=a.get('node_ids')
            counted['omissionNoIDs']+=not omit.get('node_ids')
            counted['omissionGateChange']+=(omit['confidence']>.5)!=(a['confidence']>.5)
            continue
        g=d['Groups'][str(r['key'])]
        group='all' if r['key']<0 else 'one/'+mode(g['Mode'])
        path=kind+'/preview/'+group
        x=r['estimate'];y=r['actual'];u=r['assessment']
        counted[group]+=1
        if not r['supportFixed']:
            counted['supportChanged']+=1;stats[path+'/chosen'].add(None,None);continue
        for c in 'AC':
            z=d['Frames'][1]['Field'][c]
            ids,est,truth=vectors(vs(z),vs(r['prediction'][c]),z,r['key'])
            compare(path,'forecast/'+c,est,truth)
        compare(path,'score',sub(b['Scores'] or [],x['Scores'] or []),sub(b['Scores'] or [],y['Scores'] or []))
        changed=b['IDs']!=y['IDs']
        uncertain=x['Uncertain'] or y['Uncertain'] or b['Uncertain']
        stats[path+'/chosen'].add(None if uncertain else b['IDs']!=x['IDs'],changed)
        counted[group+'/strictMismatch']+=x['IDs']!=y['IDs']
        counted[group+'/changed']+=changed
        if changed:distinct.add(r['prefix'])
        if changed or uncertain or x['IDs']!=y['IDs']:
            events.append(dict(prefix=r['prefix'],key=r['key'],base=b,predicted=x,actual=y,
                          before=a['confidence'],after=u['confidence'],uncertain=uncertain))
        def accepted(v):return v.get('node_ids') if v['confidence']>.5 else None
        counted[group+'/acceptedChange']+=accepted(a)!=accepted(u)
        known={tuple(v['node_ids']):v['probability'] for v in a.get('alternatives',[])}
        pred=x['IDs'] if known.get(tuple(x['IDs'] or []),0)>.5 else None
        stats[path+'/accepted'].add(None if uncertain else accepted(a)!=pred,accepted(a)!=accepted(u))
    out['selection']=dict(counted);out['selection']['prefixesWithChangedPopulation']=len(distinct)
    dump(kind+'-selector-audit',events)
    cells=defaultdict(list)
    for r in rows(R/'selection-v2'/kind/'cross.jsonl'):cells[''.join(map(str,r['cell']))].append(r)
    out['cross']={}
    for h,l in cells.items():
        assert len(l)==96
        out['cross'][h]=dict(correct=count(lambda x:x['answer']['Correct'],l),supported=count(lambda x:x['answer']['Value'] is not None,l),
            populations=dict(Counter(str(x['answer']['Population']) for x in l)),
            creditedPatterns=dict(Counter(len(x['patternCredit'] or {}) for x in l)))
    out['paired']={}
    for i,j in [('00','01'),('10','11'),('00','10'),('01','11'),('00','22'),('11','33'),('00','11')]:
        out['paired'][i+'-'+j]={field:count(lambda s:s[0][field]!=s[1][field],zip(cells[i],cells[j],strict=True)) for field in ('pre','post','assessment','patternCredit')}
    return out
def adapt(kind,b,s):
    path=R/'adaptation-v2'/kind
    trials=defaultdict(dict)
    for r in rows(path/'trials.jsonl'):
        q=r['trial']
        trials[r['arm']][(r['seconds'],r['variant'])]=q
    data={};patterns={};support={}
    for arm,v in trials.items():
        data[arm]={}
        for (delay,variant),q in v.items():
            metrics={}
            target='614' if kind=='edge' else '480'
            dst='620' if kind=='edge' else '480'
            metrics.update(neuron=q['State'].get(target,0.),receiver=q['Thought'].get(dst,0.),
                IDs=(q['Assessment'] or {}).get('node_ids'),expected=q['Expected'],correct=q['Correct'],rank=q['Rank'],nextRank=q['ThoughtRank'])
            for stage in ['prediction','thought']:
                metrics[stage]=[x['Signed']['V'] for x in (q['Trace']['Events'] or []) if x['Address']['Phase']==stage and str(x['Address']['Edge']['target'])==dst]
            data[arm][f'{delay}s-v{variant}']=metrics
        def subset(flag):return [q for (d,j),q in v.items() if bool(j)==flag]
        support[arm]={}
        for name,flag in [('sameCue',False),('newCue',True)]:
            a=subset(flag)
            support[arm][name]=dict(n=len(a),correct=count(lambda x:x['Correct'],a),answered=count(lambda x:(x['Assessment'] or {}).get('node_ids'),a))
    contrasts={}
    for a,barm in [('factual','swapped'),('unbound','unbound-swapped'),('ablated','ablated-swapped'),('wrong','wrong-swapped'),('factual','unbound'),('ablated','unbound'),('swapped','unbound-swapped'),('factual','none')]:
        d={}
        for label_,q in data[a].items():
            h=data[barm][label_];d[label_]={key:q[key]-h[key] for key in ['neuron','receiver']}
            for key in ['prediction','thought']:d[label_][key]=sub(q[key],h[key])
            for key in ['rank','nextRank','IDs']:d[label_][key+'Changed']=q[key]!=h[key]
        contrasts[a+'-'+barm]=d
    origins={i:v['pulse/prediction'] for (m,i),v in s.items() if m==3}
    valid={i for i,l in origins.items() if nonzero(x[1] for x in l.values())}
    events=b['Trace']['Events']
    producer,pending=next(iter(read(path/'pending.json')['activation']['pending_contributions'].items()))
    def addr(x):
        a=events[x['K']-1]['Address'].copy()
        # Physical test run uses a fixed run alias. Production episode must equal the WAL ID.
        a['Episode']=producer
        return a==x
    witness=pending['dcct_witness']['Origins']
    links={x['Event']['K'] for x in witness}
    for i in origins:stats[kind+'/binding/origin'].add(i in links,i in valid)
    mark=Counter()
    for x in witness:
        i=x['Event']['K']
        mark['origin']+=1;mark['match']+=addr(x['Event'])
        assert addr(x['Event'])
        for u in x['Uses']:
            assert addr(u['Consumer'])
            j=u['Consumer']['K'];mark['consumer']+=1
            for key in ['Signed','Confidence']:
                stats[kind+'/binding/usage-delta'].add(u[key],origins[i][str(j)+'.'+key][1])
        for name,vals in origins[i].items():
            j,key=name.split('.')
            stats[kind+'/binding/full-usage'].add(next((u[key] for u in x['Uses'] if u['Consumer']['K']==int(j)),0),vals[1])
    for f in [Path('restore/inputs')/(kind+'-calibration.json'),*sorted(path.glob('*.json'))]:
        arm=f.stem if 'calibration' not in f.name else 'parent'
        cp=read(f);body=cp['brain'];a=cp['activation']
        links_=[(x['source_id'],x['target_id']) for x in body['synapses'] if x.get('dynamic',{}).get('conductance')]
        patterns[arm]=dict(seq=cp['sequence'],bytes=f.stat().st_size,units=len(body['neural_units']),synapses=len(body['synapses']),patterns=len(body['temporal_patterns']),links=links_,receipts=len(a.get('dcct_receipts',[])))
        if arm in ['factual','swapped']:
            receipt=a['dcct_receipts'][0]
            assert receipt['Pending']==pending and producer==receipt['Producer'] and a['dcct_status']['State']=='bound'
            record=next(x for x in body['temporal_patterns'] if any(q['group']==pending['group'] for q in x.get('observation_bindings',[])))
            tail=record['ordered_observation']['stimulus'][1:]
            assert receipt['Consequence']['stimulus']==tail
            assert set(links_)=={(events[i-1]['Address']['Edge']['source'],events[i-1]['Address']['Edge']['target']) for i in valid}
            mark['receipt']+=1;mark['identity_after_feedback']+=len(witness)
            patterns[arm].update(terminal=tail,receiptBytes=size(receipt))
        if arm.startswith('wrong'):
            assert not set(links_)&{(events[i-1]['Address']['Edge']['source'],events[i-1]['Address']['Edge']['target']) for i in valid}
    assert patterns['factual']['terminal']!=patterns['swapped']['terminal']
    return dict(stats=support,observations=data,comparisons=contrasts,checkpoint=patterns,oracle=sorted(valid),bound=sorted(links),temporal=dict(mark),pendingBytes=size(pending))
def retain(kind):
    out={};parent=None;group={}
    for arm in ['parent','factual','swapped','none','unbound','unbound-swapped','wrong','wrong-swapped']:
        path=R/'retention-v2'/(kind+'-'+arm)
        ae,num,integ,tests=[read(path/(f+'.json')) for f in ['ae','readers','integrated','one-cycle']]
        assert (len(num),len(integ),len(tests))==(512,432,804)
        data={'ae':ae,'numeric':num,'multistep':integ,'onecycle':tests}
        if parent is None:parent=data
        group[arm]=data
        panels=defaultdict(list)
        for x in tests:panels[x['Panel']].append(x)
        ch=ae['ad']['C'];end=ae['e1']
        ad={a:dict(positive=count(lambda x:x>0,ae['ad'][a]),n=len(ae['ad'][a]),minimum=min(ae['ad'][a]),maxDelta=gap(sub(ae['ad'][a],parent['ae']['ad'][a]))) for a in 'ABD'}
        ad['C']=dict(correct=count(lambda x:x['Greedy']==x['Optimal'],ch['Probes']),n=len(ch['Probes']),error=ch['AdvantageError'])
        ad['E1']=dict(correct=count(lambda x:x['Action']==x['Optimal'],end['Probes']),n=len(end['Probes']),regret=end['Regret'],changed=count(lambda z:z[0]['Action']!=z[1]['Action'],zip(end['Probes'],parent['ae']['e1']['Probes'],strict=True)))
        errors=[abs(x['value']-x['truth']) for x in num if x['supported']]
        out[arm]=dict(AD=ad,
            numeric=dict(supported=len(errors),mae=statistics.fmean(errors),within025=count(lambda v:v<=.025,errors),maxError=max(errors),
                         unchanged=count(lambda z:z[0]==z[1],zip(num,parent['numeric'],strict=True))),
            integrated=dict(stop=count(lambda x:x['result']['Why']=='learned-stop',integ),routes=count(lambda x:x['matchingRoute'],integ),
                final=count(lambda x:x['result']['Why']=='learned-stop' and abs(x['result']['Last']-x['target'])<=.025,integ)),
            panels={i:dict(n=len(v),correct=count(lambda x:x['Correct'],v),read=count(lambda x:x['Value'] is not None,v)) for i,v in panels.items()},
            vsParent={name:count(lambda z:z[0]!=z[1],zip(data[name],parent[name],strict=True)) for name in ['numeric','multistep','onecycle']})
    out['exposure']={a+'-'+b:{name:group[a][name]==group[b][name] for name in parent} for a,b in [('factual','unbound'),('swapped','unbound-swapped'),('factual','swapped'),('wrong','unbound'),('wrong-swapped','unbound-swapped')]}
    return out
def resources():
    out={}
    for d in ['authentic-v2','selection-v2','adaptation-v2','retention-v2','regression','benchmark','collective','outcome']:
        files=sorted((R/d).rglob('*.resources.json'))
        if not files:continue
        obs=[read(p) for p in files]
        assert all(q['exit']==0 for q in obs)
        out[d]=dict(processes=len(files),wallSumSeconds=sum(x['wall_s'] for x in obs),cpuSeconds=sum(x['cpu_user_s']+x['cpu_system_s'] for x in obs),maxProcessRSSKiB=max(x['peak_rss_KiB'] for x in obs))
    dump('resources',out)
if __name__=='__main__':
    with open(OUT/'effects.jsonl','w') as log:
        dump('controlled',controlled(log))
        for kind in ('raw','edge'):
            dump(kind+'-selection',selection(kind))
            b,s=authentic(kind,log)
            dump(kind+'-adaptation',adapt(kind,b,s))
            dump(kind+'-retention',retain(kind))
    dump('metrics',{i:v.report() for i,v in stats.items()})
    resources()

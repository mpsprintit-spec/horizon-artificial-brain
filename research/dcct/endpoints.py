"""Additional measurements for the joined and observed interventions."""
from score import R,OUT,read,rows,dump,rank,mode,compare,pulsevec,nonzero,stats,vs,vectors,nz
def compare_earlier(b,kind,stage):
    if stage=='parent':
        old=next(rows(R/'authentic-v2'/(kind+'.jsonl')))['base']
        assert b['Ranks']==old['Rank']
        assert vs(b['Trace']['Frames'][0]['Field']['A'])==old['States'][0]
        assert b['Observed']['prediction']==old['Forecasts'][0]['State']
    else:
        trial=next(rows(R/'adaptation-v2'/kind/'trials.jsonl'))
        assert trial['arm']=='factual' and trial['variant']==0 and trial['seconds']==1
        trial=trial['trial']
        assert b['Ranks'][:2]==[trial['Rank'],trial['ThoughtRank']]
        assert b['Measured']==trial['Assessment']
        assert b['Observed']['prediction']==trial['Prediction']['State']
    receipt=read(R/'adaptation-v2'/kind/'factual.json')['activation']['dcct_receipts'][0]
    if stage=='parent':
        for x in receipt['Pending']['dcct_witness']['Origins']:
            for q in [x['Event']]+[v['Consumer'] for v in x['Uses']]:
                assert q==b['Trace']['Events'][q['K']-1]['Address']
def outcome(kind,stage):
    source=kind+'-'+stage
    it=rows(R/'outcome'/(source+'.jsonl'));head=next(it);b=head.pop('base')
    compare_earlier(b,kind,stage)
    head.update(assessment=b['Measured'],fallback=b['Fallback'],evidence=b['Observed'].get('pattern_credit'),issues=b['Trace']['Issues'])
    obs=[]
    for row in it:
        y=row['other'];g=row['group'];k=row['key'];tier=row['tier']
        path=source+'/'+tier+'/'+mode(g['Mode'])
        ids,p,a=pulsevec(b['Trace']['Events'],y['Trace']['Events'],k,lambda t:t['Phase']=='prediction')
        if k:compare(path,'prediction-input',p,a)
        rec=dict(tier=tier,group=g,rank=rank(b['Ranks'],y['Ranks']),measurementChanged=b['Measured']!=y['Measured'],
                 observedPatternsChanged=b['Observed'].get('pattern_credit')!=y['Observed'].get('pattern_credit'),
                 pulseChange=dict(zip(ids,a)),frames={})
        for i,f in enumerate(b['Trace']['Frames']):
            for channel in 'AC':
                z=f['Field'][channel];x=vs(z);w=vs(y['Trace']['Frames'][i]['Field'][channel])
                if i==1 and channel=='A':
                    x=b['Observed']['prediction'];w=y['Observed']['prediction']
                ids,p,a=vectors(x,w,z,k)
                key=f['Name']+str(i//2)+'/'+channel
                if k:compare(path,key,p,a)
                rec['frames'][key]=dict(zip(ids,a))
        obs.append(rec)
    head.update(tests=len(obs),changes=sum(x['measurementChanged'] for x in obs),trials=obs)
    assert len(obs)==3*len(head['all'])+9
    return head
def automatic(kind):
    it=rows(R/'collective'/(kind+'.jsonl'));b=next(it)
    pulses=b['base']['Trace']['Events']
    singles={}
    for r in rows(R/'authentic-v2'/(kind+'.jsonl')):
        if 'group' in r and len(r['group']['Members'])==1:
            singles[r['group']['Mode'],r['group']['Members'][0]]=r['other']['Trace']['Events']
    out=[]
    for r in it:
        g=r['group'];m=g['Mode'];group=g['Members'];k=r['key']
        y=r['other']['Trace']['Events']
        for x,q in zip(pulses,y,strict=True):
            addr=x['Address']
            if addr['Phase']!='prediction':continue
            j=addr['K']
            u=next((e for e in b['uses'] or [] if e['Key']==k and e['Consumer']==addr),None)
            for c,field in enumerate(['Signed','Confidence']):
                joint=x[field]['V']-q[field]['V']
                individual=[x[field]['V']-singles[m,v][j-1][field]['V'] for v in group]
                residual=joint-sum(individual)
                path=kind+'/automatic/'+mode(m)+'/'
                stats[path+'joint'].add(u['Joint'][c] if u else 0.,joint)
                stats[path+'residual'].add(u['Residual'][c] if u else 0.,residual)
                if nz(joint) or nonzero(individual):
                    out.append(dict(K=group,mode=mode(m),consumer=addr,channel=field,joint=joint,individual=individual,
                                    collectiveOnly=nz(joint) and not nonzero(individual),residual=residual))
    return out
if __name__=='__main__':
    for kind in ('raw','edge'):
        for stage in ('parent','factual'):dump(kind+'-'+stage+'-outcome',outcome(kind,stage))
        dump(kind+'-automatic',automatic(kind))
    dump('endpoints',{n:s.report() for n,s in stats.items()})

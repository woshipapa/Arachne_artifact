"""D49 service-interval accounting for an eight-rank, single-host measured step.

All cuts use one monotonic clock and integer half-open intervals. They describe
host-observed synchronous service, not a claim about per-cycle SM activity.
"""
from pathlib import Path
from statistics import mean
import json,gzip,math,sys,hashlib
from d42_statistics import indices,rounded,SEED,DRAWS
import numpy as np

REASONS=('sync','handoff','tail','clock')
KEYS=('active',)+REASONS

def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def close(x,y):
    assert math.isclose(x,y,abs_tol=1.e-8,rel_tol=1.e-9),(x,y)

def slice_lane(a,b,events,controls):
    """Exact partition. A concurrent CPU write can only reclassify a free gap."""
    assert a<b and events and events[-1][1]==b
    controls=sorted(controls)
    last=a
    for t,z in controls:
        assert last<=t<z<=b
        last=z
    last=a
    totals=dict.fromkeys(KEYS,0)
    for key,z in events:
        assert key in KEYS and last<=z<=b and key!='clock'
        totals[key]+=z-last
        if key in ('handoff','tail'):
            for left,right in controls:
                dt=max(0,min(z,right)-max(last,left))
                totals[key]-=dt
                totals['clock']+=dt
        last=z
    assert min(totals.values())>=0 and sum(totals.values())==b-a
    return totals

def video(v):
    out=[]
    for name,item in v['timings'].items():
        if name=='gradient':
            out.extend([('handoff',v['ready_at']),('sync',v['all_ready'])])
        assert item['start']<=item['model']<item['end']
        out.extend([('handoff',item['start']),('handoff',item['model']),('active',item['end'])])
    assert list(v['timings'])==[s[0] for s in v['tasks']]+['gradient','optimizer']
    out.append(('sync',v['final_end']))
    return out

def flex(v):
    out=[]
    assert len(v['steps_log'])==v['steps']>0
    for s in v['steps_log']:
        assert s['release']<s['optimizer']<s['end']
        out.extend([('handoff',s['model']),('active',s['ready']),('sync',s['release']),
                    ('active',s['optimizer']),('active',s['end'])])
    out.append(('sync',v['end']))
    return out

def controls(row):
    writes=[]
    for r in row['changes']:
        d=r['dependency']
        z=r['end']
        assert r['residual_ns']==max(0,z-d)
        if z>d:writes.append((d,z))
    assert sum(v-u for u,v in writes)==row['cw_wait_ns']
    return writes

def window(row,events,a,b,kind):
    assert kind in ('video','flex','scale')
    assert row['valid'] and not row.get('failed_readers') and row.get('t1_ok',True)
    assert len(events)==len(row['j'])==8 and row['s']==(b-a)/1e9
    assert len(row['clocks'])==8
    count=row['work']['steps']
    assert count==row.get('n',1)
    if kind=='scale':
        # Only elapsed durations are needed. Synchronous writes precede all
        # train calls and reset follows their final barrier. No overlap.
        down,up=row['lock_ns'],row['reset_ns']
        assert a+down<=min(v['train_start']for v in events)
        assert max(v['final_end']for v in events)<=b-up
        assert row['cw_wait_ns']==down+up
        calls=[(t,z) for t,z in ((a,a+down),(b-up,b)) if t<z]
    else:
        calls=controls(row)
    gates=0
    lanes=[]
    for i,v in enumerate(events):
        if kind=='flex':
            assert v['rank']==i and v['steps']==count
            spans=flex(v)
        else:
            assert v['iteration']==row['work']['last'] and v['arm']==row['arm'] and v['case']==row['case']
            spans=video(v)
        extra=[]
        gate=v.get('clock_gate')
        if gate and gate['wait_ns']:
            x,z=gate['arrival'],gate['depart']
            assert z-x==gate['wait_ns'] and row['prefix'] and i in row['prefix']['ranks']
            extra=[(x,z)]
            gates+=z-x
        lane=slice_lane(a,b,spans+[('tail',b)],calls+extra)
        assert lane['clock']>=sum(z-x for x,z in extra)
        if kind=='scale':assert lane['clock']==down+up
        lanes.append(lane)
    amounts={k:sum(t[k] for t in lanes)/(1.e9*count) for k in KEYS}
    result=dict(t=row['s']/count,e=sum(row['j'])/count,**amounts)
    result['b']=sum(result[k]for k in REASONS)
    close(8*result['t'],result['active']+result['b'])
    result['controller_wait_s']=row['cw_wait_ns']/1.e9/count
    result['direct_gate_gpu_s']=gates/1.e9/count
    assert result['clock']<=8*result['controller_wait_s']+result['direct_gate_gpu_s']+1.e-9
    return dict(result,rank_ns=[[v[k]for k in KEYS]for v in lanes],steps=count)

def merge(items):
    rows=list(items)
    assert rows
    values={k:mean(v[k]for v in rows) for k in ('t','e','b',*KEYS,'controller_wait_s','direct_gate_gpu_s')}
    close(8*values['t'],values['active']+values['b'])
    close(sum(values[k] for k in REASONS),values['b'])
    return values

def contrast(before,after):
    a,b=before,after
    dt=100*(b['t']/a['t']-1)
    de=100*(b['e']/a['e']-1)
    db=b['b']-a['b']
    parts={k:b[k]-a[k] for k in REASONS}
    close(sum(parts.values()),db)
    return dict(delta_t_pct=dt,delta_e_pct=de,delta_b_gpu_s=db,delta_b_pct=100*db/a['b'] if a['b'] else None,
                delta_bubble_frac_pp=100*(b['b']/(8*b['t'])-a['b']/(8*a['t'])),
                delta_gpu_s=parts,three_way_point=dt<=0 and de<0 and db<=0)

def interval(pairs):
    # Match D42 draws exactly. The ratio is computed after summation.
    it=indices(len(pairs))
    raw=np.asarray([[[p[k] for k in ('t','e','b')]for p in pair] for pair in pairs],dtype=float)
    samples=raw[it].mean(axis=1)
    a,b=samples[:,0,:],samples[:,1,:]
    assert (a>0).all() and (b>0).all()
    cut=lambda v:list(map(rounded,np.percentile(v,[2.5,97.5])))
    return dict(delta_b_gpu_s=cut(b[:,2]-a[:,2]),delta_b_pct=cut(100*(b[:,2]/a[:,2]-1)),
        delta_bubble_frac_pp=cut(12.5*(b[:,2]/b[:,0]-a[:,2]/a[:,0])))

def summary(pairs):
    left,right=map(merge,zip(*pairs,strict=True))
    point=contrast(left,right)
    point['mean_base']=left
    point['mean_variant']=right
    point['paired_inputs']=len(pairs)
    point['three_way_input_count']=sum(contrast(a,b)['three_way_point']for a,b in pairs)
    if len(pairs)>=2:point['bootstrap95']=interval(pairs)
    return point

def families(table,kind):
    if kind=='scale':
        for f in table['frames']:
            for p in f['pairs']:
                def entry(d):
                    return dict(iter_ts=d['step_s'],iter_es=d['energy_j'],traces=d['traces'])
                yield 'f%d_%d'%(f['f'],p['rung_mhz']),[(f['f'],entry(p['unlocked']),entry(p['locked']))]
        return
    for key,block in table['epochs'].items():
        if kind=='video':
            points=[(e['index'],e['base'],e['variant'])for e in block['entries']]
        else:
            points=[(e['input_index'],e['observations'][block['baseline']],e['observations'][block['treatment']])
                    for e in block['samples']]
        assert len(points) in (30,50)
        first=10 if kind=='flex' else 0
        assert [i for i,_,_ in points]==list(range(first,first+len(points)))
        yield key,points

def lanes(folder):
    logs=[]
    for i in range(8):
        with (folder/f'native-{i}.jsonl').open() as src:
            assert 'upstream' in json.loads(next(src))
            logs.append([json.loads(row)for row in src])
    assert len({len(v)for v in logs})==1
    return logs

def physical(folder,who,kind):
    source=folder/'result.json'
    doc=read(source)
    assert doc['idle_confirmed'] and not doc.get('error') and doc['reset'][0]==0
    packets={}
    logs=lanes(folder) if kind!='flex' else None
    for r in doc['rows']:
        name=r['trace']
        if name not in who:continue
        assert name not in packets and r['case']==who[name]
        if kind=='flex':
            v=r['events']
            a,b=r['bounds']
        else:
            v=[group[r['work']['last']-1]for group in logs]
            with gzip.open(folder/name) as src:packet=json.load(src)
            a,b=packet['work']
            assert r['j']==packet['doc']['summary']['per_card_j']
        packets[name]=window(r,v,a,b,kind)
    assert set(packets)==set(who)
    return packets

def evaluate(folder,paired,kind):
    table=read(paired)
    groups=dict(families(table,kind))
    who={}
    for group in groups.values():
        for i,left,right in group:
            assert len(set(left['traces']+right['traces']))==4
            for item in (left,right):
                assert len(item['traces'])==2
                for name in item['traces']:assert who.setdefault(name,i)==i
    packets=physical(folder,who,kind)
    contrasts={}
    for k,points in groups.items():
        pairs=[]
        records=[]
        for i,a,b in points:
            def side(r):
                q=merge(packets[f] for f in r['traces'])
                close(q['t'],r['iter_ts'])
                close(q['e'],r['iter_es'])
                return q
            pair=side(a),side(b)
            pairs.append(pair)
            records.append(dict(index=i,base=a['traces'],variant=b['traces'],**contrast(*pair)))
        entry=summary(pairs)
        if kind!='scale':
            primary=table['inference'][k]['primary']['relative']
            close(entry['delta_t_pct'],primary['time']['delta_pct'])
            close(entry['delta_e_pct'],primary['energy']['delta_pct'])
        contrasts[k]=dict(summary=entry,by_input=records)
    return dict(schema='d49.host_service.v1',kind=kind,name=folder.name,
        run_sha256=sha(folder/'result.json'),matched_sha256=sha(paired),width=8,units='Per update, seconds and joules',
        layers=list(KEYS),measured_windows=len(packets),windows=packets,contrasts=contrasts,
        inference=dict(bootstrap_seed=SEED,draws=DRAWS,resampling='Independent mirrored input pairs, only for multi-input contrasts. No clock or policy selection from outcomes.'),
        caveats=[
        'The service definition uses wall time at rank-level CUDA-synchronized boundaries. It cannot resolve SM occupancy, spin inside collectives, or overlap inside a service interval. Kernel-only bubble is unobserved.',
        'Active includes model, transport within the model, gradient reduction and optimizer service. A publisher join within an asynchronous model interval is left inside service to avoid double counting.',
        'Sync covers the explicit readiness fence and terminal synchronization. Handoff includes step launch, dispatch, predecessor and intertask gaps. Tail runs from local synchronized exit to the end of the measured step.',
        'Clock includes measured rank gate waits and only the parts of residual controller waits falling in a handoff or tail gap. A synchronous static sweep charges both writes in full. The remaining CPU wait is not added to busy ranks.',
        'For each rank the five integer bins sum to the full window in ns. Divide by steps and 1e9 for GPU seconds. B equals 8*T minus summed active, and the fraction is B/(8*T).',
        'Use the paired primary wall times and gross meter joules, excluding warmup. The endpoint quiet period is outside T. The three-way flag describes a point estimate without a significance claim.'])

def jobs(root):
    for prefix in ('d38','d42','d46'):
        for f in sorted((root/prefix).glob('phase*/traj8*-statistics.json')):
            folder=f.parent/'a'/f.name.removesuffix('-statistics.json')
            assert (folder/'result.json').is_file()
            yield folder,f,'video'
    for f in sorted((root/'d38/scale/a').glob('wide8d*/audit.json')):
        yield f.parent,f,'scale'
    for f in sorted((root/'peer2/d46/flex').glob('qstudy46*-audit.json')):
        yield f.parent/'c'/f.name.removesuffix('-audit.json'),f,'flex'

def check(root,exact):
    folder=root/'d49'
    if not folder.exists():return
    names=set()
    for job,paired,kind in jobs(root):
        path=folder/(job.name+'.json')
        assert path not in names
        names.add(path)
        exact(path,evaluate(job,paired,kind))
    assert names==set(folder.glob('*.json'))

if __name__=='__main__':
    print(json.dumps(evaluate(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),allow_nan=False,separators=(',',':')))

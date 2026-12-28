"""Official D39 Hetu planner, frozen real batch IDs and hardware-derived clock masks."""
import contextlib,sys,math,os,json,collections,concurrent.futures
from pathlib import Path
from statistics import mean,median
from hydra_inputs import assignment,digest,WIDTHS,BUCKETS
from d38_sources import source
from d38_grid import LEVELS

FREQ=LEVELS['qwen']
MAX=max(BUCKETS)
ALPHA=.35
STATIC=[2,2,2,2]
SPLIT=[4,2,1,1]
def read(p):return json.loads(p.read_bytes())

def load(path):
    # The adapter supplies optional import stubs when dependencies are absent.
    # Always load the installed packages first, including the solver dependencies.
    import pulp,pyscipopt,tqdm
    for m in (pulp,pyscipopt,tqdm):assert Path(m.__file__).is_file()
    folder=path/'examples/hydraulis'
    sys.path.insert(0,str(folder))
    from strategy import cost_model as cost,clockstrider_freq_planner as planner,new_dynamic as nd
    assert nd is planner._import_new_dynamic() and nd.MINI_TRIAL_NUM==100
    assert nd.dynamic_strategy_time_cost is cost.dynamic_strategy_time_cost
    assert nd.pulp is pulp and nd.Model is pyscipopt.Model
    for m in (planner,cost,nd):assert Path(m.__file__).resolve().parent==(folder/'strategy').resolve()
    parts=planner.enumerate_sp_partitions(8,list(WIDTHS))
    assert len(parts)==10 and STATIC in parts and SPLIT in parts and [8] in parts
    return planner,nd,cost,parts


def calibration(root,prices,node='a',stage='d38'):
    from check_rl_loop import quiet
    from scaling_protocol import digest
    assert node in ('a','c')
    tau=root/node/'tau03.json'
    records=read(tau)
    assert records['idle_confirmed'] and records['reset'][0]==0
    switch={}
    serialized=[]
    for w in WIDTHS:
        rows=[q for q in records['rows'] if q['width']==w and q['rep']>0]
        assert len(rows)==10
        delays=[median(q[k] for q in rows)/1.e6 for k in ('lock_ns','reset_ns')]
        switch[str(w)]=sum(delays)/1000
        if w==8:serialized=delays
    idle=[]
    for folder in sorted((root/stage/node).glob('gridqwen*')):
        if (folder/'audit.json').is_file():
            assert digest(folder/'result.json') in prices['audits']
            idle.append(quiet(read(folder/'result.json')['quiescent'])['mean_power_w'])
    assert len(idle)==len(prices['audits']) and min(idle)>0
    # Only command time and idle power are measured. Keep the upstream
    # conservative guard, settling delay and default power ceiling explicit.
    cfg=dict(guard_ms=5.,settle_ms=15.,switch_ms=max(serialized),max_w_per_gpu=700.,
             switch_j=0.,calibrated=False)
    return dict(tau=digest(tau),switch=switch,settings=dict(idle_w=mean(idle),cal=cfg,strict=True))

def fit(root,planner,node='a',stage='d38'):
    import numpy as np
    import scipy
    p=root/stage/'pricesqwen.json'
    d=read(p)
    assert d['stage']=='qwen' and d['manifest']==digest(root/stage/'gridqwen.json')
    index={(q['width'],q['f'],q['length']):q for q in d['cells']}
    assert len(index)==len(d['cells'])==len(BUCKETS)*len(WIDTHS)*len(FREQ)
    models=[]
    tables=dict(ms={},energy={})
    for w in WIDTHS:
        for f in FREQ:
            data=[index[w,f,l] for l in BUCKETS]
            ms=[q['seconds']*1000 for q in data]
            energy=[q['aux25_j'] for q in data]
            assert min(ms+energy)>0
            def make(ids):
                xs=[BUCKETS[i] for i in ids]
                curve=planner.fit_quadratic_abc(xs,[ms[i] for i in ids])
                assert min(curve[k] for k in 'abc')>=0
                ecurve=dict(curve,log_s=[math.log2(t) for t in xs],watts=[energy[i]*1000/ms[i] for i in ids])
                return curve,ecurve
            curve,ecurve=make(range(len(ms)))
            tables['ms'][w,f]=curve
            tables['energy'][w,f]=ecurve
            rows=[]
            for i,x in enumerate(BUCKETS):
                cv=make([j for j in range(len(ms)) if j!=i])
                point=dict(length=x,gross_j=data[i]['j'],poll20_j=data[i]['polled_j'],measured_team_w=ecurve['watts'][i])
                for k,y,u,v in [('ms',ms[i],curve,cv[0]),('j',energy[i],ecurve,cv[1])]:
                    fit=planner.eval_quadratic(u,x)
                    hold=planner.eval_quadratic(v,x)
                    point[k]=dict(actual=y,fitted=fit,heldout=hold,ape=abs(fit/y-1),heldout_ape=abs(hold/y-1))
                rows.append(point)
            models.append(dict(width=w,frequency=f,curve=curve,energy_curve=ecurve,points=rows,
                cv_mape={k:mean(v[k]['heldout_ape'] for v in rows) for k in ('ms','j')}))
    return dict(models=models,prices=digest(p),numpy=np.__version__,scipy=scipy.__version__,
        source=d['source'],topology=d['topology'],**calibration(root,d,node,stage),
        fit='Official normalized NNLS in milliseconds. Energy uses T times interpolated active team watts sampled every 25 ms on log2 length. Idle gaps are priced once. Gross counter energy is retained separately.'),tables

def policy(seq,layout,planner,tables,settings,balanced,blind=False,original=None):
    def price(field,w,f,j):return planner.eval_quadratic(tables[field][w,f],seq[j])
    teams=[]
    widths=[]
    rows=[]
    at=0
    for width,jobs in layout:
        profiles={}
        points=[]
        for f in FREQ:
            t=sum(price('ms',width,f,j) for j in jobs)
            e=sum(price('energy',width,f,j) for j in jobs)
            points.append((f,t,e))
            profiles[str(f)]=dict(ms=t,seconds=t/1000,j=e)
        rows.append(points)
        widths.append(width)
        teams.append(dict(width=width,jobs=jobs,ranks=list(range(at,at+width)),profiles=profiles))
        at+=width
    cp=max(q[0][1] for q in rows)
    available=[]
    protected=[]
    for q,points in zip(teams,rows,strict=True):
        ratio=points[0][1]/cp
        q.update(critical=ratio>=.96,slack_ratio=ratio)
        keep=balanced or blind or q['critical']
        if keep:protected.extend(q['ranks'])
        available.append(points[:1] if keep else points)
    raw=planner.pick_group_freqs(rows,widths,**settings) if not blind else None
    if original is not None:assert raw==original['frequency_selection']
    safe=planner.pick_group_freqs(available,widths,**settings)
    assert safe is not None
    mask=[]
    for q,f in zip(teams,safe['freqs'],strict=True):
        q['target_sm_mhz']=f
        mask.extend([f]*q['width'])
    assert len(mask)==8 and protected and all(not mask[i] for i in protected)
    return dict(layout=layout,mask=mask,protected=protected,abstain=balanced,teams=teams,
        moment=assignment(seq,layout),critical_s=cp/1e3,unrestricted=raw,applied=safe)

def recover(seq,mode,planner,nd,cost,parts,tables,settings,alpha=ALPHA):
    """Read original indices from the real return values, including ties in document length."""
    calls=[]
    parameters=[]
    def observe(frame,ev,value):
        if ev!='return' or frame.f_code is not nd.dynamic_strategy.__code__:return
        q=frame.f_locals
        assert q['batch_seqlen_array'].tolist()==seq
        assert all(x==MAX for x in q['max_seqlen_list'])
        assert q['sorted_indices']==list(range(len(q['max_seqlen_list'])))
        strategies=q['strategy_pool']['strategies']
        assert [s['sp'] for s in strategies]==list(WIDTHS)
        if parameters:assert parameters==strategies
        else:parameters.extend(strategies)
        sids=q['strategy_id_list']
        part=[strategies[i]['sp'] for i in sids]
        assert part==parts[len(calls)]
        assert value is not None
        objective,raw=value
        if raw is None:
            assert math.isinf(objective)
            calls.append(dict(widths=part,reason='empty team rejected upstream'))
            return
        layout=[[w,[int(x) for x in raw[i]]] for i,w in enumerate(part)]
        assignment(seq,layout)
        used=max(sum(cost.dynamic_strategy_time_cost(q['strategy_pool'],sid,seq[j]) for j in jobs)
                 for sid,(_,jobs) in zip(sids,layout,strict=True))
        assert math.isclose(used,objective,rel_tol=1.e-11)
        calls.append(dict(widths=part,layout=layout,objective=float(objective)))
    before=sys.getprofile()
    assert before is None
    try:
        sys.setprofile(observe)
        result=planner.plan_flexsp_batch(seq.copy(),8,list(WIDTHS),tables['ms'],tables['energy'],
            {w:MAX for w in WIDTHS},0,mode=mode,alpha_energy=alpha,f_floor=1575,**settings)
    finally:sys.setprofile(before)
    if mode!='native':
        # The official CS and intercept branches return lengths, not indices.
        # Repeated lengths are indistinguishable to the solver. Reattach the
        # original sequence IDs in stable input order, consuming each once.
        assert not calls and mode in ('cs_l1','c_blind')
        bank=collections.defaultdict(collections.deque)
        for i,t in enumerate(seq):bank[t].append(i)
        layout=[[g['sp'],[bank[v].popleft() for v in g['seqs']]] for g in result['groups']]
        assert not any(bank.values())
        assignment(seq,layout)
        return dict(upstream=result,identity_rule='stable FIFO for ties in length'),layout
    assert len(calls)==len(parts) and [q['widths'] for q in calls]==parts
    feasible=[v for v in calls if 'layout' in v]
    win=min(feasible,key=lambda q:q['objective'])
    assert result['partition']==win['widths'] and result['pred_objective']==round(win['objective'],5)
    for (w,idx),group in zip(win['layout'],result['groups'],strict=True):
        assert w==group['sp'] and [seq[i] for i in idx]==group['seqs']
    return dict(upstream=result,strategies=parameters,candidates=calls),win['layout']


def solve(job):
    path,name,entry,tables,settings=job
    seq=entry['lengths']
    same=len(set(seq))==1
    assert (name=='balanced')==same
    modules=load(path)
    planner=modules[0]
    histories={}
    winners={}
    with open(os.devnull,'w') as f,contextlib.redirect_stdout(f):
        for role,mode in [('native','native'),('cs','cs_l1'),('c_blind','c_blind')]:
            histories[role],winners[role]=recover(seq,mode,*modules,tables,settings)
    native=histories['native']
    roles={}
    for role,widths in [('static',STATIC),('split',SPLIT)]:
        part=next(q for q in native['candidates'] if q['widths']==widths)
        if role=='static':assert 'layout' in part
        if 'layout' in part:roles[role]=policy(seq,part['layout'],planner,tables,settings,same)
    for role,layout in winners.items():
        chosen='native' if role=='cs' and same else role
        original=histories[chosen]['upstream']
        roles[role]=policy(seq,winners[chosen],planner,tables,settings,same,role=='c_blind',original)
        for p,q in zip(roles[role]['teams'],original['groups'],strict=True):
            assert p['ranks']==q['ranks'] and p['width']==q['sp']
            assert round(p['profiles']['0']['ms'],5)==q['pred_t_unl']
    if same:assert roles['native']==roles['cs'] and all(not any(r['mask']) for r in roles.values())
    return dict(entry,cohort=name,solves=histories,roles=roles)

def run(root,path,workers,node='a'):
    src=source(path,False)
    planner,nd,cost,parts=load(path)
    assert node in ('a','c')
    acquisition=root if node=='a' else root/'peer2'
    facts,tables=fit(acquisition,planner,node)
    assert src==facts['source']
    index=root/'t29/documents.json'
    data=read(index)
    assert data['calibration']==list(BUCKETS)
    docs=data['cohorts']
    jobs=[(path,k,d,tables,facts['settings']) for k,v in docs.items() for d in v['cases']]
    assert len(jobs)==80
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(solve,jobs))
    cohorts={k:[q for q in rows if q['cohort']==k] for k in docs}
    return dict(**facts,documents=digest(index),world=8,stages=cohorts,
            partitions=parts,frequencies=FREQ,widths=list(WIDTHS),alpha=ALPHA,max_seqlen=MAX,trials=nd.MINI_TRIAL_NUM,
            native='Original dynamic_strategy with the unlocked NNLS quadratic and c=0. All ten partitions are considered.',
            clockstrider='D39 cs_l1 scores the full polynomial and exact group frequency choice with exponent 0.35.',
            c_blind='FlexSP_C_Intercept_FreqBlind retains c, assigns by unlocked makespan and always requests 0.',
            application='Balanced retains native placement for CS. Critical and near-critical teams remain at Boost. Remaining frequencies use the same official selector with strict parity.',
            static='Restrict only the partition to 2222 or 4211. Use the original new_dynamic sequence assignment for that partition.')

if __name__=='__main__':
    doc=run(*map(Path,sys.argv[1:3]),int(sys.argv[3]),*sys.argv[4:])
    print(json.dumps(doc,separators=(',',':'),allow_nan=False))

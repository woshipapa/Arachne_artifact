"""D42 paired inference. The sampling unit is one independent batch, never one poll."""
from statistics import mean,stdev
from collections import Counter
import math
import numpy as np

SEED=42221
DRAWS=20_000
N=30
PRIMARY=('combined','equal_native','equal_intercept','equal_time')

def rounded(x):
    assert math.isfinite(x)
    return float(format(x,'.12g'))

def left(t,df):
    # After the Student change of variable t = sqrt(df) cot(theta),
    # the one-sided small tail is proportional to integral sin^(df-1).
    assert 1<=df<=99 and math.isfinite(t)
    if not t:return .5
    theta=math.atan2(math.sqrt(df),abs(t))
    x,w=np.polynomial.legendre.leggauss(64)
    area=theta/2*float(w @ np.sin(theta*(1+x)/2)**(df-1))
    factor=math.exp(math.lgamma((df+1)/2)-math.lgamma(df/2))/math.sqrt(math.pi)
    tail=min(.5,max(0.,area*factor))
    return tail if t<0 else 1.-tail

def paired(x,y):
    d=[b-a for a,b in zip(x,y,strict=True)]
    assert len(d)>=2 and all(math.isfinite(v) for v in d)
    mu=mean(d)
    std=stdev(d)
    # A perfectly constant difference has no variance estimate. No
    # directional discovery is awarded, even for a constant advantage.
    if not std:return dict(mean_difference=rounded(mu),t=None,p=1.,df=len(d)-1,zero_variance=True)
    t=mu*math.sqrt(len(d))/std
    return dict(mean_difference=rounded(mu),t=rounded(t),p=rounded(left(t,len(d)-1)),df=len(d)-1,zero_variance=False)

def holm(values):
    assert values and all(0<=v<=1 for v in values.values())
    output={}
    maximum=0.
    for j,k in enumerate(sorted(values,key=lambda k:(values[k],k))):
        maximum=max(maximum,min(1.,values[k]*(len(values)-j)))
        output[k]=rounded(maximum)
    return output

def indices(n):
    return np.random.Generator(np.random.PCG64(SEED)).integers(0,n,(DRAWS,n),dtype=np.int32)

def compare(left_t,left_e,right_t,right_e,draws):
    values=(left_t,left_e,right_t,right_e)
    assert len({len(v) for v in values})==1 and draws.shape==(DRAWS,len(left_t))
    assert all(a>0 and math.isfinite(a) for v in values for a in v)
    a,b,c,d=[np.asarray(v,dtype=np.float64)[draws].mean(axis=1) for v in values]
    rt,re=mean(right_t)/mean(left_t),mean(right_e)/mean(left_e)
    result={}
    for key,r,vec in [('time',rt,c/a),('energy',re,d/b),('edp',rt*re,(c/a)*(d/b))]:
        result[key]=dict(delta_pct=rounded(100*(r-1)),
            ci95_pct=[rounded(v) for v in np.quantile(100*(vec-1),[.025,.975])])
    pt=paired(left_t,right_t)
    pe=paired(left_e,right_e)
    return dict(relative=result,time=pt,energy=pe,p_dual=max(pt['p'],pe['p']),
        signs=dict(faster=sum(q<p for p,q in zip(left_t,right_t)),lower_energy=sum(q<p for p,q in zip(left_e,right_e)),
                   joint=sum(t<=s and e<j for s,j,t,e in zip(*values))))

def adjust(reports):
    values={k:v['p_dual'] for k,v in reports.items()}
    for k,p in holm(values).items():
        reports[k].update(holm_p=p,significant=p<=.05)

def matched(series,book,samples,contrasts):
    from d42_flex_protocol import CODES
    count=len(book)
    assert count in (30,50) and len(series)==count+10 and all(r['warmup']==(i<10) for i,r in enumerate(series))
    labels=[v['guard'] for v in series[10:]]
    draws=indices(count)
    stats={}
    terms={}
    for label,(block,base,target) in contrasts.items():
        if not all(block in v for v in book):continue
        records=[]
        for j,entry in enumerate(book):
            p=entry[block]
            obs={}
            for arm in (base,target):
                ab=[samples[f] for f in p[arm]]
                assert len(ab)==2 and ab[0]['mask']==ab[1]['mask']
                def avg(k):return mean(s[k] for s in ab)
                obs[CODES[arm]]=dict(traces=p[arm],iter_ts=avg('seconds'),iter_es=avg('j'),
                    steady_ts=avg('steady_s'),steady_es=avg('steady_j'),target=ab[0]['mask'],
                    sm_mhz=avg('sm'),**{'0x4':avg('cap')},writer_ms=avg('writer_ms'),cw_wait_ms=avg('wait_ms'))
            records.append(dict(index=j,input_index=j+10,state=labels[j]['status'],tie=labels[j]['tie'],
                basis=labels[j]['basis'],observations=obs))
        def test(steady):
            quantities=['steady_ts','steady_es'] if steady else ['iter_ts','iter_es']
            return compare(*[[row['observations'][CODES[arm]][key] for row in records]
                             for arm in (base,target) for key in quantities],draws)
        terms[label]=dict(baseline=CODES[base],treatment=CODES[target],samples=records)
        stats[label]=dict(primary=test(False),steady=test(True))
    assert all(k in stats for k in PRIMARY)
    for method in ('primary','steady'):
        adjust({k:v[method] for k,v in stats.items()})
    return dict(epochs=terms,inference=stats,policy=dict(states=dict(Counter(t['status'] for t in labels)),
        ties=sum(t['tie'] for t in labels),reason=dict(Counter(t['basis'] for t in labels))),
        statistics=dict(batches=count,excluded_warmup=10,seed=SEED,draws=DRAWS,
            primary='Mean of two mirrored observations per batch. Time and total counter energy include the measured controller. No performance-based filtering. Paired one-sided t tests use treatment minus reference, alternative less.',
            joint='Maximum of the two one-sided p values. Holm correction across all complete contrasts within the cohort, separately for the primary and steady families.',
            interval='Paired whole-batch percentile bootstrap on ratios of means. EDP is the product of mean time and mean energy. Samples use identical indices across arms and metrics.',
            ties='Planner ties are identified before timing. Raw differences on fallback and unchanged layouts remain visible. No tie is credited as a planner win.'))

def family(cohorts):
    """Four predeclared contrasts across four cohorts. Reserve every not-yet-run test."""
    keys=('github','common_crawl','wikipedia','balanced')
    assert set(cohorts)<=set(keys)
    values={}
    pending=[]
    for k in keys:
        for arm in PRIMARY:
            test=k+'/'+arm
            if k in cohorts:values[test]=cohorts[k]['inference'][arm]['primary']['p_dual']
            else:pending.append(test);values[test]=1.
    adjusted=holm(values)
    return dict(total=len(values),pending=pending,results={k:dict(p_dual=p,holm_p=adjusted[k])
                for k,p in values.items() if k not in pending})

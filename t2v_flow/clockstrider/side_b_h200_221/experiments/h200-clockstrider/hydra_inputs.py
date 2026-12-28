"""T29. Preserve original document rows and IDs across all planning and timing arms."""
from pathlib import Path
import hashlib,json,random,sys

DATA='159eb828510ae6b618de7e10f27140638e91ab98'
HETU='5a5ce75ca4029d0767e1bdec44b21cbf9963d5d5'
STRATEGY={'cost_model.py':'43dc17c40bda010f4d45ee736c0421da5ae30f4491d12037decf55a518c3ab39',
          'dynamic_pulp.py':'ab1aae2fc210edb22f59d63873a8a0cb8aebdad98447eb2e847c953f0e78a3a0'}
INPUTS={'github':'6d08d0192cce25e6cec26430b2f7e8d4eba492b0369f60612efb910827f669e3',
        'common_crawl':'fda3698b0e24b2dc1f0fcf42cba62da6329bd4072c93553a24a95d5039b115fc',
        'wikipedia':'50cb24ddf5a6cc0c36daabeeb82e61af727f9dbb557f539ef266bb529a51c960'}
ITERATIONS=20
WIDTHS=(1,2,4,8)
BUCKETS=(512,2048,4096,8192,16384,32464)
BANDS=((512,1024,2),(1024,2048,1),(2048,4096,1),(4096,8192,2),(8192,16384,1),(16384,32464,1))

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def moment(lengths):
    assert len(lengths)>0 and all(isinstance(x,int) and x>0 for x in lengths)
    return dict(sum_l=sum(lengths),sum_l2=sum(x*x for x in lengths),causal_pairs=sum(x*(x+1)//2 for x in lengths))

def assignment(lengths,layout,n=8):
    # Always preserve whole documents. Only an individual attention may be
    # sharded across a team, and the union must match the original ID list.
    jobs=[]
    ranks=[]
    for w,group in layout:
        assert w in WIDTHS and group and len(ranks)%w==0
        assert all(type(j) is int and 0<=j<len(lengths) and lengths[j]%w==0 for j in group)
        jobs.extend(group)
        ranks.extend([[lengths[j]//w for j in group] for i in range(w)])
    assert sorted(jobs)==list(range(len(lengths))) and len(ranks)==n
    ordered=[lengths[j] for j in jobs]
    guard=moment(ordered)
    before=moment(lengths)
    assert guard==before and sum(map(sum,ranks))==before['sum_l']
    ratio=guard['causal_pairs']/before['causal_pairs']
    assert ratio==guard['sum_l2']/before['sum_l2']==1.0
    return dict(**guard,pack=ranks,seq_tokens=list(map(sum,ranks)),iso_token=True,
                flop_r=guard['sum_l2']/before['sum_l2'],attn_flops_ratio_vs_nat=ratio)

def generate(flex,hetu):
    from disclosure import summary
    import numpy as np
    strategies=hetu/'examples/hydraulis/strategy'
    assert {name:digest(strategies/name) for name in STRATEGY}==STRATEGY
    result={}
    for index,(name,sha) in enumerate(INPUTS.items()):
        path=flex/'galvatron/datasets'/(name+'.txt')
        assert digest(path)==sha
        lengths=np.loadtxt(path,dtype=np.int64)
        assert len(lengths)==1_000_000 and min(lengths)>0
        support={str(s):int(np.flatnonzero(lengths==s)[0]) for s in BUCKETS}
        rng=random.Random(221+index)
        # Global row IDs, zero based. Disjoint calibration rows. The equal
        # Ulysses split requires divisibility a priori. Never edit a length.
        sets=[[] for _ in range(ITERATIONS)]
        for low,high,count in BANDS:
            ids=np.flatnonzero((lengths>=low)&(lengths<high)&(lengths%8==0))
            pool=[int(i) for i in ids if int(i) not in support.values()]
            sampled=rng.sample(pool,count*ITERATIONS)
            for k,t in enumerate(sampled):sets[k%ITERATIONS].append(t)
        assert len({i for row in sets for i in row})==8*ITERATIONS
        cases=[]
        for j,ids in enumerate(sets):
            rng.shuffle(ids)
            seq=[int(lengths[i]) for i in ids]
            assert len(seq)==8
            cases.append(dict(index=j,rows=ids,lengths=seq,**moment(seq)))
        result[name]=dict(sha256=sha,calibration_rows=support,cases=cases,
            per_sequence=summary([l for case in cases for l in case['lengths']]))
    seq=[8192]*8
    result['balanced']=dict(control='synthetic equal lengths',cases=[
        dict(index=j,rows=None,lengths=seq,**moment(seq)) for j in range(ITERATIONS)],
        per_sequence=summary(seq*ITERATIONS))
    return dict(protocol='T29.documents.v1',data_commit=DATA,hetu_commit=HETU,hetu_files=STRATEGY,
        widths=list(WIDTHS),calibration=list(BUCKETS),bands=[list(x) for x in BANDS],seed=221,
        sampling='Each original document is sampled once. Stratified without replacement from zero-based source row IDs with lengths divisible by eight. Lower endpoint inclusive, upper exclusive. No clipping or rescaling. Random token IDs, not original text.',
        cohorts=result)

if __name__=='__main__':print(json.dumps(generate(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))

"""Freeze real shape buckets and disjoint H200 calibration groups before a hardware read."""
from pathlib import Path
import hashlib,json,math,sys,re
from hydra_inputs import BUCKETS,WIDTHS
from exact_tokens import grid
from cp_bytes import attention
import t28

SCHEMA='d38.hardware.v1'
SHORT='d48.heldout.1024.v1'
SHORT_ROWS=dict(github=4986,common_crawl=1588,wikipedia=574)
FRAMES=list(range(5,130,4))
LEVELS={'vae':[0,1575,1770],'dit':[0,1770,1905],'qwen':[0,1575,1770,1905]}
SHAPES={360:(352,656),720:(1280,720),1080:(1072,1936)}
LIMIT=20

def sha(x):return hashlib.sha256(x).hexdigest()

def extension(shape):
    """D32 marker relative to the 57-frame DP4 training ceiling.

    Retain the actual provenance in the 129-frame calibration trace.
    The label changes no shape, seed, task assignment or duration.
    """
    if shape and tuple(shape[2:])==SHAPES[1080]:
        return dict(synthetic_frame_extension=shape[1]>57)
    return {}

def shapes(root,artifact,res):
    from trace_sources import torch_shape
    from d38_sources import git,REV
    raw=artifact/'simulation_data'/f'simulation_log_hunyuan_{res}p_129.txt'
    assert raw.read_bytes()==git(artifact,'show',REV+':simulation_data/'+raw.name)
    src=(root/'stage-input.json').read_bytes()
    stage=json.loads(src)['stages'][str(res)]
    groups={}
    for idx,m in enumerate(torch_shape.findall(raw.read_text())):
        it,rank,*x=map(int,m)
        if tuple(x[2:])!=SHAPES[res]:continue
        groups.setdefault(tuple(x),dict(bfhw=x,source=raw.name,iteration=it,rank=rank,ordinal=idx))
    missing=set(FRAMES)-{v[1] for v in groups}
    assert missing==({5,9} if res==360 else set())
    for f in missing:
        x=(6,f,*SHAPES[res])
        groups[x]=dict(bfhw=list(x),source='explicit extension of shortest 360p batch at F13')
    for v in stage['cases']:
        for i,x in enumerate(v['shapes']):
            groups.setdefault(tuple(x),dict(bfhw=x,source=stage['log'],iteration=v['index'],rank=2*i))
    assert {k[1] for k in groups}==set(FRAMES)
    rows=[]
    for i,(x,d) in enumerate(sorted(groups.items(),key=lambda p:(p[0][1],p[0][0]))):
        assert 1<=x[0]<=6 and x[2:]==SHAPES[res]
        seed=3800000+res*100+i
        gates=[t28.predict(list(x),w,packed=True) for w in WIDTHS]
        assert len({g['attn_flops'] for g in gates})==1 and all(g['attn_flops_ratio_vs_nat']==1. for g in gates)
        rows.append(dict(**d,**extension(d['bfhw']),key=i,seed=seed,tokens=gates[0]['tokens'],flops=gates[0]['attn_flops']))
    return rows,dict(full=sha(raw.read_bytes()),dp4=sha(src),registered_log=stage['sha256'])

def order_key(job,kind,p):
    if kind=='qwen':return job['length']
    b,f,h,w=job['bfhw']
    length=job['tokens']//b
    if kind=='vae':return math.ceil(4*b/p)*f*h*w
    return b*length*(12*1536+2*length)

def batches(jobs,width,kind):
    # Concurrent teams see adjacent workloads. Their per-rank clocks and
    # hardware counter ends share one global phase214 bracket.
    groups=8//width
    ordered=sorted(jobs,key=lambda job:(order_key(job,kind,width),job['key']))
    for offset in range(0,len(jobs),groups):
        ids=[q['key'] for q in ordered[offset:offset+groups]]
        # Preserve every original row. Exact calibration replicas fill
        # otherwise unused GPUs and are separately marked in the record.
        yield dict(keys=[ids[j%len(ids)] for j in range(groups)],primary=len(ids))

def schedule(rows,kinds):
    output=[]
    for width in WIDTHS:
        for kind in kinds:
            for spec in batches(rows,width,kind):
                output.append(dict(index=len(output),kind=kind,width=width,**spec,frequencies=LEVELS[kind]))
    return output

def spec(root,artifact,stage):
    src=json.loads((root/'d38/sources.json').read_bytes())
    if stage=='qwen':
        raw=(root/'t29/documents.json').read_bytes()
        d=json.loads(raw)
        assert d['calibration']==list(BUCKETS)
        rows=[dict(key=i,length=s,seed=221000+s,source={k:x['calibration_rows'][str(s)]
            for k,x in d['cohorts'].items() if k!='balanced'}) for i,s in enumerate(BUCKETS)]
        files=dict(documents=sha(raw))
        kinds=['qwen']
    else:
        rows,files=shapes(root,artifact,int(stage))
        kinds=['vae','dit']
    output=dict(schema=SCHEMA,stage=stage,source=src['hetu' if stage=='qwen' else 'arachne'],
        inputs=files,jobs=rows,waves=schedule(rows,kinds),topology=src['topology'])
    validate(output)
    return output

def validate(doc):
    assert doc['schema']==SCHEMA and doc['topology']['world']==8
    jobs=doc['jobs']
    assert [x['key'] for x in jobs]==list(range(len(jobs)))
    q=doc['stage']=='qwen'
    kinds=['qwen'] if q else ['vae','dit']
    if 'supplement' in doc:
        assert doc['supplement']==SHORT and q
        assert jobs==[dict(key=0,length=1024,seed=222024,source=SHORT_ROWS)]
    elif q:assert [x['length'] for x in jobs]==list(BUCKETS)
    else:
        assert {x['bfhw'][1] for x in jobs}==set(FRAMES)
        for x in jobs:
            assert tuple(x['bfhw'][2:])==SHAPES[int(doc['stage'])]
            assert {k:x[k] for k in ('synthetic_frame_extension',) if k in x}==extension(x['bfhw'])
            for w in WIDTHS:
                proof=t28.predict(x['bfhw'],w,packed=True)
                assert proof['iso_token'] and proof['tokens']==x['tokens'] and proof['attn_flops']==x['flops']
                for r in range(w):
                    n=x['tokens']//x['bfhw'][0]
                    a=attention(x['bfhw'][0],n,12,128,30,w,r)[0]
                    b=attention(x['bfhw'][0],n,12,128,30,w,r,packed=True)[0]
                    assert {k:v[1] for k,v in a.items()}=={k:v[1] for k,v in b.items()}
                    if w>1:assert b['ulysses'][0]==180
    assert doc['waves']==schedule(jobs,kinds)
    for w in WIDTHS:
        for k in kinds:
            seq=[x for v in doc['waves'] if v['width']==w and v['kind']==k for x in v['keys'][:v['primary']]]
            assert sorted(seq)==list(range(len(jobs)))
    return doc

def repetitions(times,lower=1):
    # Bound quantization on short inputs without reducing a long job.
    assert all(t>0 and math.isfinite(t) for t in times)
    span=max(2.6,max(times))
    return [max(lower,math.ceil(2.6/t),round(span/t)) for t in times]

def sequence(frequencies):
    assert frequencies[0]==0 and len(frequencies)==len(set(frequencies))
    return frequencies+frequencies[::-1]

if __name__=='__main__':
    root,artifact=map(Path,sys.argv[1:3])
    for stage in ('360','720','1080','qwen'):
        d=spec(root,artifact,stage)
        target=root/'d38'/('grid'+stage+'.json')
        target.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
        print(stage,len(d['jobs']),len(d['waves']),sum(2*len(t['frequencies']) for t in d['waves']),sha(target.read_bytes())[:12])

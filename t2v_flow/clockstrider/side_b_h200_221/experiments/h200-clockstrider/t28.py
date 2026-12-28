"""Integer self-attention work ledger for full, noncausal video attention."""
from math import gcd
from exact_tokens import partition,grid

SCHEMA='wan.ulysses.ring.v1'
PACKED='wan.ulysses.ring.qkv.v2'
FIELDS=['dispatches','u_qkv','u_out','kv_rotations','backward','kv_backward','dkv_backward','flops']

def layout(size,heads,p,rank):
    assert 0<=rank<p and size>=p and heads>0
    u=gcd(heads,p)
    r=p//u
    lengths=partition(size,p)
    chunks=[sum(lengths[i:i+u]) for i in range(0,p,u)]
    assert sum(chunks)==size and len(chunks)==r
    row=rank//u
    return dict(u=u,r=r,local=lengths[rank],q=chunks[row],
                k=[chunks[(row-i)%r] for i in range(r)],heads=heads//u)

def expected(batch,length,heads,dim,depth,p,rank,*,packed=False):
    shard=layout(length,heads,p,rank)
    u,r=shard['u'],shard['r']
    # Two dense products per attention, two FLOPs per multiply-add. Count
    # checkpoint replay separately from the logical forward of each layer.
    one=4*batch*shard['q']*sum(shard['k'])*shard['heads']*dim
    u_on=int(u>1)
    layer=[2,(2 if packed else 6)*u_on,2*u_on,2*(r-1),1,r-1,r if r>1 else 0,2*one]
    return dict(schema=PACKED if packed else SCHEMA,b=batch,length=length,sp=p,rank=rank,head_dim=dim,depth=depth,
        after_ulysses=shard,rank_attn_flops=one*depth,rank_recompute_flops=one*depth,
        rank_tokens=batch*shard['local'],layers=[layer.copy() for _ in range(depth)])

def validate(records,shape,p,*,heads=12,dim=128,depth=30,packed=False):
    tokens=grid(shape,p)
    L=tokens['per_clip']
    assert len(records)==p
    for i,t in enumerate(records):
        assert t==expected(shape[0],L,heads,dim,depth,p,i,packed=packed),(i,shape,p)
    raw=sum(t['rank_tokens'] for t in records)
    dense=4*shape[0]*heads*dim*L**2*depth
    actual=sum(t['rank_attn_flops'] for t in records)
    assert dense==actual==sum(t['rank_recompute_flops'] for t in records)
    assert raw==tokens['global_tokens']
    assert actual/dense==1.000
    return dict(tokens=raw,iso_token=True,attn_flops=actual,dense_attn_flops=dense,
        attn_flops_ratio_vs_nat=actual/dense,recompute_flops=actual,heads=heads,dim=dim,depth=depth)

def predict(shape,p,*,packed=False):
    b=shape[0]
    length=grid(shape,p)['per_clip']
    return validate([expected(b,length,12,128,30,p,i,packed=packed) for i in range(p)],shape,p,packed=packed)

def observed(events,tasks,*,packed=False):
    assert len(events)>0 and tasks
    forward=0
    positions=0
    for name,(shape,ranks) in tasks.items():
        truth=validate([events[i]['t28'][name] for i in sorted(ranks)],shape,len(ranks),packed=packed)
        positions+=truth['tokens']
        forward+=truth['attn_flops']
    for i,row in enumerate(events):
        assert set(row['t28'])=={name for name,(_,ranks) in tasks.items() if i in ranks}
    return dict(attn_flops_ratio_vs_nat=1.0,iso_token=True,tokens=positions,attn_flops=forward,
                recompute_flops=forward,checked_tasks=len(tasks))

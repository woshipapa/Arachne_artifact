"""Replay D32 model collectives from sequence lengths and the actual rank layout."""
from t28 import layout
from exact_tokens import partition

def attention(batch,length,heads,dim,depth,n,rank,size=2,*,packed=False):
    detail=layout(length,heads,n,rank)
    u,r=detail['u'],detail['r']
    h=detail['heads']
    local=detail['local']
    k=detail['k']
    comm={}
    peer={}
    unit=batch*h*dim
    if u>1:
        # Q,K,V twice plus adjoint of O. Reverse direction is O twice plus
        # adjoints of Q,K,V. Variable splits change byte totals per rank.
        comm['ulysses']=((6 if packed else 12)*depth,(7*u*local+5*k[0])*depth*unit*size)
        if n==12:
            widths=partition(length,n)
            lo=rank//6*6
            own=sum(widths[lo:lo+6])
            away=length-own
            partner=widths[(rank+6)%12]
            assert u==12
            peer['ulysses']=((6 if packed else 12)*depth,(7*6*local+5*away)*depth*unit*size,
                              (7*6*partner+5*own)*depth*unit*size)
    if r>1:
        # Three trips per hop for K/V (forward, replay, backward).
        # One complete FP32 circuit accumulates dK/dV at the original rank.
        comm['ring_kv']=(3*(r-1)*depth,3*sum(k[:-1])*depth*unit*2*size)
        comm['ring_grad']=(r*depth,length*depth*unit*2*4)
        if n==16 and rank%8<u:
            assert r==4 and u==4
            recv=3*sum(k[1:])*depth*unit*2*size
            sent=3*sum(k[(j+r//2)%r] for j in range(1,r))*depth*unit*2*size
            peer['ring_kv']=(comm['ring_kv'][0],sent,recv)
            peer['ring_grad']=(*comm['ring_grad'],comm['ring_grad'][1])
    return comm,peer

def verify(event,dims,n,rank,*,packed=False):
    b,f,h,w=dims['bfhw']
    assert b==1 and n in (8,12,16)
    wanted,wire=attention(b,dims['per_clip'],12,128,30,n,rank,packed=packed)
    stats=event['comm']
    assert set(stats)==set(wanted)|{'gather','adjoint','sum_'}
    for key,(calls,size) in wanted.items():
        assert (stats[key]['calls'],stats[key]['input_bytes'])==(calls,size),(rank,key,stats[key],size)
    # The VAE encodes 2x2 full-time overlapping tiles. Empty tile holders
    # participate with one equally padded wire slot. The projected DiT channel
    # count is 16 * (1*2*2). Only the projection gather has an adjoint.
    tile=16*((f+3)//4)*(h//16+4)*(w//16+4)*2
    proj=64*max(dims['per_rank'])*2
    assert stats['gather']['calls']==2 and stats['gather']['input_bytes']==tile+proj
    assert stats['adjoint']['calls']==1 and stats['adjoint']['input_bytes']==n*proj
    reduction=stats['sum_']
    buckets=reduction['buckets']
    assert len(buckets)==reduction['calls']>0
    assert all(q>0 and size in (2,4) for q,size in buckets)
    assert sum(q for q,size in buckets)==1418996800
    assert sum(q*size for q,size in buckets)==reduction['input_bytes']
    cross=event['pair_wait']
    if n==8:assert not cross
    else:
        assert set(cross)==set(wire)|{'sum','adjoint','gather'}
        for name,item in cross.items():
            required={'calls','sent','wall_ns','max_ns'}
            if name in wire:required.add('received')
            assert set(item)==required and all(type(v) is int and v>0 for v in item.values())
            assert item['max_ns']+item['calls']-1<=item['wall_ns']<=item['max_ns']*item['calls']
            if name in wire:
                assert (item['calls'],item['sent'],item['received'])==wire[name],(rank,name)
            else:
                assert item['calls']==stats['sum_' if name=='sum' else name]['calls']
                width=n//2
                assert item['sent']==dict(sum=sum(((q+width-1)//width)*size for q,size in buckets),
                                         adjoint=proj,gather=tile+proj)[name]
    return sorted(wanted)

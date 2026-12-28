"""Hierarchical SP across two hosts. Exchange only each rank's slice over the CPU pair.
Use NCCL for the local fan-out, reduce-scatter for the adjoint, and one exchange
per rank. The adapters also work with a CPU Gloo group for small oracle tests.
"""
from time import monotonic_ns as ns
import torch
import torch.distributed as dist
from torch.nn import functional as F

class TwoHosts:
    def __init__(self,local,pair):
        self.local=local
        self.pair=pair
        self.w=dist.get_world_size(local)
        self.i=dist.get_rank(local)
        self.node=dist.get_rank(pair)
        assert dist.get_world_size(pair)==2
        assert dist.get_rank()==self.node*self.w+self.i
        self.peer=(1-self.node)*self.w+self.i
        self.reset_counters(False)

    def reset_counters(self,monitor=True):
        self.bytes=0
        self.rounds=0
        self.waits={} if monitor else None

    def exchange(self,x,phase,recv_rows=None):
        # Gloo transports raw bytes. All arithmetic is on the original device.
        buf=x.contiguous().view(torch.uint8).cpu()
        dst=torch.empty_like(buf) if recv_rows is None else buf.new_empty((recv_rows,*buf.shape[1:]))
        if self.waits is not None:begin=ns()
        r=dist.irecv(dst,self.peer,group=self.pair)
        s=dist.isend(buf,self.peer,group=self.pair)
        r.wait()
        s.wait()
        if self.waits is not None:
            dt=ns()-begin
            counter=self.waits.setdefault(phase,dict(calls=0,sent=0,wall_ns=0,max_ns=0))
            counter['calls']+=1
            counter['sent']+=buf.numel()
            if recv_rows is not None:counter['received']=counter.get('received',0)+dst.numel()
            counter['wall_ns']+=dt
            counter['max_ns']=max(counter['max_ns'],dt)
        self.bytes+=buf.numel()
        self.rounds+=1
        return dst.view(x.dtype).to(x.device)

    def ulysses(self,x,seq,send,recv,reverse):
        from cp_transport import across
        return across(self,x,seq,send,recv,reverse)

    def rotate(self,x,seq,hop,key):
        from cp_transport import around
        return around(self,x,seq,hop,key)

    def local_gather(self,x):
        y=x.new_empty((self.w,*x.shape))
        dist.all_gather_into_tensor(y.view(-1),x.contiguous().view(-1),group=self.local)
        return y

    def rs(self,x):
        # x[local_rank] is the block destined for this local device.
        assert x.shape[0]==self.w
        out=torch.empty_like(x[0],memory_format=torch.contiguous_format)
        dist.reduce_scatter_tensor(out.view(-1),x.contiguous().view(-1),group=self.local)
        return out

    def gather(self,x):
        y=self.exchange(x,'gather')
        packed=torch.stack([x,y] if self.node==0 else [y,x])
        return self.local_gather(packed).transpose(0,1).flatten(0,1)

    def adjoint(self,dy):
        both=self.rs(dy.unflatten(0,(2,self.w)).transpose(0,1))
        return both[self.node]+self.exchange(both[1-self.node],'adjoint')

    def sum_(self,flat):
        n=flat.numel()
        local=self.rs(F.pad(flat.view(-1),(0,-n%self.w)).view(self.w,-1))
        local+=self.exchange(local,'sum')
        flat.view(-1).copy_(self.local_gather(local).view(-1)[:n])

class Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,link):
        ctx.link=link
        return link.gather(x)
    @staticmethod
    def backward(ctx,grad):
        return ctx.link.adjoint(grad),None

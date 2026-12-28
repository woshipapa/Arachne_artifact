"""Device-only builders. Static fork of the worker-local v4 model definitions.

H100 uses ATC47 v4 blocks. RTX uses ATC48 profile blocks and VAE, with the
same non-reentrant checkpoint and micro-gradient policy in every arm.
"""
import contextlib
import math
from pathlib import Path
import sys


def build(model, world, dev, pg_cache, save_on_cpu):
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as ckpt_fn

    class _CommStats:
        a2a_ms = 0.0; ring_ms = 0.0
        @classmethod
        def reset(cls): cls.a2a_ms = 0.0; cls.ring_ms = 0.0

    class _UlyssesA2A(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, pg):
            ctx.pg = pg
            if pg is None or dist.get_world_size(pg) <= 1: return x
            xc = x.contiguous(); out = torch.empty_like(xc)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); dist.all_to_all_single(out, xc, group=pg); e1.record()
            torch.cuda.current_stream().synchronize()
            _CommStats.a2a_ms += float(e0.elapsed_time(e1))
            return out
        @staticmethod
        def backward(ctx, go):
            if ctx.pg is None or dist.get_world_size(ctx.pg) <= 1: return go, None
            goc = go.contiguous(); gi = torch.empty_like(goc)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); dist.all_to_all_single(gi, goc, group=ctx.pg); e1.record()
            torch.cuda.current_stream().synchronize()
            _CommStats.a2a_ms += float(e0.elapsed_time(e1))
            return gi, None

    class _RingExchange(torch.autograd.Function):
        @staticmethod
        def forward(ctx, kv, sr, rr, pg):
            ctx.sr, ctx.rr, ctx.pg = rr, sr, pg
            kvc = kv.contiguous(); out = torch.empty_like(kvc)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for req in dist.batch_isend_irecv([dist.P2POp(dist.isend, kvc, sr, group=pg), dist.P2POp(dist.irecv, out, rr, group=pg)]):
                req.wait()
            e1.record(); torch.cuda.current_stream().synchronize()
            _CommStats.ring_ms += float(e0.elapsed_time(e1))
            return out
        @staticmethod
        def backward(ctx, go):
            goc = go.contiguous(); gi = torch.empty_like(goc)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for req in dist.batch_isend_irecv([dist.P2POp(dist.isend, goc, ctx.sr, group=ctx.pg), dist.P2POp(dist.irecv, gi, ctx.rr, group=ctx.pg)]):
                req.wait()
            e1.record(); torch.cuda.current_stream().synchronize()
            _CommStats.ring_ms += float(e0.elapsed_time(e1))
            return gi, None, None, None

    def _u2d_sdpa(q, k, v, sp_ctx):
        u, r, u_pg, r_pg = sp_ctx["u"], sp_ctx["r"], sp_ctx["u_pg"], sp_ctx["r_pg"]
        B, Sl, nh, hd = q.shape; nhl = nh // u
        if u > 1:
            qkv = torch.stack([q, k, v], dim=0).view(3, B, Sl, u, nhl, hd).permute(3, 0, 1, 4, 2, 5).contiguous()
            qkv = _UlyssesA2A.apply(qkv, u_pg).permute(1, 2, 3, 0, 4, 5).reshape(3, B, nhl, u * Sl, hd)
            qu, ku, vu = qkv[0], qkv[1], qkv[2]
        else:
            qu, ku, vu = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
        if r == 1:
            ou = F.scaled_dot_product_attention(qu, ku, vu)
        else:
            kvc = torch.stack([ku, vu], dim=0)
            acc = F.scaled_dot_product_attention(qu, kvc[0], kvc[1])
            for _ in range(r - 1):
                kvc = _RingExchange.apply(kvc, sp_ctx["ring_send"], sp_ctx["ring_recv"], r_pg)
                acc = acc + F.scaled_dot_product_attention(qu, kvc[0], kvc[1])
            ou = acc * (1.0 / r)
        if u > 1:
            op = ou.view(B, nhl, u, Sl, hd).permute(2, 0, 3, 1, 4).contiguous()
            return _UlyssesA2A.apply(op, u_pg).permute(1, 2, 0, 3, 4).reshape(B, Sl, nh, hd)
        return ou.transpose(1, 2).contiguous()

    class _RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-6):
            super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(d))
        def forward(self, x): return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight

    class _VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv3d(12, 96, 3, padding=1); self.n0 = nn.GroupNorm(16, 96); self.c0 = nn.Conv3d(96, 96, 3, padding=1)
            self.d0 = nn.Conv3d(96, 192, (1,3,3), (1,2,2), (0,1,1)); self.n1 = nn.GroupNorm(16, 192); self.c1 = nn.Conv3d(192, 192, 3, padding=1)
            self.d1 = nn.Conv3d(192, 192, (1,3,3), (1,2,2), (0,1,1)); self.dt = nn.Conv3d(192, 192, (3,1,1), (2,1,1), (1,0,0))
            self.n2 = nn.GroupNorm(16, 192); self.c2 = nn.Conv3d(192, 384, 3, padding=1); self.d2 = nn.Conv3d(384, 384, (1,3,3), (1,2,2), (0,1,1))
            self.head = nn.Conv3d(384, 48, 1)
        def forward(self, x):
            h = F.silu(self.n0(self.stem(x))); h = h + F.silu(self.c0(h)); h = self.d0(h)
            h = F.silu(self.n1(h)); h = h + F.silu(self.c1(h)); h = self.d1(h)
            if h.shape[2] >= 3: h = self.dt(h)
            return self.head(self.d2(self.c2(F.silu(self.n2(h)))))

    class _W22(nn.Module):
        def __init__(self, d=3072, nh=24, ffn=14336):
            super().__init__(); self.nh, self.hd = nh, d // nh
            self.n1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6); self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.sqkv = nn.Linear(d, 3*d, bias=False); self.so = nn.Linear(d, d, bias=False)
            self.cq = nn.Linear(d, d, bias=False); self.ckv = nn.Linear(d, 2*d, bias=False); self.co = nn.Linear(d, d, bias=False)
            self.f0 = nn.Linear(d, ffn, bias=False); self.f2 = nn.Linear(ffn, d, bias=False)
        def forward(self, x, ctx, sp_ctx):
            B, S, D = x.shape; qkv = self.sqkv(self.n1(x)).view(B, S, 3, self.nh, self.hd)
            x = x + self.so(_u2d_sdpa(qkv[:,:,0], qkv[:,:,1], qkv[:,:,2], sp_ctx).reshape(B, S, D))
            cq = self.cq(x).view(B, S, self.nh, self.hd).transpose(1, 2)
            ckv = self.ckv(ctx).view(B, ctx.shape[1], 2, self.nh, self.hd)
            x = x + self.co(F.scaled_dot_product_attention(cq, ckv[:,:,0].transpose(1,2), ckv[:,:,1].transpose(1,2)).transpose(1,2).reshape(B, S, D))
            return x + self.f2(F.gelu(self.f0(self.n2(x)), approximate="tanh"))

    class _Cog(nn.Module):
        def __init__(self, d=3072, nh=48, ffn=12288):
            super().__init__(); self.nh, self.hd = nh, d // nh
            self.n1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6); self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.qkv = nn.Linear(d, 3*d, bias=False); self.proj = nn.Linear(d, d, bias=False)
            self.f0 = nn.Linear(d, ffn, bias=False); self.f2 = nn.Linear(ffn, d, bias=False)
        def forward(self, x, sp_ctx):
            B, S, D = x.shape; qkv = self.qkv(self.n1(x)).view(B, S, 3, self.nh, self.hd)
            x = x + self.proj(_u2d_sdpa(qkv[:,:,0], qkv[:,:,1], qkv[:,:,2], sp_ctx).reshape(B, S, D))
            return x + self.f2(F.gelu(self.f0(self.n2(x)), approximate="tanh"))

    class _HyD(nn.Module):
        def __init__(self, d=3072, nh=24, ffn=12288):
            super().__init__(); self.nh, self.hd = nh, d // nh
            self.in1, self.in2, self.tn1, self.tn2 = _RMSNorm(d), _RMSNorm(d), _RMSNorm(d), _RMSNorm(d)
            self.iqkv = nn.Linear(d, 3*d, bias=False); self.io = nn.Linear(d, d, bias=False)
            self.tqkv = nn.Linear(d, 3*d, bias=False); self.txt_out = nn.Linear(d, d, bias=False)
            self.if1, self.if2 = nn.Linear(d, ffn, bias=False), nn.Linear(ffn, d, bias=False)
            self.tf1, self.tf2 = nn.Linear(d, ffn, bias=False), nn.Linear(ffn, d, bias=False)
        def forward(self, img, txt, sp_ctx):
            B, Li, D = img.shape; Lt = txt.shape[1]
            iqkv = self.iqkv(self.in1(img)).view(B, Li, 3, self.nh, self.hd)
            tqkv = self.tqkv(self.tn1(txt)).view(B, Lt, 3, self.nh, self.hd)
            img = img + self.io(_u2d_sdpa(iqkv[:,:,0], iqkv[:,:,1], iqkv[:,:,2], sp_ctx).reshape(B, Li, D))
            txt = txt + self.txt_out(F.scaled_dot_product_attention(tqkv[:,:,0].transpose(1,2), tqkv[:,:,1].transpose(1,2), tqkv[:,:,2].transpose(1,2)).transpose(1,2).reshape(B, Lt, D))
            return img + self.if2(F.gelu(self.if1(self.in2(img)), approximate="tanh")), txt + self.tf2(F.gelu(self.tf1(self.tn2(txt)), approximate="tanh"))

    class _HyS(nn.Module):
        def __init__(self, d=3072, nh=24, ffn=12288):
            super().__init__(); self.nh, self.hd = nh, d // nh; self.n = _RMSNorm(d)
            self.qkv = nn.Linear(d, 3*d, bias=False); self.f1 = nn.Linear(d, ffn, bias=False); self.o = nn.Linear(d+ffn, d, bias=False)
        def forward(self, x, sp_ctx):
            B, S, D = x.shape; h = self.n(x); qkv = self.qkv(h).view(B, S, 3, self.nh, self.hd)
            ao = _u2d_sdpa(qkv[:,:,0], qkv[:,:,1], qkv[:,:,2], sp_ctx).reshape(B, S, D)
            return x + self.o(torch.cat([ao, F.gelu(self.f1(h), approximate="tanh")], dim=-1))


    def _sp_ctx(gpus, nh, my_r):
        gs = list(gpus); sp = len(gs); u = math.gcd(nh, sp); r = sp // u
        li = gs.index(my_r); ui, ri = li % u, li // u
        u_r = tuple(sorted(gs[ri*u:(ri+1)*u])); r_r = tuple(sorted(gs[ui::u]))
        return {
            "sp": sp, "u": u, "r": r,
            "u_pg": pg_cache.get(u_r) if u > 1 else None,
            "r_pg": pg_cache.get(r_r) if r > 1 else None,
            "ring_send": r_r[(r_r.index(my_r) + 1) % r] if r > 1 else -1,
            "ring_recv": r_r[(r_r.index(my_r) - 1) % r] if r > 1 else -1,
        }


    torch.manual_seed(2027)
    if world == 16:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'atc48'))
        import rtx5090_n16_atc48_step1_profile_costs as a48
        _VAE, _W22, _Cog, _HyD, _HyS = a48._VAE, a48._W22, a48._Cog, a48._HyD, a48._HyS
        _CommStats = a48._CommStats
    vae = _VAE().to(dev, dtype=torch.bfloat16).eval()
    for p in vae.parameters(): p.requires_grad_(False)

    def _fwd_ctx():
        return torch.autograd.graph.save_on_cpu(pin_memory=True) if save_on_cpu else contextlib.nullcontext()

    def _build(mk):
        torch.manual_seed(2027)
        if mk == "wan22_5b":
            ml = nn.ModuleList([_W22() for _ in range(30)]).to(dev, dtype=torch.bfloat16).train()
            def _run(B, pl, sc):
                tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
                ctx = torch.randn((B, 64, 3072), device=dev, dtype=torch.bfloat16)*0.02
                x = tk
                with _fwd_ctx():
                    for blk in ml: x = ckpt_fn(blk, x, ctx, sc, use_reentrant=False)
                x.float().pow(2).mean().backward()
            return ml, _run, 24, 30, 128
        if mk == "cogvideox_5b":
            ml = nn.ModuleList([_Cog() for _ in range(42)]).to(dev, dtype=torch.bfloat16).train()
            def _run(B, pl, sc):
                tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
                x = tk
                with _fwd_ctx():
                    for blk in ml: x = ckpt_fn(blk, x, sc, use_reentrant=False)
                x.float().pow(2).mean().backward()
            return ml, _run, 48, 42, 64
        hd = nn.ModuleList([_HyD() for _ in range(20)]).to(dev, dtype=torch.bfloat16).train()
        hs = nn.ModuleList([_HyS() for _ in range(40)]).to(dev, dtype=torch.bfloat16).train()
        ml = nn.ModuleList([hd, hs])
        def _run(B, pl, sc):
            tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
            t0_ = torch.randn((B, 64, 3072), device=dev, dtype=torch.bfloat16)*0.02
            img, tx = tk, t0_
            with _fwd_ctx():
                for blk in hd: img, tx = ckpt_fn(blk, img, tx, sc, use_reentrant=False)
                x = img
                for blk in hs: x = ckpt_fn(blk, x, sc, use_reentrant=False)
            x.float().pow(2).mean().backward()
        return ml, _run, 24, 60, 128

    def _build_wan21_1_3b():
        """Authentic upstream Arachne trained_models/wan == Wan2.1-T2V-1.3B: 30L, d=1536, nh=12, hd=128, ffn=8960."""
        torch.manual_seed(2027)
        ml = nn.ModuleList([_W22(1536, 12, 8960) for _ in range(30)]).to(dev, dtype=torch.bfloat16).train()
        def _run(B, pl, sc):
            tk = (torch.randn((B, pl, 1536), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
            ctx = torch.randn((B, 64, 1536), device=dev, dtype=torch.bfloat16)*0.02
            x = tk
            with _fwd_ctx():
                for blk in ml: x = ckpt_fn(blk, x, ctx, sc, use_reentrant=False)
            x.float().pow(2).mean().backward()
        return ml, _run, 12, 30, 128

    def _build_wan21():
        """Wan2.1-T2V-14B: 40L, d=5120, nh=40, hd=128, ffn=13824."""
        torch.manual_seed(2027)
        ml = nn.ModuleList([_W22(5120, 40, 13824) for _ in range(40)]).to(dev, dtype=torch.bfloat16).train()
        def _run(B, pl, sc):
            tk = (torch.randn((B, pl, 5120), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
            ctx = torch.randn((B, 64, 5120), device=dev, dtype=torch.bfloat16)*0.02
            x = tk
            with _fwd_ctx():
                for blk in ml: x = ckpt_fn(blk, x, ctx, sc, use_reentrant=False)
            x.float().pow(2).mean().backward()
        return ml, _run, 40, 40, 128

    builders = {
        "hunyuan_60l": lambda: _build("hunyuan_60l"),
        "wan21_1_3b": _build_wan21_1_3b,
        "wan21_14b": _build_wan21,
        "wan22_5b": lambda: _build("wan22_5b"),
        "cogvideox_5b": lambda: _build("cogvideox_5b"),
    }

    mod, run, heads, layers, dim = builders[model]()

    def execute_dit(batch, local_tokens, ranks, rank):
        ctx = _sp_ctx(ranks, heads, rank)
        if world == 16:
            _CommStats.reset()
        run(batch, local_tokens, ctx)
        return (_CommStats.a2a_ms + _CommStats.ring_ms) / 1000

    return vae, mod, execute_dit, (layers, heads, dim)

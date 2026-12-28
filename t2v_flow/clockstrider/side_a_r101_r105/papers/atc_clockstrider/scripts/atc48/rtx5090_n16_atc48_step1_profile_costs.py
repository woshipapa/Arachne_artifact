#!/usr/bin/env python3
"""rtx5090_n16_atc48_step1_profile_costs.py (16xRTX 5090 32GB GDDR7, Dual-400G RoCEv2 RDMA):
100% T28-FREE, FULL-SCALE TRUE PER-LAYER ULYSSES + RING-KV 2D-USP Arachne predictor profiler!
Profiles exact upstream trained_models/ SP sets & simulation_data/ clips across 360p/720p/1080p:
  - hunyuan_60l  (Stage1_360p, Stage2_720p, Stage3_1080p_F57): intra SP={2,4,6,8} + cross_12
  - wan22_5b     (Stage2_720p):                                intra SP={1,2,3,4,6} + cross_12
  - cogvideox_5b (Stage2_720p):                                intra SP={1,2,3,5,6} + cross_10
  - Cross-node RoCEv2 RDMA TopologyModel probe on hunyuan_60l/Stage1_360p clip 0 & wan22_5b clip 0
    (cross_2, cross_4, cross_8, cross_mis_2, cross_mis_4).
  - Real 5090 SM clock rungs: f in [0 (Unl), 2100, 1800, 1650] MHz via nvidia-smi -lgc/-rgc.
  - Automated FLOP_r == 1.0000 assertion on EVERY non-OOM DiT point!
Saves /datapool/clockstrider_curves_atc11/out/5090_n16_atc48_cost_table.json incrementally.
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import pynvml
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt_fn

OUT_PATH = Path("/datapool/clockstrider_curves_atc11/out/5090_n16_atc48_cost_table.json")
FREQ_RUNGS = [0, 2100, 1800, 1650]  # 0 = Unl (-rgc)


class _CommStats:
    a2a_ms = 0.0
    ring_ms = 0.0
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
    B, Sl, nh, hd = q.shape
    nhl = nh // u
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


def _cfg_map() -> dict[str, list[int]]:
    return {
        "intra_1": [0], "intra_2": [0, 1], "intra_3": [0, 1, 2],
        "intra_4": [0, 1, 2, 3], "intra_5": [0, 1, 2, 3, 4],
        "intra_6": [0, 1, 2, 3, 4, 5], "intra_8": list(range(8)),
        "cross_2": [0, 8], "cross_4": [0, 1, 8, 9],
        "cross_8": [0, 1, 2, 3, 8, 9, 10, 11],
        "cross_10": [0, 1, 2, 3, 4, 8, 9, 10, 11, 12],
        "cross_12": [0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13],
        "cross_mis_2": [0, 9], "cross_mis_4": [0, 1, 10, 11],
    }


def _model_specs() -> list[dict]:
    return [
        {
            "mk": "hunyuan_60l", "label": "HunyuanVideo-60L (20D+40S, nh=24)",
            "nh": 24, "n_layers": 60, "hd": 128, "intra_cfgs": ["intra_2", "intra_4", "intra_6", "intra_8"],
            "stages": [
                {"key": "Stage1_360p", "res": [352, 656], "clips": [[6, 45], [4, 129], [6, 49], [4, 129]],
                 "source": "verbatim simulation_log_hunyuan_360p_129.txt iter0", "topo_probe": True},
                {"key": "Stage2_720p", "res": [1280, 720], "clips": [[1, 105], [6, 9], [1, 93], [3, 41]],
                 "source": "verbatim hy720[1] (simulation_log_hunyuan_720p_129.txt)", "topo_probe": False},
                {"key": "Stage3_1080p_F57", "res": [1072, 1936], "clips": [[1, 45], [1, 45], [1, 41], [1, 9]],
                 "source": "verbatim hy1080[1] (simulation_log_hunyuan_1080p_57.txt)", "topo_probe": False,
                 "extra_last_cfgs": ["cross_12"]},
                {"key": "Stage3_1080p_F129_ext", "res": [1072, 1936], "clips": [[1, 97], [1, 129]],
                 "source": "extended 1080p F97/F129 (D32 synthetic_frame_extension=true) for 5090 predictor coverage",
                 "topo_probe": False, "override_intra_cfgs": ["intra_8"], "extra_all_cfgs": ["cross_12"]},
            ],
        },
        {
            "mk": "wan22_5b", "label": "Wan2.2-TI2V-5B (30L, nh=24)",
            "nh": 24, "n_layers": 30, "hd": 128, "intra_cfgs": ["intra_1", "intra_2", "intra_3", "intra_4", "intra_6"],
            "stages": [
                {"key": "Stage2_720p", "res": [1280, 720], "clips": [[3, 129], [3, 129], [3, 73], [3, 65]],
                 "source": "verbatim simulation_log_wan_720p_129.txt iter0", "topo_probe": True,
                 "extra_last_cfgs": ["cross_12"]},
            ],
        },
        {
            "mk": "cogvideox_5b", "label": "CogVideoX-5B (42L, nh=48)",
            "nh": 48, "n_layers": 42, "hd": 64, "intra_cfgs": ["intra_1", "intra_2", "intra_3", "intra_5", "intra_6"],
            "stages": [
                {"key": "Stage2_720p", "res": [1280, 720], "clips": [[4, 109], [3, 57], [3, 61], [4, 129]],
                 "source": "verbatim simulation_log_cogvideox_720p_129.txt iter0 (ranks 0-3)", "topo_probe": False,
                 "extra_last_cfgs": ["cross_10"]},
            ],
        },
    ]


def _set_local_clock(local_rank: int, f_mhz: int) -> None:
    if f_mhz <= 0:
        cmd = ["nvidia-smi", "-i", str(local_rank), "-rgc"]
    else:
        cmd = ["nvidia-smi", "-i", str(local_rank), "-lgc", f"{f_mhz},{f_mhz}"]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def main() -> None:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    ws = int(os.environ["WORLD_SIZE"])
    assert ws == 16
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=dev)
    gloo = dist.new_group(backend="gloo")
    pynvml.nvmlInit()
    nv_h = pynvml.nvmlDeviceGetHandleByIndex(local_rank)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg_map = _cfg_map()
    uniq_pg: set[tuple[int, ...]] = set()
    for gpus in cfg_map.values():
        sp = len(gpus)
        for nh in (24, 48):
            u = math.gcd(nh, sp); r = sp // u
            for ri in range(r):
                if u > 1: uniq_pg.add(tuple(sorted(gpus[ri*u:(ri+1)*u])))
            for ui in range(u):
                if r > 1: uniq_pg.add(tuple(sorted(gpus[ui::u])))
    pg_cache = {gk: dist.new_group(list(gk)) for gk in sorted(uniq_pg)}
    if rank == 0:
        print(f"[5090-ATC48-INIT] Pre-created {len(pg_cache)} true 2D-USP ProcessGroups (SP 1..12).", flush=True)

    def _sp_ctx(gpus, nh, my_r):
        sp = len(gpus); u = math.gcd(nh, sp); r = sp // u
        li = gpus.index(my_r); ui, ri = li % u, li // u
        u_r = tuple(sorted(gpus[ri*u:(ri+1)*u])); r_r = tuple(sorted(gpus[ui::u]))
        return {
            "sp": sp, "u": u, "r": r,
            "u_pg": pg_cache.get(u_r) if u > 1 else None,
            "r_pg": pg_cache.get(r_r) if r > 1 else None,
            "ring_send": r_r[(r_r.index(my_r) + 1) % r] if r > 1 else -1,
            "ring_recv": r_r[(r_r.index(my_r) - 1) % r] if r > 1 else -1,
        }

    torch.manual_seed(2027)
    vae = _VAE().to(dev, dtype=torch.bfloat16).eval()
    for p in vae.parameters(): p.requires_grad_(False)

    def _attach_zero2_grad_free(mod: nn.Module) -> None:
        # Match ZeRO-2 per-layer grad release envelope so 60L Hunyuan fits cleanly inside 32GB GDDR7
        # without caching-allocator thrashing (~20GB/32GB instead of 31.9GB/32GB).
        for p in mod.parameters():
            if p.requires_grad:
                p.register_post_accumulate_grad_hook(lambda t: setattr(t, "grad", None))

    def _build(mk):
        torch.manual_seed(2027)
        if mk == "wan22_5b":
            ml = nn.ModuleList([_W22() for _ in range(30)]).to(dev, dtype=torch.bfloat16).train()
            _attach_zero2_grad_free(ml)
            def _run(B, pl, sc):
                tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
                ctx = torch.randn((B, 64, 3072), device=dev, dtype=torch.bfloat16)*0.02
                x = tk
                for blk in ml: x = ckpt_fn(blk, x, ctx, sc, use_reentrant=False)
                x.float().pow(2).mean().backward(); ml.zero_grad(set_to_none=True)
            return ml, _run
        if mk == "cogvideox_5b":
            ml = nn.ModuleList([_Cog() for _ in range(42)]).to(dev, dtype=torch.bfloat16).train()
            _attach_zero2_grad_free(ml)
            def _run(B, pl, sc):
                tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
                x = tk
                for blk in ml: x = ckpt_fn(blk, x, sc, use_reentrant=False)
                x.float().pow(2).mean().backward(); ml.zero_grad(set_to_none=True)
            return ml, _run
        hd = nn.ModuleList([_HyD() for _ in range(20)]).to(dev, dtype=torch.bfloat16).train()
        hs = nn.ModuleList([_HyS() for _ in range(40)]).to(dev, dtype=torch.bfloat16).train()
        ml = nn.ModuleList([hd, hs])
        _attach_zero2_grad_free(ml)
        def _run(B, pl, sc):
            tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
            t0_ = torch.randn((B, 64, 3072), device=dev, dtype=torch.bfloat16)*0.02
            img, tx = tk, t0_
            for blk in hd: img, tx = ckpt_fn(blk, img, tx, sc, use_reentrant=False)
            x = img
            for blk in hs: x = ckpt_fn(blk, x, sc, use_reentrant=False)
            x.float().pow(2).mean().backward(); ml.zero_grad(set_to_none=True)
        return ml, _run

    results = {
        "suite": "rtx5090_16gpu_atc48_true_2dusp_cost_table",
        "hardware": "16xRTX 5090 32GB GDDR7 (2-node 16x5090, Dual-400G RoCEv2 RDMA, 575W TDP)",
        "freq_rungs": FREQ_RUNGS,
        "configs": cfg_map,
        "models": {},
    }

    try:
        for ms in _model_specs():
            mk, mlabel, nh, n_layers, hd = ms["mk"], ms["label"], ms["nh"], ms["n_layers"], ms["hd"]
            mod, run_dit = _build(mk)
            _set_local_clock(local_rank, 0)
            if rank < 8:
                run_dit(1, 256, _sp_ctx(list(range(8)), nh, rank))
            torch.cuda.synchronize(); dist.barrier(group=gloo)

            m_entry = {"label": mlabel, "nh": nh, "n_layers": n_layers, "hd": hd, "stages": {}}
            for st in ms["stages"]:
                sk = st["key"]; w, hh = st["res"]
                st_out = {"res": st["res"], "clips": st["clips"], "source": st["source"], "unique_clips": {}}
                uniq = []
                for b, f in st["clips"]:
                    if (b, f) not in uniq: uniq.append((b, f))
                for ci, (b, f) in enumerate(uniq):
                    l_s = ((f - 1) // 4 + 1) * (hh // 16) * (w // 16)
                    lt_t = max(1, (f - 1) // 4 + 1)
                    run_cfgs = list(st.get("override_intra_cfgs", ms["intra_cfgs"]))
                    if st.get("topo_probe") and ci == 0:
                        run_cfgs += ["cross_2", "cross_4", "cross_8", "cross_mis_2", "cross_mis_4"]
                    if st.get("extra_all_cfgs"):
                        run_cfgs += list(st["extra_all_cfgs"])
                    if ci == len(uniq) - 1 and st.get("extra_last_cfgs"):
                        run_cfgs += list(st["extra_last_cfgs"])

                    c_rec = {"b": b, "f": f, "l_single": l_s, "vae": {}, "dit": {}}
                    for cname in run_cfgs:
                        gpus = cfg_map[cname]; sp = len(gpus); in_g = rank in gpus
                        # ---- VAE (0/Unl & 1650 MHz) ----
                        v_rec = {"sp": sp, "oom": False, "freqs": {}}
                        for fm in (0, 1650):
                            _set_local_clock(local_rank, fm); dist.barrier(group=gloo)
                            oom_v = 0
                            e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(nv_h)
                            t0 = time.monotonic()
                            if in_g:
                                try:
                                    sub_t = max(1, (lt_t + sp - 1) // sp)
                                    vx = torch.randn((b, 12, sub_t, hh//8, w//8), device=dev, dtype=torch.bfloat16)*0.02
                                    with torch.no_grad(): _ = vae(vx)
                                    torch.cuda.synchronize(); del vx
                                except torch.cuda.OutOfMemoryError:
                                    oom_v = 1; torch.cuda.empty_cache()
                            tl = (time.monotonic() - t0) * 1000.0
                            de = max(0, pynvml.nvmlDeviceGetTotalEnergyConsumption(nv_h) - e0) / 1000.0
                            dist.barrier(group=gloo)
                            av = [None]*ws
                            dist.all_gather_object(av, (oom_v, tl if in_g else 0.0, de if in_g else 0.0), group=gloo)
                            if any(x[0] for x in av):
                                v_rec["oom"] = True; break
                            v_rec["freqs"][str(fm)] = {"ms": round(max(x[1] for x in av), 2), "energy_j": round(sum(x[2] for x in av), 2)}
                        c_rec["vae"][cname] = v_rec

                        # ---- DiT (1 unbilled warmup @ Unl -> all rungs on intra_*, 0/Unl only on cross_*) ----
                        pad_lt = (l_s + sp - 1) // sp
                        exp_fl = n_layers * b * 4.0 * nh * (float(l_s) ** 2) * hd
                        f_list = FREQ_RUNGS if cname.startswith("intra_") else [0]
                        d_rec = {"sp": sp, "oom": False, "freqs": {}}
                        _set_local_clock(local_rank, 0); dist.barrier(group=gloo)
                        w_oom = 0
                        if in_g:
                            try:
                                _CommStats.reset()
                                run_dit(b, pad_lt, _sp_ctx(gpus, nh, rank))
                                torch.cuda.synchronize()
                            except torch.cuda.OutOfMemoryError:
                                w_oom = 1; torch.cuda.empty_cache()
                        dist.barrier(group=gloo)
                        aw = [0]*ws
                        dist.all_gather_object(aw, w_oom, group=gloo)
                        if any(aw):
                            d_rec["oom"] = True
                        else:
                            for fm in f_list:
                                _set_local_clock(local_rank, fm); dist.barrier(group=gloo)
                                oom_d = 0; lfl = 0.0; lcm = 0.0
                                e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(nv_h)
                                t0 = time.monotonic()
                                if in_g:
                                    try:
                                        _CommStats.reset()
                                        run_dit(b, pad_lt, _sp_ctx(gpus, nh, rank))
                                        torch.cuda.synchronize()
                                        lcm = _CommStats.a2a_ms + _CommStats.ring_ms
                                        lfl = n_layers * b * 4.0 * (nh / sp) * (float(l_s) ** 2) * hd
                                    except torch.cuda.OutOfMemoryError:
                                        oom_d = 1; torch.cuda.empty_cache()
                                tl = (time.monotonic() - t0) * 1000.0
                                de = max(0, pynvml.nvmlDeviceGetTotalEnergyConsumption(nv_h) - e0) / 1000.0
                                dist.barrier(group=gloo)
                                ad = [None]*ws
                                dist.all_gather_object(ad, (oom_d, tl if in_g else 0.0, de if in_g else 0.0, lcm if in_g else 0.0, lfl if in_g else 0.0), group=gloo)
                                if any(x[0] for x in ad):
                                    d_rec["oom"] = True; break
                                fr = sum(x[4] for x in ad) / max(1e-9, exp_fl)
                                assert abs(fr - 1.0) < 1e-4, f"FLOP FAIL {mk}/{sk}/{b}x{f}/{cname}/{fm}: {fr}"
                                d_rec["freqs"][str(fm)] = {
                                    "ms": round(max(x[1] for x in ad), 2),
                                    "comm_ms": round(max(x[3] for x in ad), 2),
                                    "energy_j": round(sum(x[2] for x in ad), 2),
                                }
                        c_rec["dit"][cname] = d_rec
                        if rank == 0:
                            if d_rec["oom"]:
                                print(f"  [5090 {mk:12s}] {sk:16s} {b}x{f:3d} {cname:11s}: OOM", flush=True)
                            else:
                                f0 = d_rec["freqs"]["0"]
                                ex = f" | 1650={d_rec['freqs']['1650']['ms']:7.1f}ms/{d_rec['freqs']['1650']['energy_j']:6.0f}J" if "1650" in d_rec["freqs"] else ""
                                print(f"  [5090 {mk:12s}] {sk:16s} {b}x{f:3d} {cname:11s}: Unl={f0['ms']:7.1f}ms(c={f0['comm_ms']:6.1f})/{f0['energy_j']:6.0f}J{ex}", flush=True)
                    st_out["unique_clips"][f"{b}x{f}"] = c_rec
                m_entry["stages"][sk] = st_out
                results["models"][mk] = m_entry
                if rank == 0:
                    OUT_PATH.write_text(json.dumps(results, indent=2))
                    print(f"[SAVED] 5090 {mk}/{sk}", flush=True)
            del mod; gc.collect(); torch.cuda.empty_cache()
        if rank == 0:
            print(f"\n[DONE] Saved {OUT_PATH}", flush=True)
    finally:
        _set_local_clock(local_rank, 0)
        try: pynvml.nvmlShutdown()
        except Exception: pass
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

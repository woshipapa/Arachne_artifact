"""Opt-in FlexSP GPU operations. Keep the v1 synchronized meter out of v2.

The Ulysses layout and DP payload follow flexsp_real_common verbatim. Pass the
rank recorder explicitly through the checkpoint and autograd paths, without
replacing any globals used by the original workers.
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from flexsp_real_common import (LLM_SPECS, TrueUlyssesGQABlock as BaseBlock,
                                _NvmlSampler, assert_t29_conservation)


class _DiffUlyssesA2A(torch.autograd.Function):
    @staticmethod
    def exchange(x, pg, timer):
        if pg is None or dist.get_world_size(pg) <= 1:
            return x
        src = x.contiguous()
        out = torch.empty_like(src)
        timer.mark('a2a_wait_ms')
        dist.all_to_all_single(out, src, group=pg)
        timer.mark('active_ms')
        return out

    @staticmethod
    def forward(ctx, x, pg, timer):
        ctx.pg, ctx.timer = pg, timer
        return _DiffUlyssesA2A.exchange(x, pg, timer)

    @staticmethod
    def backward(ctx, go):
        return _DiffUlyssesA2A.exchange(go, ctx.pg, ctx.timer), None, None


def _ulysses_gqa_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sp_pg,
    sp_size: int,
    nh: int,
    nkv: int,
    hd: int,
    timer,
) -> torch.Tensor:
    """True per-layer Ulysses SP causal GQA attention.
    q: [B, S_local, nh, hd]
    k, v: [B, S_local, nkv, hd]
    Returns: [B, S_local, nh, hd]
    """
    B, Sl, _, _ = q.shape
    if sp_size <= 1 or sp_pg is None:
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            is_causal=True, enable_gqa=(nh != nkv),
        ).transpose(1, 2).contiguous()

    assert nh % sp_size == 0, f"nh={nh} must be divisible by sp={sp_size}"
    nh_loc = nh // sp_size
    if nkv >= sp_size and nkv % sp_size == 0:
        nkv_send = nkv
        k_in, v_in = k, v
    else:
        # Standard Ulysses GQA head replication across ranks when sp > nkv
        rep = sp_size // math.gcd(nkv, sp_size)
        k_in = k.repeat_interleave(rep, dim=2)
        v_in = v.repeat_interleave(rep, dim=2)
        nkv_send = k_in.shape[2]
    nkv_loc = nkv_send // sp_size

    # 1st Ulysses A2A (forward): Q [B, Sl, sp*nh_loc, hd] -> [sp, B, nh_loc, Sl, hd] -> [B, nh_loc, sp*Sl, hd]
    q_s = q.view(B, Sl, sp_size, nh_loc, hd).permute(2, 0, 3, 1, 4).contiguous()
    q_u = _DiffUlyssesA2A.apply(q_s, sp_pg, timer).permute(1, 2, 0, 3, 4).reshape(B, nh_loc, sp_size * Sl, hd)

    kv_s = torch.stack([k_in, v_in], dim=0).view(2, B, Sl, sp_size, nkv_loc, hd).permute(3, 0, 1, 4, 2, 5).contiguous()
    kv_u = _DiffUlyssesA2A.apply(kv_s, sp_pg, timer).permute(1, 2, 3, 0, 4, 5).reshape(2, B, nkv_loc, sp_size * Sl, hd)

    o_u = F.scaled_dot_product_attention(
        q_u, kv_u[0], kv_u[1], is_causal=True, enable_gqa=(nh_loc != nkv_loc),
    )

    # 2nd Ulysses A2A (forward): O [B, nh_loc, sp*Sl, hd] -> [sp, B, Sl, nh_loc, hd] -> [B, Sl, sp*nh_loc, hd]
    o_s = o_u.view(B, nh_loc, sp_size, Sl, hd).permute(2, 0, 3, 1, 4).contiguous()
    return _DiffUlyssesA2A.apply(o_s, sp_pg, timer).permute(1, 2, 0, 3, 4).reshape(B, Sl, nh, hd)


class TrueUlyssesGQABlock(BaseBlock):
    def __init__(self, d, inter, nh, nkv, timer):
        super().__init__(d, inter, nh, nkv)
        self.timer = timer

    def forward(self, x: torch.Tensor, sp_pg, sp_size: int) -> torch.Tensor:
        b, s, _ = x.shape
        qkv = self.qkv(self.n1(x))
        qd, kvd = self.nh * self.hd, self.nkv * self.hd
        q = qkv[..., :qd].view(b, s, self.nh, self.hd)
        k = qkv[..., qd:qd + kvd].view(b, s, self.nkv, self.hd)
        v = qkv[..., qd + kvd:].view(b, s, self.nkv, self.hd)
        a = _ulysses_gqa_sdpa(q, k, v, sp_pg, sp_size, self.nh, self.nkv, self.hd, self.timer)
        x = x + self.o(a.reshape(b, s, self.d))
        g, u = self.gu(self.n2(x)).chunk(2, dim=-1)
        return x + self.dn(F.silu(g) * u)


@torch.no_grad()
def sync_dp_grad_payload(layers: nn.Module, dp_pg, timer) -> None:
    """SUM every BF16 parameter gradient across DP leaders before the optimizer step.

    Each contiguous parameter gradient is a bucket, so the full model is reduced
    without allocating another model-sized flat buffer. Missing gradients contribute
    zeros, keeping the collective sequence identical even for an empty local batch.
    CUDA Events measure each AllReduce separately, excluding any packing/allocation.
    """
    if dp_pg is None or dist.get_world_size(dp_pg) <= 1:
        return
    for param in layers.parameters():
        if not param.requires_grad:
            continue
        if param.grad is None:
            param.grad = torch.zeros_like(param, memory_format=torch.contiguous_format)
        grad = param.grad.contiguous()
        assert grad.is_cuda and grad.dtype == torch.bfloat16, "DP gradients must be CUDA BF16"
        param.grad = grad
        timer.mark('dp_ar_wait_ms')
        dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=dp_pg)
        timer.mark('active_ms')

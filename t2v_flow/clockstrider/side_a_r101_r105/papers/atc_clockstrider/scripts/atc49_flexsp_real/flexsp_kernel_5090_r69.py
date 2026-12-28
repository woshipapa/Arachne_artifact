"""One BF16 Ulysses kernel for R69 profiling, warmup, priming and replay."""

from __future__ import annotations

import hashlib
import os
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import flexsp_d49_bubble_timers as d49

WORLD = 16
RUNGS = (0, 2400, 2100, 1800, 1650)
ANCHORS = (1024, 4096, 16384, 32768)
HELD = (512, 2048, 8192)
LENGTHS = {"sparse-anchors": ANCHORS, "full": tuple(sorted(ANCHORS + HELD))}
EXECUTION_KERNEL_TAG = "save_on_cpu_split_attn_mlp_ckpt_d2h_h2d"
HERE = Path(__file__).resolve().parent
ROOT = Path("/datapool/clockstrider_curves_atc11/out")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def kernel_identity():
    # Bind the implementation as well as the human-readable protocol name.
    sources = (
        Path(__file__).name,
        "flexsp_real_common.py",
        "flexsp_real_common_v2.py",
        "flexsp_d49_bubble_timers.py",
    )
    return dict(
        execution_kernel_tag=EXECUTION_KERNEL_TAG,
        kernel_sha256={name: sha((HERE / name).read_bytes()) for name in sources},
    )


@contextmanager
def runtime(directory, prefix):
    require(
        directory
        and directory.resolve() == HERE
        and HERE.parent == ROOT
        and HERE.name.startswith("r69-" + prefix + "-"),
        "requires a fresh staged R69 job",
    )
    rank, local, world, count = (
        int(os.environ[k]) for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
    )
    require(
        world == WORLD and 0 <= rank < WORLD and local == rank % 8 and count == 8, "two 8-GPU nodes required"
    )
    import torch
    import torch.distributed as dist
    import pynvml as nv
    from torch.utils.checkpoint import checkpoint
    import flexsp_real_common_v2 as fc

    require(torch.cuda.device_count() == 8, "expected eight visible boards")
    dev = torch.device(f"cuda:{local}")
    torch.cuda.set_device(dev)
    dist.init_process_group(backend="nccl", device_id=dev)
    try:
        nv.nvmlInit()
        try:
            handle = nv.nvmlDeviceGetHandleByIndex(local)
            uuid = nv.nvmlDeviceGetUUID(handle)
            if isinstance(uuid, bytes):
                uuid = uuid.decode()
            props = torch.cuda.get_device_properties(local)
            require(
                "5090" in props.name and str(props.uuid).removeprefix("GPU-") == uuid.removeprefix("GPU-"),
                "CUDA/NVML device mismatch",
            )
            gloo = dist.new_group(backend="gloo")
            ids = [None] * WORLD
            dist.all_gather_object(ids, uuid, group=gloo)
            require(len(set(ids)) == WORLD, "duplicate GPU assignment")
            yield SimpleNamespace(
                torch=torch,
                dist=dist,
                nv=nv,
                fc=fc,
                checkpoint=checkpoint,
                device=dev,
                rank=rank,
                local=local,
                handle=handle,
                gloo=gloo,
            )
        finally:
            nv.nvmlShutdown()
    finally:
        dist.destroy_process_group()


class Kernel:
    def __init__(self, rt, depth, dim, inter, nh, nkv):
        self.rt, self.depth, self.dim = rt, depth, dim
        torch = rt.torch
        self.timer = d49.RankTimer(torch.cuda.Event)
        torch.manual_seed(2027)
        self.layers = (
            torch.nn.ModuleList(
                [rt.fc.TrueUlyssesGQABlock(dim, inter, nh, nkv, self.timer) for _ in range(depth)]
            )
            .to(rt.device, torch.bfloat16)
            .train()
        )
        self.opt = torch.optim.SGD(self.layers.parameters(), lr=1e-6)
        self.params = sum(p.requires_grad for p in self.layers.parameters())

    def attention(self, block, x, pg, sp):
        b, s, _ = x.shape
        qkv = block.qkv(block.n1(x))
        qd, kd = block.nh * block.hd, block.nkv * block.hd
        q = qkv[..., :qd].view(b, s, block.nh, block.hd)
        k = qkv[..., qd : qd + kd].view(b, s, block.nkv, block.hd)
        v = qkv[..., qd + kd :].view(b, s, block.nkv, block.hd)
        a = self.rt.fc._ulysses_gqa_sdpa(q, k, v, pg, sp, block.nh, block.nkv, block.hd, self.timer)
        return x + block.o(a.reshape(b, s, block.d))

    def mlp(self, block, x):
        g, u = block.gu(block.n2(x)).chunk(2, dim=-1)
        return x + block.dn(self.rt.torch.nn.functional.silu(g) * u)

    def sequence(self, layers, length, sp, sp_pg):
        # R59's v2 execute() including the local-token (not global-token) threshold.
        torch, checkpoint = self.rt.torch, self.rt.checkpoint
        self.timer.mark("active_ms")
        size = length // sp
        y = (
            torch.randn((1, size, self.dim), device=self.rt.device, dtype=torch.bfloat16) * 0.02
        ).requires_grad_(True)
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            for block in layers:
                y = checkpoint(self.attention, block, y, sp_pg, sp, use_reentrant=False)
                if size > 8192:
                    y = torch.cat(
                        [checkpoint(self.mlp, block, c, use_reentrant=False) for c in y.chunk(2, dim=1)],
                        dim=1,
                    )
                else:
                    y = checkpoint(self.mlp, block, y, use_reentrant=False)
        y.float().square().mean().backward()
        del y
        self.timer.mark("dag_handoff_ms")
        if size >= 8192:
            torch.cuda.empty_cache()

    def prime(self, sp, length, pg):
        require(not self.timer.enabled, "priming inside D49")
        self.opt.zero_grad(set_to_none=True)
        self.sequence([self.layers[0]], length, sp, pg)
        self.opt.zero_grad(set_to_none=True)

    def step(self, seqs, sp, sp_pg, dp_pg=None):
        self.opt.zero_grad(set_to_none=True)
        for length in seqs:
            self.sequence(self.layers, length, sp, sp_pg)
        self.timer.mark("active_ms")
        self.rt.fc.sync_dp_grad_payload(self.layers, dp_pg, self.timer)
        self.opt.step()
        self.timer.mark("dag_handoff_ms")
        self.opt.zero_grad(set_to_none=True)
        self.rt.torch.cuda.empty_cache()
        self.rt.torch.cuda.synchronize()

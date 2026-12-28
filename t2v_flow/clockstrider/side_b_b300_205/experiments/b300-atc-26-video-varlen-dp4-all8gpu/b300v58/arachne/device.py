"""Use pinned D46 models and R102 adapter functions without importing unavailable H100 CLIs."""

import ast
from contextlib import nullcontext
from datetime import timedelta
import inspect
import math
import os
import sys
from types import SimpleNamespace

from protocol import MODELS, WORLD, PINS, require, digest, phase_key


def adapter(root):
    for rel, pin in PINS.items():
        require(digest(root / rel) == pin, "reference changed: " + rel)
    sys.path[:0] = [str(root / "atc47"), str(root / "common")]
    path = root / "atc47/exec_arachne_upstream_flow_r102.py"
    # R102 detaches after projection. Move that boundary to the delivered BF16
    # leaf so the loss differentiates through both adaptation operations.
    text = path.read_text()
    old = "F.linear(local, projection).detach().requires_grad_(True)"
    require(text.count(old) == 1, "unexpected projection")
    source = ast.parse(text.replace(old, "F.linear(local, projection)"))
    wanted = {"_layout", "encoder_shape", "_check_latents", "latent_tokens", "_dit"}
    source.body = [
        n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in wanted
    ]
    ns = dict(math=math, d=SimpleNamespace(require=require), nullcontext=nullcontext)
    exec(compile(source, str(path), "exec"), ns)
    return SimpleNamespace(**{k: ns[k] for k in wanted})


def init():
    import pynvml as nv
    import torch
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    dev = torch.device("cuda", rank)
    torch.cuda.set_device(dev)
    torch.set_num_threads(1)
    dist.init_process_group("gloo", timeout=timedelta(minutes=12))
    require(
        dist.get_world_size() == WORLD and dist.get_rank() == rank,
        "single 8-GPU node required",
    )
    nv.nvmlInit()
    handle = nv.nvmlDeviceGetHandleByIndex(rank)
    require("B300" in str(nv.nvmlDeviceGetName(handle)), "wrong GPU")
    return torch, dist, nv, handle, dev, rank


def groups_for(dist, torch, dev, gangs):
    groups = {}
    for ranks in sorted(set(map(tuple, gangs))):
        require(sorted(set(ranks)) == list(ranks), "noncanonical ranks")
        require(len(ranks) >= 1, "empty gang")
        pg = dist.new_group(list(ranks), backend="nccl", timeout=timedelta(minutes=10))
        if dev.index in ranks:
            groups[ranks] = pg
            x = torch.ones(len(ranks), device=dev, dtype=torch.bfloat16)
            dist.all_to_all_single(torch.empty_like(x), x, group=pg)
            dist.all_gather_into_tensor(torch.empty_like(x), x[:1], group=pg)
            dist.broadcast(x, src=ranks[0], group=pg)
            torch.cuda.synchronize()
    dist.barrier()
    return groups


def deferred_builder(root):
    """Defer the two Ulysses per-call syncs until the existing phase fence.
    Pinned, checked substitutions affect instrumentation only.
    """
    path = root / "atc47/arachne_d46_models.py"
    require(digest(path) == PINS["atc47/arachne_d46_models.py"], "model drift")
    source = path.read_text()
    old = (
        "torch.cuda.current_stream().synchronize()\n"
        "            _CommStats.a2a_ms += float(e0.elapsed_time(e1))"
    )
    require(source.count(old) == 2, "unexpected Ulysses implementation")
    source = source.replace(old, "_CommStats.pending.append((e0,e1))")
    ns = {"__file__": str(path)}
    exec(compile(source, str(path), "exec"), ns)
    return ns["build"]


class Blocks:
    def __init__(self, root, torch, dev, groups, model):
        self.api = adapter(root)
        build = deferred_builder(root)
        self.t, self.dev, self.groups, self.model = torch, dev, groups, model
        # Generate the full seeded D46 network on-device without staging 8 FP32 host copies.
        with torch.device(dev):
            vae, mod, driver, geometry = build(model, WORLD, dev, groups, False)
        self.vae, self.mod = vae, mod
        require(geometry == MODELS[model], "bad model")
        _, self.heads, dim = geometry
        helpers = inspect.getclosurevars(driver).nonlocals
        self.context, self.comm = helpers["_sp_ctx"], helpers["_CommStats"]
        self.proj = torch.randn(
            (self.heads * dim, 48),
            device=dev,
            dtype=torch.bfloat16,
            generator=torch.Generator(device=dev).manual_seed(2027),
        ) / math.sqrt(48)
        self.params = list(mod.parameters())
        self.buffers = [torch.empty_like(p) for p in self.params]
        self.reset()
        torch.cuda.synchronize()

    def comm_ms(self):
        require(not self.comm.ring_ms, "Ring observed")
        ms = math.fsum(a.elapsed_time(b) for a, b in self.comm.pending)
        self.pair_events = len(self.comm.pending)
        self.comm.pending.clear()
        return ms

    def reset(self, reset_comm=True):
        self.seen = [False] * len(self.params)
        if reset_comm:
            self.comm.reset()
            self.comm.pending = []
        self.mod.zero_grad(set_to_none=True)

    def encode(self, task, seed):
        t = self.t
        _, b, f, h, w, sp = phase_key(task)
        gen = t.Generator(device=self.dev).manual_seed(
            seed + task["gpus"].index(self.dev.index)
        )
        with t.no_grad():
            x = (
                t.randn(
                    (b, 12, math.ceil(f / 4 / sp), h // 8, w // 8),
                    device=self.dev,
                    dtype=t.bfloat16,
                    generator=gen,
                )
                * 0.02
            )
            return self.vae(x)

    def gather(self, task, x):
        ranks = tuple(task["gpus"])
        if len(ranks) == 1:
            return x
        shard = x.movedim(2, 0).contiguous()
        merged = shard.new_empty((len(ranks) * shard.size(0), *shard.shape[1:]))
        self.t.distributed.all_gather_into_tensor(
            merged, shard, group=self.groups[ranks]
        )
        return merged.movedim(0, 2).contiguous()

    def dit(self, task, latent, seed):
        t = self.t
        ranks, rank = task["gpus"], self.dev.index
        ctx = self.context(ranks, self.heads, rank)
        if len(ranks) == 1:
            ctx["u_pg"] = self.groups[tuple(ranks)]
        require(
            ctx["u"] == len(ranks) and ctx["r"] == 1 and ctx["u_pg"] is not None,
            "impure SP",
        )
        delivered = latent.detach().requires_grad_(True)
        tokens = self.api.latent_tokens(delivered, task, rank, self.proj)
        _, b, f, h, w, sp = phase_key(task)
        n = ((f + 3) // 4) * (h // 16) * (w // 16)
        require(
            tuple(tokens.shape) == (b, math.ceil(n / sp), self.proj.size(0)),
            "B or sequence changed",
        )
        self.executed = dict(
            token_shape=list(tokens.shape),
            real_tokens=n,
            padded_tokens=sp * tokens.size(1),
            u=ctx["u"],
            r=ctx["r"],
        )
        t.cuda.manual_seed(seed)
        self.api._dit(self.model, self.mod, tokens, ctx, False)
        # Last dual-block text-only branch can legitimately have no gradient.
        ngrad = 0
        with t.no_grad():
            for i, (p, buf) in enumerate(zip(self.params, self.buffers, strict=True)):
                if p.grad is not None:
                    if self.seen[i]:
                        buf.add_(p.grad)
                    else:
                        buf.copy_(p.grad)
                        self.seen[i] = True
                    ngrad += p.numel()
                    p.grad = None
        grad = delivered.grad
        require(
            ngrad > 0
            and grad is not None
            and grad.shape == latent.shape
            and grad.dtype == t.bfloat16,
            "missing handoff gradient",
        )
        self.grad_l2 = t.linalg.vector_norm(grad.float())
        return ngrad

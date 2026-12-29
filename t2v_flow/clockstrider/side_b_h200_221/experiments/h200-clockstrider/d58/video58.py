"""D46/R102 Hopper service measurement for the H200 sparse grids and replay."""

import ast
from contextlib import nullcontext
import math
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from io58 import touch
from matched import build_device
from pilot import point, record
from register import VIDEO, pure, FRAMES, write
from video_inputs import task, tokens
from fabric import staged


def upstream():
    # Load only dependency-free definitions. The referenced worker imports
    # private r75/r9 modules at file scope. Keep pinned bytes in the capsule.
    p = Path(__file__).with_name("exec_arachne_upstream_flow_r102.py")
    names = {"_layout", "encoder_shape", "latent_tokens", "_dit"}
    tree = ast.parse(p.read_bytes())
    tree.body = [
        x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in names
    ]
    assert names == {x.name for x in tree.body}
    env = dict(math=math, nullcontext=nullcontext)
    exec(compile(tree, str(p), "exec"), env)
    return SimpleNamespace(**{k: env[k] for k in names})


class Video:
    def __init__(self, plan, rank, device, groups):
        self.plan = plan
        self.model = plan["model"]
        self.rank = rank
        self.dev = device
        self.groups = groups
        self.ref = upstream()
        self.offload = plan["acts"] == "save_on_cpu"
        assert self.offload or plan["acts"] == "resident"
        self.vae, self.mod, helpers = build_device(
            self.model, device, groups, self.offload, count="unified" in plan
        )
        self.grads = None
        if "unified" in plan:
            from unified221.gradient import HostGrads

            self.grads = HostGrads(self.mod)
            self.traffic = helpers["traffic"]
            self.micro_log = []
        self.comm = helpers["_CommStats"]
        self.context = helpers["_sp_ctx"]
        self.depth, self.heads, dim = VIDEO[self.model]
        assert plan["geometry"] == list(VIDEO[self.model])
        gen = torch.Generator(device=device).manual_seed(2027)
        self.projection = torch.randn(
            (self.heads * dim, 48), device=device, dtype=torch.bfloat16, generator=gen
        ) / math.sqrt(48)
        self.temporal = 0
        self.pilot_mid = None
        self.visits = [0] * self.depth
        blocks = (
            list(self.mod)
            if self.model != "hunyuan_60l"
            else list(self.mod[0]) + list(self.mod[1])
        )
        assert len(blocks) == self.depth
        for i, block in enumerate(blocks):

            def count(m, inp, i=i):
                self.visits[i] += 1

            block.register_forward_pre_hook(count)

        def mark_mid(m, inp, output):
            if self.pilot_mid is not None:
                self.pilot_mid.record()
                self.pilot_mid = None

        blocks[-1].register_forward_hook(mark_mid)

        def dt(m, inp):
            self.temporal += 1

        self.vae.dt.register_forward_pre_hook(dt)

    def clear(self):
        if self.grads is not None:
            self.grads.start()
            self.micro_log.clear()
        self.mod.zero_grad(set_to_none=True)
        self.comm.reset()

    def encode(self, work, seed):
        b, f, h, w = self.ref._layout(work)
        ranks = work["gpus"]
        t = math.ceil(f / len(ranks))
        pure(self.model, len(ranks), self.plan["world"])
        start = self.temporal
        gen = torch.Generator(device=self.dev).manual_seed(
            seed + ranks.index(self.rank)
        )
        with torch.no_grad():
            x = (
                torch.randn(
                    (b, 12, t, h // 8, w // 8),
                    device=self.dev,
                    dtype=torch.bfloat16,
                    generator=gen,
                )
                * 0.02
            )
            out = self.vae(x)
        assert self.temporal - start == int(t >= 3)
        return out

    def reconstruct(self, work, shard):
        ranks = work["gpus"]
        if len(ranks) > 1:
            pg = self.groups[tuple(ranks)]
            x = shard.movedim(2, 0).contiguous()
            if staged(pg):
                cpu = x.view(torch.uint8).cpu()
                y = cpu.new_empty((len(ranks) * x.size(0), *cpu.shape[1:]))
                dist.all_gather_into_tensor(y, cpu, group=pg)
                merged = y.view(x.dtype).to(self.dev)
            else:
                merged = x.new_empty((len(ranks) * x.size(0), *x.shape[1:]))
                dist.all_gather_into_tensor(merged, x, group=pg)
            shard = merged.movedim(0, 2).contiguous()
        assert tuple(shard.shape) == self.ref.encoder_shape(work)
        return shard

    def dit(self, work, latents, seed, *, boundary=None):
        ranks = work["gpus"]
        sc = self.context(ranks, self.heads, self.rank)
        assert (sc["u"], sc["r"]) == pure(self.model, len(ranks), self.plan["world"])
        if sc["u"] == 1:
            sc["u_pg"] = self.groups[tuple(ranks)]
        assert sc["r_pg"] is None and sc["u_pg"] is not None
        assert dist.get_world_size(sc["u_pg"]) == len(ranks)
        assert latents.dtype == torch.bfloat16 and latents.device == self.dev
        z = self.ref.latent_tokens(latents, work, self.rank, self.projection)
        assert z.size(1) == math.ceil(tokens(work["shape"]) / len(ranks))
        prev = list(self.visits)
        if self.grads is not None:
            wire = self.traffic.snapshot()
            a2a = self.comm.a2a_ms
        # Use a common per-device RNG seed for the text conditioning on each gang.
        with torch.cuda.device(self.dev):
            torch.cuda.manual_seed(seed)
            self.ref._dit(self.model, self.mod, z, sc, self.offload)
        assert (
            z.grad is not None and z.grad.shape == z.shape and z.grad.dtype == z.dtype
        )
        if self.grads is not None:
            if boundary is not None:
                boundary.backward_enqueued()
            receipt = self.grads.flush(boundary)
            receipt.update(self.traffic.delta(wire, len(ranks), self.depth))
            receipt["a2a_ms"] = self.comm.a2a_ms - a2a
            self.micro_log.append(receipt)
        if self.plan["kind"] == "hy-flash-check":
            # Bounded scratch only in the independent maximum-shape diagnostic.
            peak = 0.0
            finite = True
            for piece in z.grad.split(1024, dim=1):
                finite &= bool(torch.isfinite(piece).all())
                peak = max(peak, float(piece.abs().max()))
            assert finite and peak > 0
            self.gradient_check = dict(finite=finite, maximum=peak)
        assert [b - a for a, b in zip(prev, self.visits)] == [2] * self.depth
        assert self.comm.ring_ms == 0.0
        return z.size(1)


def admit(net, shape, gather, rank):
    # No time or energy from this memory probe contributes to training or validation.
    touch()
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    err = gradient = None
    if rank == 0:
        try:
            net.clear()
            av = task(shape, 0, [0], "VAE")
            latent = net.encode(av, 204)
            net.dit(task(shape, 0, [0], "DIT"), latent, 204)
            torch.cuda.synchronize()
            assert bool(torch.isfinite(latent).all())
            if net.grads is not None:
                gradient = net.grads.admission()
            net.clear()
        except torch.cuda.OutOfMemoryError as exc:
            err = str(exc)
    record = gather(
        dict(
            rank=rank,
            error=err,
            **({"gradient": gradient} if net.grads is not None else {}),
            peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),
            free=torch.cuda.mem_get_info()[0],
        )
    )
    if rank == 0:
        write("max-shape.json", dict(shape=shape, sp=1, records=record))
    assert not any(x["error"] for x in record), record
    release = net.plan.get("chronology", {}).get("release_edge", {})
    if "byte_rule" in release:
        from unified221.byte_edge import bind

        bind(net.grads, record[0]["gradient"], net.plan)
    torch.cuda.empty_cache()
    touch()


def pilot(plan, rank, device, gather, group, board, clock, log):
    assert plan["sp1_group"]
    groups = {(k,): group([k]) for k in range(plan["world"])}
    for w, r in plan["menu"]:
        assert pure(plan["model"], w, plan["world"]) == (w, r)
        gang = tuple(range(w))
        if w > 1:
            groups[gang] = group(gang)
    if "pair2" in plan:
        from unified221.pair_prices import install

        install(plan, groups, rank, device, gather, group)
        from unified221 import wide_pilot

        links = wide_pilot.before(plan, rank, gather)
    net = Video(plan, rank, device, groups)
    admit(net, plan["largest"], gather, rank)
    rows = []
    for i, p in enumerate(plan["grid"]):
        shape, w, hz, op = p["shape"], p["sp"], p["target"], p["op"]
        assert (shape[1] in FRAMES[plan["res"]][1]) == (p["split"] == "held")
        gang = list(range(w))
        vae, dit = (task(shape, 0, gang, k) for k in ("VAE", "DIT"))
        net.clear()
        if op == "DIT" and rank in gang:
            latent = net.reconstruct(vae, net.encode(vae, 367))
            torch.cuda.synchronize()
            assert bool(torch.isfinite(latent).all())

        marks = []

        def step():
            if op == "VAE":
                net.encode(vae, 367)
            else:
                net.mod.zero_grad(set_to_none=True)
                if net.grads is not None:
                    # A pilot point prices one independent DiT task.
                    net.grads.start()
                start, mid, end = (
                    torch.cuda.Event(enable_timing=True) for _ in range(3)
                )
                marks.append((start, mid, end))
                net.pilot_mid = mid
                start.record()
                net.dit(dit, latent, 367)
                end.record()
                assert net.pilot_mid is None

        key = dict(
            model=plan["model"],
            res=plan["res"],
            op=op,
            shape=shape,
            sp=w,
            split=p["split"],
        )
        row = point(
            step,
            rank,
            gather,
            board,
            clock,
            key,
            hz,
            gang,
            goal=6.0 if op == "VAE" else 2.1,
        )
        if op == "DIT":
            # Fraction of service measured by CUDA events. Scale the two parts
            # to the same inclusive wall time. Never synthesize split timings.
            portions = gather(
                [[a.elapsed_time(m), m.elapsed_time(z)] for a, m, z in marks[2:]]
            )
            assert all(len(portions[r]) == row["count"] for r in gang)
            row["cuda_parts_ms"] = portions
            if net.grads is not None:
                receipts = gather(net.micro_log[2:])
                assert all(
                    len(d) == (row["count"] if k in gang else 0)
                    for k, d in enumerate(receipts)
                )
                row["backward"] = receipts
            fw, bw = map(math.fsum, zip(*(part for r in gang for part in portions[r])))
            assert min(fw, bw) > 0
            row["forward_fraction"] = fw / (fw + bw)
        row["observed_temporal"] = (
            int(math.ceil(math.ceil(shape[1] / 4) / w) >= 3) if op == "VAE" else None
        )
        row["rank_visits"] = gather(
            dict(
                dt=net.temporal,
                depth_visits=sum(net.visits),
                a2a_ms=net.comm.a2a_ms,
                ring_ms=net.comm.ring_ms,
            )
        )
        rows.append(row)
        record(log, row, i + 1)
    if "pair2" in plan:
        wide_pilot.after(plan, rank, gather, links)
    return rows

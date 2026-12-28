"""One exact global-attention layer. A supplement independent of the R104 timings."""

import math
from time import monotonic_ns as ns
import torch
import torch.distributed as dist
from fabric import exchange, staged, cyclic
from io58 import telemetry, touch
from register import VIDEO, micros, pure


def merge(parts, statistics):
    """Compose disjoint softmax partitions using a global log normalizer."""
    assert len(parts) == len(statistics) > 0
    if len(parts) == 1:
        return parts[0], statistics[0]
    assert len(parts) == 2
    total = torch.logaddexp(statistics[0], statistics[1])
    length, heads, _ = parts[0].shape

    def weight(stat):
        return (
            torch.exp(stat - total).reshape(heads, length).transpose(0, 1).unsqueeze(-1)
        )

    acc = parts[0] * weight(statistics[0]) + parts[1] * weight(statistics[1])
    return acc.to(parts[0].dtype), total


def tile_cpu(q, k, v):
    logits = (
        q.transpose(0, 1) @ k.transpose(0, 1).transpose(1, 2) / math.sqrt(q.size(-1))
    )
    return (torch.softmax(logits, -1) @ v.transpose(0, 1)).transpose(
        0, 1
    ), torch.logsumexp(logits, -1)


def tile_grad_cpu(g, q, k, v, y, total):
    """Independent derivative used only by the CPU equivalence test."""
    qt, kt, vt, gt, yt = (t.transpose(0, 1) for t in (q, k, v, g, y))
    scale = q.size(-1) ** -0.5
    p = torch.exp((qt @ kt.transpose(-2, -1)) * scale - total.unsqueeze(-1))
    ds = p * (gt @ vt.transpose(-2, -1) - (gt * yt).sum(-1, keepdim=True))
    return tuple(
        a.transpose(0, 1)
        for a in (
            scale * (ds @ kt),
            scale * (ds.transpose(-2, -1) @ qt),
            p.transpose(-2, -1) @ gt,
        )
    )


class Segmented(torch.autograd.Function):
    """Use the final O and LSE for the backward of every individual KV tile."""

    @staticmethod
    def forward(ctx, q, *tiles):
        assert len(tiles) in (2, 4) and all(p.shape == q.shape for p in tiles)
        size = q.size(0)
        outputs, stats = [], []
        if q.is_cuda:
            limits = torch.arange(2, device=q.device, dtype=torch.int32) * size
            ctx.aux = []
        for i in range(0, len(tiles), 2):
            k, v = tiles[i : i + 2]
            if q.is_cuda:
                y, z, seed, offset, _ = torch.ops.aten._flash_attention_forward(
                    q, k, v, limits, limits, size, size, 0.0, False, False
                )
                ctx.aux.append((limits, seed, offset))
                assert z.dtype == torch.float32 and z.numel() == q.size(1) * size
            else:
                y, z = tile_cpu(q, k, v)
            outputs.append(y)
            stats.append(z)
        merged, z = merge(outputs, stats)
        ctx.save_for_backward(q, merged, z, *tiles)
        return merged

    @staticmethod
    def backward(ctx, dy):
        q, merged, z, *tiles = ctx.saved_tensors
        dy = dy.contiguous()
        dq = None
        grads = []
        for i in range(0, len(tiles), 2):
            k, v = tiles[i : i + 2]
            if q.is_cuda:
                limits, seed, offset = ctx.aux[i // 2]
                a, b, c = torch.ops.aten._flash_attention_backward(
                    dy,
                    q,
                    k,
                    v,
                    merged,
                    z,
                    limits,
                    limits,
                    q.size(0),
                    k.size(0),
                    0.0,
                    False,
                    seed,
                    offset,
                )
            else:
                a, b, c = tile_grad_cpu(dy, q, k, v, merged, z)
            dq = a if dq is None else dq + a
            grads.extend([b, c])
        return (dq, *grads)


class Pair:
    def __init__(self, group, peer):
        self.group = group
        self.peer = peer
        self.reset()

    def reset(self):
        self.a2a_ms = 0.0
        self.ring_ms = 0.0
        self.calls = self.wire = 0

    def transfer(self, x, ring):
        # Every transfer in this test exchanges equal-sized slabs at SP2.
        x = x.contiguous()
        out = torch.empty_like(x)
        if x.is_cuda:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
        else:
            a = ns()
        if not ring:
            assert x.size(0) == 2
            exchange(out, x, group=self.group)
        elif staged(self.group):
            out.copy_(cyclic(x, self.peer, self.peer, self.group))
        else:
            ops = [
                dist.P2POp(fn, v, self.peer, group=self.group)
                for fn, v in ((dist.isend, x), (dist.irecv, out))
            ]
            for req in dist.batch_isend_irecv(ops):
                req.wait()
        if x.is_cuda:
            end.record()
            end.synchronize()
            took = start.elapsed_time(end)
        else:
            took = (ns() - a) / 1e6
        self.calls += 1
        self.wire += x.numel() * x.element_size() // (1 if ring else 2)
        if ring:
            self.ring_ms += took
        else:
            self.a2a_ms += took
        return out


class Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, link, ring):
        ctx.link, ctx.ring = link, ring
        return link.transfer(x, ring)

    @staticmethod
    def backward(ctx, grad):
        return ctx.link.transfer(grad, ctx.ring), None, None


def attention(link, ring, q, k, v):
    width, heads, dim = q.shape
    assert heads % 2 == 0
    if ring:
        far = Exchange.apply(torch.stack([k, v]), link, True)
        return Segmented.apply(q, k, v, far[0], far[1])
    packed = (
        torch.stack([q, k, v]).view(3, width, 2, heads // 2, dim).permute(2, 0, 1, 3, 4)
    )
    remote = Exchange.apply(packed, link, False)
    groups = remote.permute(1, 0, 2, 3, 4).reshape(3, width * 2, heads // 2, dim)
    result = Segmented.apply(*groups.unbind())
    by_rank = result.reshape(2, width, heads // 2, dim)
    return (
        Exchange.apply(by_rank, link, False)
        .permute(1, 0, 2, 3)
        .reshape(width, heads, dim)
    )


def sample(device, spec, seed, dtype=torch.bfloat16):
    gen = torch.Generator(device=device).manual_seed(seed)
    return tuple(
        torch.randn(spec, device=device, dtype=dtype, generator=gen).requires_grad_(
            i < 3
        )
        for i in range(4)
    )


def evaluate(link, ring, inputs):
    q, k, v, g = inputs
    y = attention(link, ring, q, k, v)
    return (y.detach(), *torch.autograd.grad(y, (q, k, v), g))


def dense(full):
    q, k, v, g = full
    y = tile_cpu(q, k, v)[0]
    return (y.detach(), *torch.autograd.grad(y, (q, k, v), g))


def relative(values, oracle):
    def one(a, b):
        x = a.double() if not a.is_cuda else a.float()
        y = b.to(x.dtype)
        return ((x - y).norm() / y.norm().clamp_min(1e-10)).item()

    return [one(a, b) for a, b in zip(values, oracle, strict=True)]


def small(link, slot, device, heads, dim, dtype=torch.bfloat16):
    inputs = [sample(device, (128, heads, dim), 9182 + i, dtype) for i in range(2)]
    local = inputs[slot]
    full = tuple(
        torch.cat([a, b])
        .detach()
        .to(torch.float32 if device.type == "cuda" else dtype)
        .requires_grad_(i < 3)
        for i, (a, b) in enumerate(zip(*inputs, strict=True))
    )
    expected = tuple(x.chunk(2, dim=0)[slot] for x in dense(full))
    errors = {}
    for ring in (False, True):
        result = evaluate(link, ring, local)
        errors["ring" if ring else "ulysses"] = relative(result, expected)
    # A negative control separates local averaging from normalization.
    q = full[0].chunk(2)[slot]
    neg = (
        sum(
            tile_cpu(q, k, v)[0]
            for k, v in zip(full[1].chunk(2), full[2].chunk(2), strict=True)
        )
        / 2
    )
    errors["local_average_forward"] = relative([neg], [expected[0]])[0]
    return errors


def design(world, indices=None):
    ref = micros(world)
    if indices is None:
        indices = list(range(len(ref["pairs"])))
    cases = []
    for ix in indices:
        p = ref["pairs"][ix].copy()
        layers, heads, dim = VIDEO[p["model"]]
        assert pure(p["model"], p["sp"], world) == (2, 1)
        assert p["flops"] == 4 * layers * heads * dim * p["total"] ** 2
        p.update(
            source=ix,
            flops=p["flops"] // layers,
            inner={"360p": 16, "720p": 4, "1080p": 2}[p["res"]] if world == 8 else 1,
        )
        cases.append(p)
    return dict(
        kind="global-check",
        world=world,
        indices=indices,
        pairs=cases,
        warmup=1,
        repeats=3,
        seed=2027,
        batch=1,
        relative_limit=0.03,
        clocks=[0, 1500],
        channels=16 if world == 16 else 0,
        scope="single noncausal self-attention layer, BF16 forward + adjoint, fixed dO",
        loss="inner product with identical external gradient",
    )


def probe(plan, rank, device, gather, group, board, clock, log):
    n = plan["world"]
    assert plan == design(n, plan["indices"])
    gang = plan["pairs"][0]["ranks"]
    pg = group(gang)
    member = rank in gang
    pipe = None
    if plan["channels"]:
        from fabric import bind_pair
        from stripe58 import Pipe, create

        peers = [pg] + create(rank, group, plan["channels"] - 1)
        if member:
            pipe = Pipe(peers, gang[1] - rank)
            bind_pair(pg, pipe)
    if member:
        ix = gang.index(rank)
        link = Pair(pg, gang[1 - ix])
    tested = set()
    result = []
    for pos, p in enumerate(plan["pairs"]):
        assert p["ranks"] == gang
        model = p["model"]
        _, heads, dim = VIDEO[model]
        target = p["target"]
        touch()
        sanity = None
        if model not in tested:
            if member:
                sanity = small(link, ix, device, heads, dim)
            all_small = gather(sanity)
            assert all(
                max(all_small[q]["ring"] + all_small[q]["ulysses"])
                < plan["relative_limit"]
                for q in gang
            )
            tested.add(model)
        if member:
            clock.submit(target, "isolated-attention")
            writes = clock.drain()
            data = sample(
                device,
                (p["total"] // 2, heads, dim),
                plan["seed"] + ix + 100 * list(VIDEO).index(model),
            )
        for j, method in enumerate(p["arms"]):
            ring = method == "ring"
            comparisons = None
            if member:
                values = evaluate(link, ring, data)
                if j == 0:
                    baseline = tuple(v.detach().cpu() for v in values)
                else:
                    comparisons = [
                        relative([v], [saved.to(device)])[0]
                        for v, saved in zip(values, baseline, strict=True)
                    ]
                    del baseline
                del values
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                link.reset()
                if pipe:
                    prior = (pipe.calls, pipe.rx_bytes)
            errors = gather(comparisons)
            if j:
                assert all(max(errors[q]) < plan["relative_limit"] for q in gang), (
                    errors
                )
            touch()
            dist.barrier()
            count = p["inner"] * plan["repeats"]
            board.start()
            if member:
                for _ in range(count):
                    evaluate(link, ring, data)
                torch.cuda.synchronize()
                row = board.stop()
                row.update(
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    writes=writes if j == 0 else [],
                    a2a_ms=link.a2a_ms / count,
                    ring_ms=link.ring_ms / count,
                    calls=link.calls,
                    bytes=link.wire,
                )
                assert link.calls == count * (2 if ring else 4)
                assert link.wire == count * 4 * 2 * data[0].numel()
                if pipe:
                    assert (pipe.calls - prior[0], pipe.rx_bytes - prior[1]) == (
                        link.calls,
                        link.wire,
                    )
                dist.barrier()
            else:
                dist.barrier()
                row = board.stop()
            rows = gather(row)
            active = [rows[q] for q in gang]
            stat = telemetry(active)
            flags = []
            if any(not x["n"] or x["mj"] <= 0 for x in active):
                flags.append("missing_meter")
            if target and any(
                x["sm"] is None or abs(x["sm"] - target) >= 60 for x in active
            ):
                flags.append("low_residency")
            waits = [z["queue_ns"] / 1e6 for r in active for z in r["writes"]]
            if max(waits, default=0) > 5:
                flags.append("clock_queue_gt5")
            obs = dict(
                cell=model + "/" + p["res"],
                arm=method,
                iter=len(result),
                source_pair=p["source"],
                target=target,
                targets_mhz=[target] * 2,
                sp=2,
                u=1 if ring else 2,
                r=2 if ring else 1,
                gang=gang,
                flops=p["flops"],
                FLOP_r=1.0,
                T_iter_ms=max(x["ns"] for x in active) / 1e6 / count,
                E_iter_j=sum(x["mj"] for x in active) / 1000 / count,
                all_board_j=sum(x["mj"] for x in rows) / 1000 / count,
                peak_gib=max(x["peak_bytes"] for x in active) / 2**30,
                a2a_ms=max(x["a2a_ms"] for x in active),
                ring_ms=max(x["ring_ms"] for x in active),
                each_way_bytes=active[0]["bytes"] // count,
                steps=count,
                cw_wait_ms=max(waits, default=0),
                anomaly_flag=bool(flags),
                anomalies=flags,
                clock_writes=sum(
                    bool(z["target"]) for v in active for z in v["writes"]
                ),
                errors=max(max(errors[q]) for q in gang) if j else None,
                B_gpu_s=None,
                **stat,
            )
            log(obs)
            result.append(
                dict(**obs, rank_records=rows, reference=all_small, full_error=errors)
            )
        if member:
            del data
        if pos == len(plan["pairs"]) - 1 or plan["pairs"][pos + 1]["model"] != model:
            if member:
                clock.submit(0, "global-check-reset")
            result[-1]["reset"] = gather(clock.drain())
    return result

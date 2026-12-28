"""Exact hierarchical transport for complete BF16 gradient payloads on two sites."""

from time import monotonic_ns as ns
import torch
import torch.distributed as dist
from io58 import touch


def create(rank, group, channels):
    local = None
    for i in (0, 8):
        pg = group(tuple(range(i, i + 8)))
        if rank // 8 == i // 8:
            local = pg
    assert local is not None
    peers = [group(tuple(range(16))) for _ in range(channels)]
    return local, peers


class Mesh:
    """Scatter locally, exchange every contiguous slice, gather the peer payload.

    Sender i's sub-range j goes to receiver j and occupies receive slot i.
    Transpose the gathered (receiver, sender) axes to recover original order.
    Every participant gets exactly the same far-side tensor. Each direction
    sends its original byte count, without padding or an extra network copy.
    """

    def __init__(self, rank, local, groups):
        self.rank = rank
        self.base = rank // 8 * 8
        self.remote = 8 - self.base
        self.local = local
        self.groups = groups
        self.tx = 0
        self.rx = 0
        self.steps = 0
        assert len(groups) > 0 and dist.get_world_size(local) == 8
        assert all(dist.get_world_size(g) == 16 for g in groups)
        assert dist.get_rank(local) == rank % 8

    @torch.no_grad()
    def swap(self, payload):
        # The source is a locally reduced buffer on rank 0 or 8. Other ranks
        # allocate a buffer of the same shape. The local collective uses NVLink.
        assert payload.ndim == 1 and payload.is_contiguous()
        q = payload.numel() * payload.element_size()
        assert q % (64 * len(self.groups)) == 0
        buf = payload.view(torch.uint8)
        dist.broadcast(buf, self.base, group=self.local)
        span = q // 8
        slab = (
            buf.narrow(0, self.rank % 8 * span, span)
            .cpu()
            .view(8, len(self.groups), -1)
        )
        recv = torch.empty_like(slab)
        work = []
        for i, g in enumerate(self.groups):
            for j in range(8):
                work.append(dist.irecv(recv[j, i], src=self.remote + j, group=g))
        for i, g in enumerate(self.groups):
            for j in range(8):
                work.append(dist.isend(slab[j, i], dst=self.remote + j, group=g))
        for w in work:
            w.wait()
        self.tx += span
        self.rx += span
        self.steps += 1
        # Reuse the broadcast buffer after the sending work has completed.
        dist.all_gather_into_tensor(
            buf, recv.reshape(-1).to(payload.device), group=self.local
        )
        return (
            buf.view(8, 8, -1).transpose(0, 1).contiguous().view(-1).view(payload.dtype)
        )


def variant(count, base, idx, device):
    # Sender/receiver/channel-sensitive pattern that crosses subrange boundaries.
    # Each BF16 value is exactly representable. Limit transient allocations.
    assert count % 256 == 0
    vals = torch.arange(count // 256, dtype=torch.int32, device=device)
    parts = torch.arange(256, dtype=torch.int32, device=device)
    pattern = ((vals * 17 + base * 7 + idx * 11) % 109).to(torch.bfloat16)
    return (
        parts.remainder(131).to(torch.bfloat16)[:, None] + pattern[None, :]
    ).reshape(-1)


@torch.no_grad()
def probe(plan, rank, device, gather, group, board, clock, log):
    assert plan["world"] == 16
    local, groups = create(rank, group, max(plan["channels"]))
    out = []
    for mib in plan["mib"]:
        for k in plan["channels"]:
            pipe = Mesh(rank, local, groups[:k])
            size = mib * 2**20
            durations = []
            torch.cuda.reset_peak_memory_stats()
            for i in range(plan["repeats"] + 1):
                x = (
                    variant(size // 2, pipe.base, i, device)
                    if rank == pipe.base
                    else torch.empty(size // 2, dtype=torch.bfloat16, device=device)
                )
                torch.cuda.synchronize()
                dist.barrier()
                start = ns()
                y = pipe.swap(x)
                torch.cuda.synchronize()
                dt = ns() - start
                if i:
                    durations.append(dt)
                assert torch.equal(y, variant(size // 2, pipe.remote, i, device))
                del x, y
                touch()
            records = gather(
                dict(
                    rank=rank,
                    tx=pipe.tx,
                    rx=pipe.rx,
                    ns=durations,
                    peak=torch.cuda.max_memory_allocated(),
                )
            )
            assert all(
                r["tx"] == r["rx"] == size * (plan["repeats"] + 1) // 8 for r in records
            )
            ms = sum(
                max(v["ns"][j] for v in records) for j in range(plan["repeats"])
            ) / (1e6 * plan["repeats"])
            row = dict(
                cell="gradient-transport",
                arm="staged-TCP",
                iter=len(out),
                channels=k,
                mib=mib,
                T_iter_ms=ms,
                MiB_s=mib * 1000 / ms,
                anomaly_flag=False,
                peak_gib=max(r["peak"] for r in records) / 2**30,
            )
            out.append(dict(**row, records=records))
            log(row)
    return out


@torch.no_grad()
def exchange_gradients(pipe, params, leaders, max_bytes=2**30):
    """Pack the node SUM, then add exactly one peer SUM on each DP leader."""
    assert leaders[0] == pipe.base and all(r // 8 == pipe.base // 8 for r in leaders)
    assert max_bytes > 0 and max_bytes % (64 * len(pipe.groups)) == 0
    pieces = []
    n = 0
    count = 0
    prior = (pipe.tx, pipe.rx, pipe.steps)

    def reduce_block(size):
        payload = torch.empty(size, dtype=torch.bfloat16, device=pieces[0][0].device)
        if pipe.rank == pipe.base:
            offset = 0
            for p, j, length in pieces:
                payload[offset : offset + length].copy_(p.grad.view(-1)[j : j + length])
                offset += length
            assert offset == size
        y = pipe.swap(payload)
        if pipe.rank in leaders:
            offset = 0
            for p, j, length in pieces:
                p.grad.view(-1)[j : j + length].add_(y[offset : offset + length])
                offset += length
            assert offset == size
        touch()

    for p in params:
        assert p.requires_grad and p.dtype == torch.bfloat16
        if pipe.rank in leaders:
            assert p.grad is not None and p.grad.is_contiguous()
            assert p.grad.shape == p.shape and p.grad.dtype == p.dtype
        j = 0
        count += p.numel()
        while j < p.numel():
            length = min(p.numel() - j, max_bytes // 2 - n)
            pieces.append((p, j, length))
            j += length
            n += length
            if n == max_bytes // 2:
                reduce_block(n)
                n = 0
                pieces.clear()
    if n:
        reduce_block(n)
    tx, rx, steps = pipe.tx - prior[0], pipe.rx - prior[1], pipe.steps - prior[2]
    assert (
        tx == rx
        and tx * 8 == 2 * count
        and steps == (2 * count + max_bytes - 1) // max_bytes
    )
    return dict(
        tx=tx,
        rx=rx,
        buckets=steps,
        bytes_per_direction=2 * count,
        channels=len(pipe.groups),
        leader=pipe.rank in leaders,
    )

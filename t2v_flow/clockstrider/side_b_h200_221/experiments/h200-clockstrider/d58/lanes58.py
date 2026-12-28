"""Bit-exact Gloo transport options for mixed-site Ulysses exchanges."""

from time import monotonic_ns as ns
from math import ceil, fsum
import torch
import torch.distributed as dist
from io58 import touch


class Lanes:
    """All byte exchanges on the selected lanes are point-to-point.

    The process groups only isolate sockets. No collective in exchange() expects
    any participant from another gang. A bit mask tags each peer set uniquely.
    """

    def __init__(self, rank, ranks, groups):
        self.rank, self.ranks, self.groups = rank, tuple(ranks), groups
        assert self.ranks == tuple(sorted(set(ranks))) and rank in ranks
        assert max(ranks) < 16 and len(groups) > 0
        self.tag = sum(1 << r for r in self.ranks)
        self.tx = self.rx = self.calls = 0
        self.report = ns()

    def exchange(self, out, x):
        assert out.shape == x.shape and x.shape[0] == len(self.ranks)
        assert (
            x.is_contiguous()
            and out.is_contiguous()
            and x.dtype == out.dtype == torch.bfloat16
        )
        host = x.detach().view(len(self.ranks), -1).cpu()
        dst = torch.empty_like(host)
        work = []
        tx = []
        for idx, peer in enumerate(self.ranks):
            if peer == self.rank:
                dst[idx].copy_(host[idx])
                continue
            local = peer // 8 == self.rank // 8
            channels = self.groups[:1] if local else self.groups
            count = host.size(1)
            d, r = divmod(count, len(channels))
            off = 0
            for j, g in enumerate(channels):
                size = d + int(j < r)
                if not size:
                    break
                a = host[idx].narrow(0, off, size).view(torch.uint8)
                b = dst[idx].narrow(0, off, size).view(torch.uint8)
                off += size
                work.append(dist.irecv(b, src=peer, group=g, tag=self.tag))
                tx.append((a, g, peer))
                if not local:
                    self.tx += a.numel()
                    self.rx += b.numel()
            assert off == count
        for a, g, peer in tx:
            work.append(dist.isend(a, dst=peer, group=g, tag=self.tag))
        for req in work:
            req.wait()
        out.copy_(dst.view(x.shape))
        self.calls += 1
        if ns() - self.report > 10**10:
            touch()
            self.report = ns()


def layout(plan, rank, group):
    active = None
    for members in plan["gangs"]:
        pg = group(tuple(members))
        if rank in members:
            assert active is None
            active = (tuple(members), pg)
    assert sorted(r for g in plan["gangs"] for r in g) == list(range(16))
    return active


def signature(ranks, rank, n, device):
    # Include source, receiver and within-peer offsets in the raw 16-bit pattern.
    # Preserve all 2^16 bit patterns, even if they encode NaNs as BF16.
    rows = torch.tensor(ranks, dtype=torch.int32, device=device)[:, None]
    col = torch.arange(n, dtype=torch.int32, device=device)[None, :]

    def values(a, b):
        return (
            ((a * 809 + b * 211 + col * 97 + col // 251) & 65535)
            .short()
            .view(torch.bfloat16)
        )

    return values(rank, rows), values(rows, rank)


def probe(plan, rank, device, gather, group, board, clock, log):
    assert plan["world"] == 16 and plan["kind"] == "video-link"
    ranks, pg = layout(plan, rank, group)
    channels = [group(tuple(range(16))) for _ in range(max(plan["channels"]))]
    from fabric import exchange

    results = []
    for j, frames in enumerate(plan["frames"]):
        f = frames[plan["gangs"].index(list(ranks))]
        w = len(ranks)
        assert 12 % w == 0
        # Wan 360p with the same padding used by DiT, one O and one QKV.
        n = ceil(ceil(f / 4) * 22 * 41 / w) * (12 // w) * 128
        for k in plan["channels"] if not j else plan["channels"][::-1]:
            pipe = Lanes(rank, ranks, channels[:k]) if k else None

            def apply(out, x):
                return pipe.exchange(out, x) if k else exchange(out, x, group=pg)

            for size in [13, 509]:
                x, ref = signature(ranks, rank, size, device)
                buf = x.new_full((x.numel() + 2,), 42.0)
                apply(buf[1:-1].view_as(x), x)
                assert buf[0].item() == buf[-1].item() == 42.0
                assert torch.equal(
                    buf[1:-1].view(torch.int16), ref.flatten().view(torch.int16)
                )
            tests = []
            for size in [3 * n, n]:
                x, ref = signature(ranks, rank, size, device)
                out = torch.empty_like(x)
                apply(out, x)
                assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
                tests.append((x, ref, out))
            dist.barrier()
            samples = []
            for _ in range(plan["repeats"]):
                start = ns()
                for x, ref, out in tests:
                    apply(out, x)
                torch.cuda.synchronize()
                samples.append(ns() - start)
            for x, ref, out in tests:
                assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
            count = 2 * 4 * n * sum(rank // 8 != p // 8 for p in ranks)
            if pipe:
                q = 2 * (13 + 509) * sum(rank // 8 != p // 8 for p in ranks)
                assert pipe.tx == pipe.rx == q + (1 + len(samples)) * count
            rec = dict(
                rank=rank,
                ranks=ranks,
                frames=f,
                n=n,
                directed=count,
                ns=samples,
                peak=torch.cuda.max_memory_allocated(),
            )
            batch = gather(rec)
            ms = max(fsum(a["ns"]) / len(a["ns"]) / 1e6 for a in batch)
            size = sum(v["directed"] for v in batch[:8])
            assert size == sum(v["directed"] for v in batch[8:])
            item = dict(
                cell="Wan-SP2-4-6-4",
                arm="Gloo",
                iter=len(results),
                case=j,
                lanes=k,
                T_iter_ms=ms,
                MiB_s=size / 2**20 * 1000 / ms,
                directed=size,
                anomaly_flag=False,
            )
            log(item)
            results.append(dict(**item, ranks=batch))
            touch()
    return results

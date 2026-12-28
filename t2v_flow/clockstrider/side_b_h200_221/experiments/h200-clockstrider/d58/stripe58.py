"""Byte-exact two-rank Gloo/TCP payload striping for the controlled cross-site tests."""

from time import monotonic_ns as ns
import torch
import torch.distributed as dist
from io58 import touch


class Pipe:
    """Disjoint contiguous byte ranges, one in-flight message per Gloo group."""

    def __init__(self, groups, peer):
        self.groups = groups
        self.peer = peer
        self.rx_bytes = 0
        self.calls = 0
        self.last = ns()

    def swap(self, x):
        flat = x.contiguous().view(torch.uint8).reshape(-1).cpu()
        dst = torch.empty_like(flat)
        span = (flat.numel() + len(self.groups) - 1) // len(self.groups)
        parts = list(zip(flat.split(span), dst.split(span), strict=True))
        rx = [
            dist.irecv(b, src=self.peer, group=self.groups[i])
            for i, (_, b) in enumerate(parts)
        ]
        tx = [
            dist.isend(a, dst=self.peer, group=self.groups[i])
            for i, (a, _) in enumerate(parts)
        ]
        for req in rx + tx:
            req.wait()
        self.rx_bytes += flat.numel()
        self.calls += 1
        if ns() - self.last > 10**10:
            touch()
            print(
                "exchange progress",
                self.calls,
                self.rx_bytes,
                "bytes received",
                flush=True,
            )
            self.last = ns()
        return dst.view(x.dtype).reshape(x.size()).to(x.device)

    def exchange(self, out, x):
        assert x.shape[0] == 2 and out.shape == x.shape
        local = dist.get_rank() // 8
        out[local].copy_(x[local])
        out[1 - local].copy_(self.swap(x[1 - local]))


def create(rank, group, count):
    groups = []
    for _ in range(count):
        groups.append(group((0, 8)))
        touch()
    return groups


def probe(plan, rank, device, gather, group, board, clock, log):
    assert plan["world"] == 16 and plan["ranks"] == [0, 8]
    groups = create(rank, group, max(plan["counts"]))
    member = rank in plan["ranks"]
    out = []
    for m in plan["mib"]:
        for k in plan["counts"]:
            rec = None
            if member:
                pipe = Pipe(groups[:k], 8 - rank)
                part = torch.arange(m * 2**20, dtype=torch.int32, device=device)
                x = ((part * 7 + rank) % 251).to(torch.uint8)
                expected = ((part * 7 + 8 - rank) % 251).to(torch.uint8)
                y = pipe.swap(x)
                assert torch.equal(y, expected)
                durations = []
                for _ in range(plan["repeats"]):
                    a = ns()
                    y = pipe.swap(x)
                    torch.cuda.synchronize()
                    durations.append(ns() - a)
                    assert torch.equal(y, expected)
                rec = dict(
                    ns=durations, rx=pipe.rx_bytes, calls=pipe.calls, bytes=x.numel()
                )
                # Confirm the actual all-to-all indexing on non-aligned BF16 slabs.
                lanes = torch.tensor(
                    [[rank + 2] * 65, [rank + 3] * 65],
                    dtype=torch.bfloat16,
                    device=device,
                )
                both = torch.empty_like(lanes)
                pipe.exchange(both, lanes)
                assert both.tolist() == [[2 + rank // 8] * 65, [10 + rank // 8] * 65]
            touch()
            rows = [x for x in gather(rec) if x]
            assert len(rows) == 2
            ms = max(sum(v["ns"]) / len(v["ns"]) for v in rows) / 1e6
            item = dict(
                cell="paired-transport",
                arm="staged-TCP",
                iter=len(out),
                stripes=k,
                mib=m,
                T_iter_ms=ms,
                MiB_s=m * 1e3 / ms,
                anomaly_flag=False,
            )
            log(item)
            out.append(dict(**item, records=rows))
    return out

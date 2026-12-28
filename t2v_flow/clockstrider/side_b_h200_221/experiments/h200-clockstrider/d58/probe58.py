import torch
from fabric import exchange, staged
from io58 import touch
from time import monotonic_ns as ns


def probe(plan, rank, device, gather, group, board, clock, log):
    out = []
    for ranks in [list(range(8))] + (
        [[0, 8], list(range(16))] if plan["world"] == 16 else []
    ):
        pg = group(ranks)
        row = None
        if rank in ranks:
            a = torch.full(
                (8 * 1024**2,), float(rank), dtype=torch.float32, device=device
            )
            v = torch.empty_like(a)
            exchange(v, a, group=pg)
            torch.cuda.synchronize()
            assert v.view(len(ranks), -1)[:, 0].tolist() == ranks
            start = ns()
            for _ in range(4):
                exchange(v, a, group=pg)
            torch.cuda.synchronize()
            row = dict(
                rank=rank,
                backend="Gloo-TCP-staged" if staged(pg) else "NCCL-NV18",
                ms=(ns() - start) / 4e6,
                bytes=a.numel() * 4,
            )
        rows = gather(row)
        out.append(dict(ranks=ranks, records=rows))
        log(
            dict(
                cell="fabric",
                arm="all_to_all",
                iter=len(out),
                T_iter_ms=max(v["ms"] for v in rows if v),
                anomaly_flag=False,
            )
        )
    touch()
    return out

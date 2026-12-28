"""Symmetric preflight for NCCL peers, before model admission and arm warmups."""

import os
from pathlib import Path
from time import monotonic_ns as ns
import torch
import torch.distributed as dist
from io58 import touch

PER_PEER = 64 * 2**20


def traffic(plan):
    return {
        tuple(t["gpus"])
        for rec in plan["records"]
        for k in ("base", "l1")
        for t in rec[k]["tasks"]
        if t["args"]["task_type"] in {"DIT", "decoder"}
        and len(t["gpus"]) > 1
        and len({r // 8 for r in t["gpus"]}) == 1
    }


def log_offset():
    p = Path(f"nccl-{os.getpid()}.log")
    return dict(file=p.name, offset=p.stat().st_size if p.is_file() else None)


@torch.no_grad()
def exercise(ranks, pg, device, size=PER_PEER):
    # Each rank sends its global ID to each member. Read back every byte
    # of every source stripe. Works on a non-contiguous set of global ranks.
    assert tuple(sorted(ranks)) == ranks and len(ranks) == dist.get_world_size(pg)
    a = ns()
    x = torch.full(
        (len(ranks), size), dist.get_rank(), device=device, dtype=torch.uint8
    )
    y = torch.empty_like(x)
    dist.all_to_all_single(y, x, group=pg)
    expected = torch.tensor(ranks, device=device, dtype=torch.uint8).view(-1, 1)
    assert torch.equal(y, expected.expand_as(y))
    return dict(ranks=ranks, bytes_per_peer=size, ns=ns() - a)


def prime(plan, rank, groups, device, gather):
    from register import write

    keys = sorted(traffic(plan))
    rows = []
    for ranks in keys:
        if rank in ranks:
            rows.append(exercise(ranks, groups[ranks], device))
        touch()
    torch.cuda.empty_cache()
    allrows = gather(dict(rank=rank, records=rows, log=log_offset()))
    for k, row in enumerate(allrows):
        assert row["rank"] == k
        assert [tuple(q["ranks"]) for q in row["records"]] == [
            ranks for ranks in keys if k in ranks
        ]
    if rank == 0:
        write("all-to-all-admission.json", allrows)

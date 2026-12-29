"""16 CPU ranks over three Gloo process groups. No model or GPU measurements."""

import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from unified221 import peer_liveness as peers


def work(rank, url, folder):
    os.chdir(folder)

    def gather(v):
        rows = [None] * 16
        dist.all_gather_object(rows, v)
        return rows

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=16, init_method=url, timeout=timedelta(seconds=60)
    )
    try:
        service = dist.new_group(backend="gloo", timeout=timedelta(seconds=60))
        group = dist.new_group(
            [3, 8, 12, 13], backend="gloo", timeout=timedelta(seconds=60)
        )
        dist.barrier()
        previous = peers.audit(rank, gather, 2)
        for iteration in range(2):
            for source, target in ((3, 8), (9, 0)):
                control = torch.zeros(1, dtype=torch.int64)
                x = torch.zeros(2048, dtype=torch.bfloat16)
                tag = 1000 + 8 * source
                if rank == source:
                    dist.send(control.fill_(tag), dst=target, group=service, tag=101)
                    dist.send(
                        x.fill_(source + iteration), dst=target, group=service, tag=tag
                    )
                elif rank == target:
                    assert (
                        dist.recv(control, src=None, group=service, tag=101) == source
                    )
                    assert control.item() == tag
                    dist.recv(x, src=source, group=service, tag=tag)
                    assert torch.all(x == source + iteration)
            if rank in (3, 8, 12, 13):
                t = torch.tensor([rank])
                dist.all_reduce(t, group=group)
                assert t.item() == 36
            dist.barrier()
        peers.audit(rank, gather, 2, previous)
        if rank == 0:
            import json

            before, after = [
                json.loads(Path("peer-" + phase + ".json").read_bytes())
                for phase in ("before", "after")
            ]
            peers.confirm(before, after, 2)
            assert before["pairs"] == after["pairs"] >= 131
            print(
                "16 CPU ranks, Gloo, reciprocal cross-shard TCP connections verified before/after:",
                before["pairs"],
            )
            print(
                "Both tagged paths delivered two complete 4096 B BF16 payloads. 4-rank sum verified. No GPU data."
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        torch.multiprocessing.start_processes(
            work,
            args=((Path(d) / "init").as_uri(), d),
            nprocs=16,
            join=True,
            start_method="fork",
        )

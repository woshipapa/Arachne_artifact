"""Local 16-process exercising the exact byte movement, no GPU timing claims."""

from datetime import timedelta
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist


def work(rank, url):
    from mesh58 import Mesh, create, exchange_gradients
    from lanes58 import signature, Lanes
    from video_link import Direct
    from unified221.pair_contract import groups, direction

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=16, init_method=url, timeout=timedelta(seconds=70)
    )
    try:

        def group(g):
            return dist.new_group(list(g), backend="gloo")

        pg, channels = create(rank, group, 4)
        mesh = Mesh(rank, pg, channels)
        for g in groups():
            if not direction(g):
                continue
            grp = group(g)
            if rank in g:
                for pipe in (Direct(grp, rank, g), Lanes(rank, g, channels)):
                    for size in [1, 17, 1025]:
                        x, want = signature(g, rank, size, "cpu")
                        got = torch.empty_like(x)
                        pipe.exchange(got, x)
                        assert torch.equal(
                            got.view(torch.int16), want.view(torch.int16)
                        )
                    assert (
                        pipe.tx
                        == pipe.rx
                        == 2 * (1 + 17 + 1025) * sum(rank // 8 != r // 8 for r in g)
                    )
            dist.barrier()
        # 3 gradient tensors crossing bucket boundaries. No spare DP slots.
        leaders = list(range(mesh.base, mesh.base + 8))
        tensors = [
            torch.nn.Parameter(torch.empty(n, dtype=torch.bfloat16))
            for n in (97, 301, 1778)
        ]
        for t in tensors:
            t.grad = torch.full_like(t, rank)
            dist.all_reduce(t.grad, group=pg)
        size = sum(t.numel() for t in tensors) * 2
        assert size % 256 == 0 and size % 2048 == 256
        obs = exchange_gradients(mesh, tensors, leaders, max_bytes=2048)
        assert obs["bytes_per_direction"] == size and obs["buckets"] == 3
        assert all(bool(t.grad.eq(120.0).all()) for t in tensors)
        dist.barrier()
        if rank == 0:
            print(
                "16 CPU ranks, SP 2/3/4/6/8/12/16 byte parity on Gloo and 4 lanes, 3 complete BF16 gradient buckets"
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as p:
        torch.multiprocessing.start_processes(
            work,
            args=((Path(p) / "init").as_uri(),),
            nprocs=16,
            join=True,
            start_method="fork",
        )

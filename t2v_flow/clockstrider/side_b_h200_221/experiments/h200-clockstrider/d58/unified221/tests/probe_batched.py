"""Synthetic Gloo check of repeated, distinct BF16 payloads. No device or energy claims."""

import tempfile
from datetime import timedelta
from pathlib import Path
from time import monotonic_ns
from unittest.mock import patch

import torch
import torch.distributed as dist


def work(rank, url):
    from mesh58 import Mesh, create
    from unified221.pair_ops import dp_trial
    from unified221.pair_contract import schedule

    class Timer:
        def start(self):
            self.start_ns = monotonic_ns()

        def stop(self):
            return dict(a=self.start_ns, b=monotonic_ns())

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=16, init_method=url, timeout=timedelta(seconds=60)
    )
    try:
        local, groups = create(
            rank, lambda ranks: dist.new_group(list(ranks), backend="gloo"), 4
        )
        mesh = Mesh(rank, local, groups)
        item = schedule(grouped=True)[19]
        orig = torch.empty
        small = 2048

        def allocate(*args, **kwargs):
            if args == (64 * 2**19,) and kwargs.get("dtype") == torch.bfloat16:
                return orig(small, **kwargs)
            return orig(*args, **kwargs)

        with (
            patch("torch.empty", allocate),
            patch("torch.cuda.synchronize", lambda: None),
            patch("unified221.pair_ops.touch", lambda: None),
        ):
            rec = dp_trial(item, mesh, rank, "cpu", Timer())
        assert len(rec) == 3 and mesh.steps == 25
        assert mesh.tx == mesh.rx == 25 * small * 2 // 8
        for j, w in enumerate(rec):
            assert len(w["calls"]) == 8
            last = w["a"]
            for i, r in enumerate(w["calls"]):
                assert r["elements"] == small and r["bytes_per_direction"] == 2 * small
                assert r["verified_sum"] == 120 + 16 * (1 + j * 8 + i)
                assert last <= r["start"] < r["local_end"] < r["end"] <= w["b"]
                last = r["end"]
        dist.barrier()
        if rank == 0:
            print(
                "16 CPU ranks, Gloo 4 channels, synthetic 4096 B per direction, 1 admission + 3 x 8 calls, 24 distinct BF16 sums verified per rank. No GPU meters."
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        torch.multiprocessing.start_processes(
            work,
            args=((Path(d) / "init").as_uri(),),
            nprocs=16,
            join=True,
            start_method="fork",
        )

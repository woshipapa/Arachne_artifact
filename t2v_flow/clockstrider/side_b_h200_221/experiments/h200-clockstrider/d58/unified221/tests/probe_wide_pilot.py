"""16 CPU ranks, 16 loopback lanes, four full-group barrier waiters.

Use --long to test the full wait interval. This exercises OS socket options and
the Gloo barrier. Its throughput is not a GPU or inter-machine measurement.
"""

from datetime import timedelta
from pathlib import Path
import argparse
import json
import os
import tempfile
import time
import torch
import torch.distributed as dist

from unified221 import peer_liveness, wide_pilot
from fabric import new_group
from lanes58 import Lanes, signature


def worker(rank, url, work, span):
    local = Path(work) / str(rank // 8)
    local.mkdir(exist_ok=True)
    os.chdir(local)
    torch.set_num_threads(1)
    os.environ["LOCAL_RANK"] = str(rank % 8)
    plan = dict(
        world=16,
        kind="video-pilot",
        pair2=dict(channels=16, operators="op123d"),
        menu=[[1, 1], [12, 1]],
        grid=[dict(sp=12, target=0, op=op, split="fit") for op in ("DIT", "VAE")],
    )
    minutes = wide_pilot.default_minutes(plan)
    assert minutes == 30
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=16,
        init_method=url,
        timeout=timedelta(minutes=minutes),
    )

    def gather(v):
        items = [None] * 16
        dist.all_gather_object(items, v)
        return items

    try:
        ranks = tuple(range(12))
        subgroup = new_group(ranks)
        channels = [new_group(tuple(range(16))) for _ in range(16)]
        h = wide_pilot.before(plan, rank, gather)
        assert h
        if rank == 0:
            print(
                "16 CPU Gloo ranks, 16 lanes, 12 participants, 4 independent waiters. Global timeout",
                minutes,
                "minutes",
                flush=True,
            )
        path = Path("heartbeat")
        if rank in ranks:
            pipe = Lanes(rank, ranks, channels)
            x, want = signature(ranks, rank, 97, "cpu")
            got = torch.empty_like(x)
        dist.barrier()
        start = time.monotonic()
        pulse = 0
        max_age = 0.0
        if rank in ranks:
            for k in range(1 + span // 15):
                time.sleep(max(0, start + k * 15 - time.monotonic()))
                pipe.exchange(got, x)
                assert torch.equal(got.view(torch.int16), want.view(torch.int16))
                if rank in (0, 8):
                    now = time.monotonic()
                    if path.exists():
                        max_age = max(max_age, time.time() - path.stat().st_mtime)
                    if k and k % 10 == 0 and rank == 0:
                        print(
                            k + 1,
                            "transfers verified in",
                            round(now - start, 2),
                            "s",
                            flush=True,
                        )
                    if k > 0:
                        assert (
                            path.is_file() and time.time() - path.stat().st_mtime < 30
                        )
                        pulse += 1
            assert pipe.calls == 1 + span // 15
            assert pipe.tx == pipe.rx == 2 * 97 * pipe.calls * (4 if rank < 8 else 8)
        at = time.monotonic()
        dist.barrier()
        waited = time.monotonic() - at
        wide_pilot.after(plan, rank, gather, h)
        rows = gather((waited, pulse, max_age))
        if rank == 0:
            before, after = [
                json.loads(Path("peer-" + key + ".json").read_bytes())
                for key in ("before", "after")
            ]
            peer_liveness.confirm(before, after, 17)
            assert before["pairs"] >= 17 * 8 * 8 + 8 * 4
            assert all(t[0] >= span - 1 for t in rows[12:])
            assert rows[0][1] == rows[8][1] == span // 15
            print(
                json.dumps(
                    dict(
                        cpu=True,
                        channels=16,
                        sp=12,
                        verified_connections=before["pairs"],
                        bitwise_calls_per_worker=1 + span // 15,
                        barrier_wait_s=[round(t[0], 4) for t in rows[12:]],
                        checks_per_leader=rows[0][1],
                        full_duration=span >= 600,
                        unchanged=True,
                    ),
                    sort_keys=True,
                )
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--long", action="store_true")
    args = parser.parse_args()
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with tempfile.TemporaryDirectory() as temp:
        torch.multiprocessing.start_processes(
            worker,
            args=((Path(temp) / "init").as_uri(), temp, 615 if args.long else 0),
            nprocs=16,
            join=True,
            start_method="fork",
        )

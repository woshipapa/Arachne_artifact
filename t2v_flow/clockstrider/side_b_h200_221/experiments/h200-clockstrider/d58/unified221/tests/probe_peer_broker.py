"""CPU-only R102 checks on the two directed routes from the HOLD.

Can run with 16 local forked CPU processes or an existing torchrun launcher.
No model, training, NVML or performance data. Use a fresh working directory.
"""

from datetime import timedelta
import os
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist

import arachne_runtime_broker_r102 as broker
from handoff58 import BrokerOps, shared, pools
from register import write, read
from unified221 import peer_liveness as peers
from video_inputs import task

PUBLISH = ((3, 7), (9,))
USERS = ((8, 12, 13), (1, 5, 6))
PATHS = ((3, 8, 8), (9, 0, 1))


def gather(x):
    result = [None] * 16
    dist.all_gather_object(result, x)
    return result


def one(engine, rank, seq, invalid):
    shape = [1, 29, 352, 656]
    tasks = [
        t
        for i in range(2)
        for t in (task(shape, i, PUBLISH[i], "VAE"), task(shape, i, USERS[i], "DIT"))
    ]
    engine.begin_iteration(tasks)
    for i, (p, b, g) in enumerate(PATHS):
        name = tasks[2 * i]["name"]
        assert (
            engine.producers[name],
            engine.brokers[name],
            engine.edges[tasks[2 * i + 1]["name"]].leader,
        ) == (p, b, g)
    dist.barrier()
    mine = [t for t in tasks if rank in t["gpus"]]
    engine.schedule_prefetch(mine)
    outcome = "idle"
    for i in range(2):
        value = (
            (torch.arange(32768).reshape(1, 8, 16, 256) % 61) + seq + 2 * i
        ).bfloat16()
        if rank in PUBLISH[i]:
            payload = {} if invalid and rank == 3 else dict(latents=value)
            engine.publish_task(tasks[2 * i]["name"], payload)
            outcome = "source"
        if rank in USERS[i]:
            try:
                x = engine.get_dependency_data(tasks[2 * i]["name"], tasks[2 * i + 1])[
                    "latents"
                ]
            except RuntimeError as exc:
                assert invalid and i == 0 and "expected nonempty" in str(exc)
                outcome = "reject"
            else:
                assert x.dtype == torch.bfloat16 and torch.equal(x, value)
                outcome = "verified"
    dist.barrier()
    try:
        engine.end_iteration()
        close = "success"
    except RuntimeError as exc:
        if not invalid or rank not in (3, 8):
            raise
        if rank == 3:
            assert "broker worker failed" in str(exc)
        else:
            assert "unconsumed" in str(exc)
        close = "reject"
    info = engine.metrics
    assert not engine.pool.stats()["in_use"] and not engine.pool.stats()["fallbacks"]
    result = gather(
        dict(
            rank=rank,
            value=outcome,
            drain=close,
            bytes=info["bytes_transferred"],
            pubs=info["remote_publish_count"],
            gets=info["remote_get_count"],
            prefetch=info["prefetch_hits"],
            parallel=info["parallel_h2d_count"],
        )
    )
    for i in range(2):
        status = "reject" if invalid and i == 0 else "verified"
        assert all(result[r]["value"] == status for r in USERS[i])
    assert [v["rank"] for v in result if v["drain"] == "reject"] == (
        [3, 8] if invalid else []
    )
    assert sum(r["pubs"] for r in result) == 2 - int(invalid)
    assert sum(r["gets"] for r in result) == sum(r["prefetch"] for r in result) == 1
    assert sum(r["parallel"] for r in result) == 6 - 3 * int(invalid)
    assert sum(r["bytes"] for r in result) == (3 - int(invalid)) * 65536
    return dict(seq=seq, invalid=invalid, rows=result)


def exercise(local):
    assert dist.get_world_size() == 16 and not torch.cuda.is_initialized()
    rank = dist.get_rank()
    before = set(pools())
    groups = {r: dist.new_group(list(r), backend="gloo") for r in USERS}
    broker.dist = BrokerOps()
    broker.SharedMemory = shared
    hosts = ["worker-" + str(i // 8) for i in range(16)] if local else None
    engine = broker.MultiBrokerRuntime(
        "cpu",
        groups=groups,
        hosts=hosts,
        min_parallel_bytes=1,
        lookahead=2,
        max_inflight=1,
        timeout=120,
        multi_broker=True,
        parallel_h2d=True,
        prefetch=True,
    )
    try:
        assert all(
            (i // 8 == j // 8) == (u == v)
            for i, u in enumerate(engine.hosts)
            for j, v in enumerate(engine.hosts)
        )
        routes = peers.audit(rank, gather, 2)
        cases = [one(engine, rank, seq, seq == 3) for seq in range(8)]
        peers.audit(rank, gather, 2, routes)
        dist.barrier()
    finally:
        engine.close()
    dist.barrier()
    assert not set(pools()) - before
    assert not torch.cuda.is_initialized()
    ok = gather(dict(rank=rank, released=True))
    if rank == 0:
        earlier = read("peer-before.json")
        peers.confirm(earlier, read("peer-after.json"), 2)
        write(
            "broker-test.json",
            dict(
                ranks=ok,
                paths=PATHS,
                cycles=cases,
                local=local,
                gpu_windows=0,
                connections=earlier["pairs"],
                torch=torch.__version__,
            ),
        )
        print(
            "CPU R102 16 ranks, two publications, one GET, full BF16 validation. 7 successful cycles plus 1 invalid frame and recovery. All mappings released.",
            flush=True,
        )


def local_worker(rank, url, work):
    os.chdir(work)
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=url,
        rank=rank,
        world_size=16,
        timeout=timedelta(seconds=180),
    )
    try:
        exercise(True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    assert os.getenv("CUDA_VISIBLE_DEVICES") == ""
    if sys.argv[1:] == ["--execute"]:
        dist.init_process_group("gloo", timeout=timedelta(seconds=180))
        try:
            exercise(False)
        finally:
            dist.destroy_process_group()
    else:
        assert len(sys.argv) == 1
        with tempfile.TemporaryDirectory() as d:
            torch.multiprocessing.start_processes(
                local_worker,
                args=((Path(d) / "init").as_uri(), d),
                nprocs=16,
                join=True,
                start_method="fork",
            )

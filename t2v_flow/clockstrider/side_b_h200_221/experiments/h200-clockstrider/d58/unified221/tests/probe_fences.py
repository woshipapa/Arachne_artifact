"""Run the actual CPU control messages on every arm of a supplied video plan.

This is a Gloo loopback correctness check. No GPU measurements are produced.
Latent and model operations are deliberately outside this test.
"""

from datetime import timedelta
from pathlib import Path
from collections import Counter
import argparse
import hashlib
import json
import os
import tempfile
import time

import torch
import torch.distributed as dist

from unified221.replay import inputs, validate
from video_replay import Edges, fence_routes


def expected(tasks):
    result = []
    delayed = set()
    for i, task in enumerate(tasks):
        for k in task["parents"]:
            assert 0 <= k < i
            src = tasks[k]
            if task["args"].get("data_source_task") == src["name"]:
                continue
            intersection = [x for x in src["gpus"] if x in task["gpus"]]
            for dst in task["gpus"]:
                if dst in src["gpus"]:
                    continue
                for sender in [min(intersection)] if intersection else src["gpus"]:
                    result.append((k, i, sender, dst, 4000 + 32 * i + k))
            if not intersection:
                delayed.add((k, max(src["gpus"])))
    assert sorted(result) == sorted(fence_routes(tasks))
    assert len({(a, b, t) for _, _, a, b, t in result}) == len(result)
    return result, delayed


def worker(rank, world, uri, filename):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=world,
        init_method=uri,
        timeout=timedelta(seconds=45),
    )
    try:
        plan = json.loads(Path(filename).read_bytes())
        count = Counter()
        cases = []
        for record, arms in zip(plan["records"], validate(plan), strict=True):
            for arm in arms:
                tasks, _, _ = inputs(arm, record)
                routes, delayed = expected(tasks)
                engine = Edges(tasks, rank)
                times = {}
                sent = received = 0
                for i, task in enumerate(tasks):
                    if rank not in task["gpus"]:
                        continue
                    engine.wait(i)
                    observed = time.monotonic_ns()
                    received += len(engine.rx[i])
                    # Deliberately slow the highest-numbered source. A protocol
                    # which only waits for its first source fails this check.
                    if (i, rank) in delayed:
                        time.sleep(0.025)
                    released = time.monotonic_ns()
                    engine.release(i)
                    sent += len(engine.dest[i])
                    times[i] = (observed, released)
                engine.drain()
                assert received == sum(1 for _, _, _, b, _ in routes if rank == b)
                assert (
                    sent
                    == len(engine.tx)
                    == sum(1 for _, _, a, _, _ in routes if rank == a)
                )
                # These timestamps are comparable only within this local probe.
                if delayed:
                    data = [None] * world
                    dist.all_gather_object(data, times)
                    for k, i, a, b, _ in routes:
                        assert data[a][k][1] <= data[b][i][0]
                    extra = [
                        (k, i, a, b)
                        for k, i, a, b, _ in routes
                        if set(tasks[k]["gpus"]).isdisjoint(tasks[i]["gpus"])
                    ]
                    assert extra
                    cases.append(
                        dict(
                            index=record["source"]["index"],
                            arm=arm,
                            messages=len(extra),
                        )
                    )
                    count["all_source_messages"] += len(extra)
                count["windows"] += 1
                count["messages"] += len(routes)
                count["delayed_windows"] += int(bool(delayed))
                dist.barrier()
        assert count["windows"] == 60 * len(plan["arms"])
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        cpu=True,
                        world=world,
                        scheme=plan["scheme"],
                        plan=hashlib.sha256(Path(filename).read_bytes()).hexdigest(),
                        cases=cases,
                        **count,
                    ),
                    sort_keys=True,
                ),
                flush=True,
            )
    finally:
        dist.destroy_process_group()


def execute(path):
    plan = json.loads(path.read_bytes())
    assert plan["kind"] == "video" and plan["world"] == 16
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as root:
        torch.multiprocessing.start_processes(
            worker,
            args=(16, (Path(root) / "store").as_uri(), str(path)),
            nprocs=16,
            join=True,
            start_method="fork",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("plan", type=Path)
    execute(parser.parse_args().plan)

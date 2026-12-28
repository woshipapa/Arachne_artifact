"""CPU-only local test of shared pool lifetime and remote publisher failure paths."""

import argparse
import json
import os
import threading
import time
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from protocol import REFERENCE, require
from transport import broker_class, join_shm_tracker


def source(name):
    return dict(name=name, gpus=[0], args=dict(task_type="VAE"))


def consumer(name, src, pair):
    return dict(
        name=name, gpus=list(pair), args=dict(task_type="DIT", data_source_task=src)
    )


def one(s, r, rank):
    fault = s == "bad_publish"
    timeout = s == "missing_publish"
    tasks = [
        source("a"),
        source("b"),
        consumer("x", "a", (4, 5)),
        consumer("y", "b", (2, 3)),
        consumer("z", "b", (6, 7)),
    ]
    r.begin_iteration(tasks)
    require(
        r.brokers == {"a": 0, "b": 1} and r.expected_getters == {"a": 1, "b": 2},
        "routing",
    )
    current = next((x for x in tasks[2:] if rank in x["gpus"]), None)
    if current:
        r.schedule_prefetch([current])
        require(len(r.prefetched) <= 1, "prefetch limit")
    dist.barrier()
    if rank == 0:
        if not timeout:
            r.publish_task("a", dict(x=torch.full((2051,), 3.0, dtype=torch.bfloat16)))
        r.publish_task(
            "b",
            dict(x=None if fault else torch.full((2051,), 7.0, dtype=torch.bfloat16)),
        )
    failure = None
    expected = False
    if current:
        src = current["args"]["data_source_task"]
        expected = src == ("a" if timeout else "b" if fault else "")
        try:
            package = r.get_dependency_data(src, current)
        except RuntimeError as error:
            failure = str(error)
        require(expected == bool(failure), "incomplete error broadcast")
        if expected:
            require(
                (
                    "expected nonempty" in failure
                    if fault
                    else (
                        "publication timeout" in failure
                        or "GET a: TimeoutError" in failure
                    )
                ),
                "incorrect failure frame " + repr(failure),
            )
        else:
            x = package["x"].requires_grad_(True)
            val = 3.0 if src == "a" else 7.0
            require(
                x.dtype == torch.bfloat16
                and x.shape == (2051,)
                and bool((x == val).all()),
                "bad BF16 handoff",
            )
            x.float().square().sum().backward()
            require(bool((x.grad == 2 * val).all()), "bad BF16 gradients")
            try:
                r.get_dependency_data(src, current)
            except ValueError:
                pass
            else:
                raise RuntimeError("duplicate consumer")
    dist.barrier()
    drain = None
    try:
        r.end_iteration()
    except RuntimeError as exc:
        drain = str(exc)
    expected_drain = (
        rank in (0, 1, 2, 6) if fault else rank in (0, 4) if timeout else False
    )
    require(bool(drain) == expected_drain, "unconsumed error state")
    stats = r.pool.stats()
    require(
        not r.active
        and not r.jobs
        and not r.store
        and not r.prefetched
        and stats["in_use"] == 0,
        "incomplete drain",
    )
    record = dict(
        rank=rank,
        service_error=bool(drain),
        get_error=bool(failure),
        stats=stats,
        metrics={
            k: r.metrics[k]
            for k in (
                "remote_get_count",
                "remote_publish_count",
                "parallel_h2d_count",
                "prefetch_hits",
            )
        },
    )
    all_ranks = [None] * 8
    dist.all_gather_object(all_ranks, record)
    dist.barrier()
    if not rank:
        total = {k: sum(x["metrics"][k] for x in all_ranks) for k in record["metrics"]}
        allocations = sum(x["stats"]["allocations"] for x in all_ranks)
        if not timeout and not fault:
            require(
                total
                == dict(
                    remote_get_count=3,
                    remote_publish_count=1,
                    parallel_h2d_count=6,
                    prefetch_hits=3,
                ),
                "healthy remote transport",
            )
        return dict(
            mode=s,
            totals=total,
            allocations=allocations,
            errors=[x["rank"] for x in all_ranks if x["get_error"]],
            drain=[x["rank"] for x in all_ranks if x["service_error"]],
        )


def worker(rank, folder, duration):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        timeout=timedelta(minutes=12),
        world_size=8,
        rank=rank,
        init_method="file://" + folder + "/store",
    )
    # As in replay, build all consumer groups before creating the service.
    # Allow the application timeout and its error broadcast to finish.
    groups = {
        pair: dist.new_group(list(pair), backend="gloo", timeout=timedelta(minutes=10))
        for pair in [(2, 3), (4, 5), (6, 7)]
    }
    typ = broker_class(REFERENCE)
    r = typ(
        "cpu",
        groups=groups,
        min_parallel_bytes=0,
        multi_broker=True,
        lookahead=2,
        max_inflight=1,
        parallel_h2d=True,
        prefetch=True,
        timeout=duration,
        prefetch_timeout=duration,
        pool_enabled=True,
        pool_bytes=1 << 20,
    )
    blocks = []
    own = set()
    try:
        for key in (
            ["valid"] * 12 + ["bad_publish", "valid", "missing_publish"] + ["valid"] * 8
        ):
            start = time.monotonic()
            block = one(key, r, rank)
            own.update(
                Path("/dev/shm") / b.shm.name
                for b in r.pool.blocks.values()
                if b.shm is not None
            )
            require(all(p.exists() for p in own), "shared page retired during reuse")
            if not rank:
                block["elapsed"] = time.monotonic() - start
                if key == "missing_publish":
                    require(
                        duration - 0.2 <= block["elapsed"] <= duration + 6,
                        "application deadline",
                    )
                blocks.append(block)
                if key != "valid":
                    print(
                        key,
                        "broadcast to",
                        block["errors"],
                        "after",
                        round(block["elapsed"], 3),
                        "s",
                        flush=True,
                    )
        dist.barrier()
    finally:
        r.close()
        join_shm_tracker()
    require(
        not any(
            t.name.startswith(
                ("prefetch", "publisher", "broker-listener", "broker-handler")
            )
            for t in threading.enumerate()
        ),
        "listener leaked",
    )
    require(not r.pool.blocks and not r.pool.peers, "pool retained after close")
    require(not any(p.exists() for p in own), "leftover POSIX block")
    released = [None] * 8
    dist.all_gather_object(released, len(own))
    if not rank:
        require(
            sum(released) == blocks[-1]["allocations"] and sum(released) > 0,
            "owned block mismatch",
        )
        print("Unlinked", sum(released), "owned shared blocks", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if not rank:
        require(len(set(q["allocations"] for q in blocks[3:])) == 1, "growing pool")
        Path(folder, "proof.json").open("x").write(json.dumps(blocks))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seconds", type=int, choices=(2, 120), default=2)
    args = p.parse_args()
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    start = time.monotonic()
    with TemporaryDirectory() as tmp:
        mp.start_processes(
            worker, args=(tmp, args.seconds), nprocs=8, start_method="fork"
        )
        runs = json.loads(Path(tmp, "proof.json").read_bytes())
    print(
        "CPU Gloo",
        len(runs),
        "visits",
        round(time.monotonic() - start, 2),
        "seconds",
        flush=True,
    )
    for run in (runs[0], runs[12], runs[14], runs[-1]):
        print(json.dumps(run), flush=True)


if __name__ == "__main__":
    main()

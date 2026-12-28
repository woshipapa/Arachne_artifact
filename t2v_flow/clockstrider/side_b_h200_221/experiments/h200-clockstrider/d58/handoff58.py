"""Run pinned R102 transport. Use CPU byte broadcasts for cross-host groups."""

from collections import Counter
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import sys
import torch
import torch.distributed as dist
from fabric import staged
from video_inputs import task
from register import read, write
from io58 import touch


class BrokerOps:
    """Delegate all service and local communication directly to PyTorch."""

    def __getattr__(self, op):
        return getattr(dist, op)

    def broadcast_object_list(self, items, *, src, group, device):
        dev = torch.device("cpu") if staged(group) else device
        return dist.broadcast_object_list(items, src=src, group=group, device=dev)

    def broadcast(self, x, *, src, group):
        if not staged(group):
            return dist.broadcast(x, src=src, group=group)
        buf = x.contiguous().view(torch.uint8).cpu()
        dist.broadcast(buf, src=src, group=group)
        if dist.get_rank() != src:
            x.view(torch.uint8).copy_(buf)


def shared(*args, **kwargs):
    # Independent torchrun processes on Python <3.13 own independent
    # resource trackers. Only the owner may unlink a mapping at shutdown.
    shm = SharedMemory(*args, **kwargs)
    if not kwargs.get("create", False) and sys.version_info < (3, 13):
        resource_tracker.unregister(shm._name, "shared_memory")
    return shm


def runtime(device, groups, cfg):
    import arachne_runtime_broker_r102 as r102

    assert cfg == dict(
        lookahead=2,
        max_inflight=1,
        multi_broker=True,
        parallel_h2d=True,
        prefetch=True,
        timeout=120,
    )
    r102.dist = BrokerOps()
    r102.SharedMemory = shared
    r = r102.MultiBrokerRuntime(device, groups=groups, min_parallel_bytes=1, **cfg)
    # The peer grouping must follow actual host namespaces.
    assert all(
        (i // 8 == j // 8) == (u == v)
        for i, u in enumerate(r.hosts)
        for j, v in enumerate(r.hosts)
    )
    return r


def pools():
    return sorted(p.name for p in Path("/dev/shm").glob("psm_*"))


def probe(plan, rank, device, gather, group, board, clock, log):
    assert plan["kind"] == "handoff"
    n = plan["world"]
    groups = {}
    shape = [1, 33, 1072, 1936]
    tasks = []
    for i in range(2):
        producer = [2 + i]
        start = (8 if n == 16 else 0) + 4 + 2 * i
        consumer = list(range(start, start + 2))
        groups[tuple(consumer)] = group(consumer)
        tasks.extend([task(shape, i, producer, "VAE"), task(shape, i, consumer, "DIT")])
    if n == 16:
        # Additional cross-site consumer group exercises staged header and data.
        groups[0, 8] = group((0, 8))
        tasks.extend([task(shape, 2, [11], "VAE"), task(shape, 2, [0, 8], "DIT")])
    mine = [t for t in tasks if rank in t["gpus"]]
    before = pools()
    rows = []
    r = runtime(device, groups, plan["transport"])
    try:
        for i in range(plan["repeats"]):
            touch()
            dist.barrier()
            r.begin_iteration(tasks)
            r.schedule_prefetch(mine)
            a = torch.cuda.Event(enable_timing=True)
            z = torch.cuda.Event(enable_timing=True)
            a.record()
            for j, t in enumerate(mine):
                r.schedule_prefetch(mine[j + 1 :])
                v = 100 * t["slot"] + i
                if t["args"]["task_type"] == "VAE":
                    x = torch.full(
                        plan["latent_shape"],
                        float(v),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    r.publish_task(t["name"], dict(latents=x))
                else:
                    x = r.get_dependency_data(t["args"]["data_source_task"], t)[
                        "latents"
                    ]
                    assert (
                        x.dtype == torch.bfloat16
                        and list(x.shape) == plan["latent_shape"]
                        and bool((x == v).all())
                    )
            z.record()
            metrics = r.end_iteration()
            torch.cuda.synchronize()
            dist.barrier()
            assert metrics["pool_stats"]["in_use"] == 0
            reports = gather(
                dict(
                    rank=rank,
                    metrics=metrics,
                    ms=a.elapsed_time(z),
                    blocks=len(set(pools()) - set(before)),
                )
            )
            counts = Counter()
            for item in reports:
                counts.update(
                    {
                        k: v
                        for k, v in item["metrics"].items()
                        if isinstance(v, (float, int))
                    }
                )
            assert counts["parallel_h2d_count"] >= 4 and counts["prefetch_hits"] >= 2, (
                counts
            )
            assert (
                counts["remote_get_count"] >= 2 and counts["remote_publish_count"] >= 2
            )
            row = dict(
                cell="broker",
                arm="transport",
                iter=i,
                T_iter_ms=max(p["ms"] for p in reports),
                anomaly_flag=False,
                counts=counts,
                blocks=[reports[k]["blocks"] for k in range(0, n, 8)],
            )
            log(row)
            rows.append(dict(**row, rank_records=reports))
    finally:
        r.close()
    dist.barrier()
    clean = gather(sorted(set(pools()) - set(before)))
    assert not any(clean), clean
    if rank == 0:
        write("shm-after.json", clean)
    assert len({tuple(row["blocks"]) for row in rows[3:]}) == 1
    return rows


def plans(folder):
    matrix = read(folder.parent / "registration/matrix.json")
    folder.mkdir()
    for n in (8, 16):
        write(
            folder / f"broker{n}.json",
            dict(
                kind="handoff",
                world=n,
                transport=matrix["transport"],
                repeats=12,
                latent_shape=[1, 48, 8, 17, 31],
                clocks=matrix["clocks"],
            ),
        )
    from plan58 import seal

    seal(folder)


if __name__ == "__main__":
    plans(Path(sys.argv[1]))

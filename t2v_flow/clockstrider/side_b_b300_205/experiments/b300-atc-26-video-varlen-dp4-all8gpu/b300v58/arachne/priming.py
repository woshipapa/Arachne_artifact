"""Untimed coverage of the exact geometry union for both placements.

No clock requests, controller observations, optimizer updates or broker data
are created here. The measured paths always consume the actual VAE output.
"""

import copy
import hashlib
import math
import time

from protocol import WORLD, dump, phase_key, require


def union(plans):
    jobs = {}
    require([p["iter"] for p in plans] == list(range(60)), "missing input")
    for p in plans:
        for name in ("native", "joint"):
            tasks = p[name]["tasks"]
            lookup = {t["name"]: t for t in tasks}
            for t in tasks:
                phase = phase_key(t)
                source = None
                producer = ()
                if phase[0] == "DIT":
                    source = lookup[t["args"]["data_source_task"]]
                    producer = phase_key(source)
                    require(
                        producer[0] == "VAE" and producer[1:5] == phase[1:5],
                        "invalid latent edge",
                    )
                # Include upstream temporal sharding: identical DIT shapes
                # can require different backward interpolation kernels.
                key = (phase, tuple(t["gpus"]), producer)
                jobs.setdefault(key, (t, source))
    return [(key, *jobs[key]) for key in sorted(jobs)]


def expected(jobs, rank):
    return [k for k, _, _ in jobs if rank in k[1]]


def seal(keys):
    return hashlib.sha256(dump(keys).encode()).hexdigest()


def validate(b, records):
    jobs = union(b["plans"])
    require(len(records) == WORLD, "missing shape evidence")
    for rank, row in enumerate(records):
        entries = expected(jobs, rank)
        require(
            row["rank"] == rank
            and row["count"] == len(entries) > 0
            and row["dit"] == sum(k[0][0] == "DIT" for k in entries)
            and row["sha256"] == seal(entries)
            and row["t1"] > row["t0"]
            and row["e1"] > row["e0"],
            "incomplete or reordered priming",
        )
        require(
            row["layers"] == ([2, 1] if b["model"] == "hunyuan_60l" else [1]),
            "unexpected prime depth",
        )
    return dict(
        global_shapes=len(jobs),
        union_sha256=seal([k for k, _, _ in jobs]),
        rank_counts=[x["count"] for x in records],
        duration_s=max((x["t1"] - x["t0"]) / 1e9 for x in records),
        excluded_j=math.fsum((x["e1"] - x["e0"]) / 1000 for x in records),
    )


def prime(env, blocks, b):
    torch, dist, nv, handle, dev, rank = env
    jobs = union(b["plans"])
    completed = []
    torch.cuda.synchronize()
    dist.barrier()
    e0 = int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))
    t0 = time.monotonic_ns()
    with torch.random.fork_rng(devices=[rank]):
        for i, (k, t, source) in enumerate(jobs):
            if rank not in k[1]:
                continue
            prime_shape(blocks, t, source, 205000 + i)
            completed.append(k)
        torch.cuda.synchronize()
        blocks.comm_ms()
        blocks.reset()
    dist.barrier()
    t1 = time.monotonic_ns()
    e1 = int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))
    row = dict(
        rank=rank,
        sha256=seal(completed),
        count=len(completed),
        t0=t0,
        t1=t1,
        dit=sum(k[0][0] == "DIT" for k in completed),
        e0=e0,
        e1=e1,
        layers=[2, 1] if blocks.model == "hunyuan_60l" else [1],
    )
    records = [None] * WORLD
    dist.all_gather_object(records, row)
    summary = validate(b, records)
    if rank == 0:
        print("excluded shape priming", dump(summary), flush=True)
    return records


def prime_shape(self, task, producer, seed):
    """Initialize exact VAE, projection and each distinct DiT block shape."""
    t = self.t
    self.reset(reset_comm=False)
    if producer is None:
        result = self.gather(task, self.encode(task, seed))
        require(
            tuple(result.shape) == self.api.encoder_shape(task),
            "prime encoder output",
        )
        return
    # A separate BF16 leaf is sufficient to prime trilinear backward.
    # The normal R102 path always carries full, real encoder output.
    x = (
        t.randn(
            self.api.encoder_shape(producer),
            device=self.dev,
            dtype=t.bfloat16,
            generator=t.Generator(device=self.dev).manual_seed(seed),
        )
        * 0.02
    )
    if self.model == "hunyuan_60l":
        # The extra dual block activates gradient through the text branch.
        subset = (self.mod[0][:2], self.mod[1][:1])
    else:
        subset = self.mod[:1]
    partial = copy.copy(self)
    partial.mod = subset
    partial.dit(task, x, seed)

"""Paired training and sealed validation pilots. No fitting in the worker."""

import math
import torch
import torch.distributed as dist
from io58 import telemetry, touch
from time import monotonic_ns as ns


def point(step, rank, gather, board, clock, key, target, gang, goal=2.1):
    """Full-size untimed admission and exact-shape warmups, then sustained service."""
    active = rank in gang
    clock.submit(target if active else 0, "pilot")
    writes = clock.drain()
    torch.cuda.reset_peak_memory_stats()
    failure = None
    touch()
    dist.barrier()
    a = ns()
    try:
        if active:
            step()
            torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError as exc:
        failure = str(exc)
    first = ns() - a
    info = gather(
        dict(peak=torch.cuda.max_memory_allocated(), failure=failure, first=first)
    )
    if any(x["failure"] for x in info):
        raise MemoryError((key, info))
    # A separate steady warmup measures the repeat budget. No control decisions
    # depend on holdout values. Samples are addressed by integer keys.
    dist.barrier()
    a = ns()
    if active:
        step()
        torch.cuda.synchronize()
    dt = ns() - a
    durations = gather(dt)
    count = max(1, min(4096, math.ceil(goal * 1e9 / max(durations[i] for i in gang))))
    dist.barrier()
    board.start()
    if active:
        for _ in range(count):
            step()
        torch.cuda.synchronize()
    if active:
        rec = board.stop()
        dist.barrier()
    else:
        dist.barrier()
        rec = board.stop()
    rec.update(
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
        writes=writes,
    )
    raw = gather(rec)
    lane = [raw[i] for i in gang]
    ms = max(x["ns"] for x in lane) / 1e6 / count
    joules = sum(x["mj"] for x in lane) / 1000 / count
    assert min(x["mj"] for x in lane) > 0 and all(x["n"] for x in lane)
    return dict(
        **key,
        target=target,
        ms=ms,
        j=joules,
        count=count,
        preflight=info,
        calibration_ns=durations,
        peak_gib=max(x["peak"] for x in lane) / 2**30,
        **telemetry(lane),
        ranks=raw,
    )


def clock_summary(row):
    # Commands are issued outside the pilot meter, before admission and warmup.
    # Include the actual worker queue even for a release on an inactive rank.
    events = [w for r in row["ranks"] for w in r["writes"]]
    delay = max((w["queue_ns"] for w in events), default=0) / 1e6
    flags = ["clock_queue_gt5"] if delay > 5 else []
    return dict(
        cw_wait_ms=delay,
        cw_call_ms=max((w["call_ns"] for w in events), default=0) / 1e6,
        clock_writes=sum(w["target"] > 0 for w in events),
        clock_resets=sum(w["target"] == 0 for w in events),
        feedback_evals=0,
        anomaly_flag=bool(flags),
        anomalies=flags,
    )


def record(log, row, index):
    log(
        dict(
            cell=row["model"]
            + "/"
            + row.get("res", "flex")
            + "/"
            + row.get("op", "decoder"),
            arm=row["split"],
            iter=index,
            T_iter_ms=row["ms"],
            E_iter_j=row["j"],
            B_gpu_s=None,
            **clock_summary(row),
            targets_mhz=[row["target"]],
            n=row["count"],
            peak_gib=row["peak_gib"],
            c4_frac=row["c4_frac"],
            sm_mhz=row["sm_mhz"],
            power_w=row["power_w"],
            max_w=row["max_w"],
            sp=row["sp"],
            length=row.get("length"),
            shape=row.get("shape"),
        )
    )

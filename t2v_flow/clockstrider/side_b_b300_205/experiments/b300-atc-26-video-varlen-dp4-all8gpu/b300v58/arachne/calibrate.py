"""B300 D58 calibration. Run under torchrun; --inventory is CPU-only."""

import argparse
import os
from contextlib import contextmanager
from pathlib import Path
import threading
import time
import math
import statistics

from protocol import (
    REFERENCE,
    MODELS,
    SP,
    HW,
    RUNGS,
    WORLD,
    PINS,
    TAGS,
    digest,
    dump,
    keys,
    make_task,
    require,
)
from canonical import provenance
from device import Blocks, groups_for, init


def gather(dist, row):
    result = [None] * WORLD
    dist.all_gather_object(result, row)
    return result


@contextmanager
def sampling(nv, handle):
    samples = []
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            samples.append(
                (
                    int(nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM)),
                    int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle)),
                )
            )
            stop.wait(0.025)

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()


def measure(job, env, blocks):
    torch, dist, nv, handle, dev, rank = env
    op, b, f, h, w, sp, freq = job
    task = make_task(job, 0, range(sp))
    gang = rank < sp
    seed = 4900000 + f
    if gang:
        blocks.reset()
        torch.cuda.reset_peak_memory_stats()
        if op == "DIT":
            latent = blocks.gather(task, blocks.encode(task, seed))
            blocks.api._check_latents(latent, task, dev)

        def run():
            if op == "DIT":
                return blocks.dit(task, latent, seed)
            blocks.encode(task, seed)
            return 0

        run()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        run()
        torch.cuda.synchronize()
        elapsed = 1000 * (time.perf_counter() - t0)
    else:
        elapsed = 0
    pilot = max(gather(dist, elapsed))
    count = max(1, math.ceil(1600 / pilot))
    result = {}
    for phase in ("first", "steady") if op == "DIT" else ("steady",):
        for retry in range(3):
            if gang:
                torch.cuda.synchronize()
                blocks.comm.reset()
            dist.barrier()
            row = None
            if gang:
                with sampling(nv, handle) as samples:
                    start = int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))
                    ts = time.perf_counter()
                    for _ in range(count):
                        if phase == "first":
                            blocks.reset(reset_comm=False)
                        ngrad = run()
                    torch.cuda.synchronize()
                    ms = (time.perf_counter() - ts) * 1000
                    end = int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))
                require(samples and end > start, "invalid telemetry")
                norm = float(blocks.grad_l2) if op == "DIT" else None
                require(
                    norm is None or (math.isfinite(norm) and norm > 0), "bad gradient"
                )
                row = dict(
                    rank=rank,
                    a2a_ms=blocks.comm_ms(),
                    window_ms=ms,
                    latent_grad_l2=norm,
                    mJ=[start, end],
                    ngrad=ngrad,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    sm_eff_mhz=statistics.mean(s for s, _ in samples),
                    c4_frac=statistics.mean(bool(m & 4) for _, m in samples),
                    masks=sorted({m for _, m in samples}),
                    samples=len(samples),
                    active_power_w=(end - start) / ms,
                )
            rows = gather(dist, row)[:sp]
            shortest = min(p["window_ms"] for p in rows)
            if shortest >= 1500:
                break
            count = math.ceil(count * 1650 / shortest)
        require(shortest >= 1500, "short window")
        result[phase] = dict(
            ms=max(p["window_ms"] for p in rows) / count,
            energy_j=math.fsum(p["mJ"][1] - p["mJ"][0] for p in rows) / 1000 / count,
            repeats=count,
            ranks=rows,
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--res", required=True, choices=HW)
    p.add_argument("--rungs", type=int, nargs="+", choices=RUNGS, default=list(RUNGS))
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--out", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--inventory", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = p.parse_args()
    jobs = list(keys(args.model, args.res, args.rungs))
    require(len(set(args.rungs)) == len(args.rungs), "duplicate rung")
    from switchbook import ENV

    header = dict(
        nccl=ENV,
        kind="header",
        schema="b300.ara.r108.1",
        canonical=provenance(args.model, args.res),
        model=args.model,
        res=args.res,
        rungs=args.rungs,
        keys=jobs,
        reference=PINS,
        source={
            name: digest(Path(__file__).with_name(name))
            for name in ("protocol.py", "device.py", "calibrate.py", "canonical.py")
        },
        **TAGS,
    )
    if args.inventory:
        print(dump(header))
        return
    require(all(os.environ.get(k) == v for k, v in ENV.items()), "NCCL profile drift")
    require(args.out and args.out.is_absolute(), "absolute --out required")
    from b300_clock import Clocks

    env = init()
    torch, dist, nv, handle, dev, rank = env
    output = clock = None

    def emit(row):
        if rank == 0:
            output.write(dump(row) + "\n")
            output.flush()
            print(row["kind"], row.get("key"), row.get("direction"), flush=True)

    try:
        if rank == 0:
            args.out.parent.mkdir(exist_ok=True, parents=True)
            output = args.out.open("x")
            clock = Clocks()
            emit(dict(header, torch=str(torch.__version__)))
        groups = groups_for(dist, torch, dev, [range(s) for s in SP[args.model]])
        blocks = Blocks(args.reference, torch, dev, groups, args.model)
        dist.barrier()
        previous = None
        checks = {}
        for direction, seq in (("forward", jobs), ("reverse", jobs[::-1])):
            for job, roles in seq:
                sp, freq = job[-2:]
                writes = None
                if rank == 0 and freq != previous:
                    writes = clock.apply([freq] * WORLD)
                    previous = freq
                dist.barrier()
                try:
                    parts = measure(job, env, blocks)
                except torch.cuda.OutOfMemoryError as err:
                    path = args.out.with_suffix(f".oom.rank{rank}.json")
                    path.write_text(
                        dump(
                            dict(
                                key=job,
                                rank=rank,
                                error=str(err),
                                peak_bytes=torch.cuda.max_memory_allocated(),
                            )
                        )
                    )
                    raise
                checks.setdefault(job, []).append(parts["steady"]["ms"])
                emit(
                    dict(
                        kind="window",
                        direction=direction,
                        key=job,
                        roles=roles,
                        writes=writes,
                        parts=parts,
                        wall_s=time.time(),
                        **TAGS,
                    )
                )
        if rank == 0:
            clock.apply([0] * WORLD)
            drift = [(key, abs(y / x - 1)) for key, (x, y) in checks.items()]
            emit(
                dict(
                    kind="end",
                    complete=True,
                    reset_ack=True,
                    drift=drift,
                    flagged_gt5pct=[x for x in drift if x[1] > 0.05],
                )
            )
        dist.barrier()
    finally:
        if clock is not None:
            clock.close()
        if output is not None:
            output.close()
        nv.nvmlShutdown()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

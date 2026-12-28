"""Isolated transition and topology calibration for the signed external controller.

No session or hardware setters live in a compute process. No row from this
diagnostic contributes time, energy or training samples to a model comparison.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
from time import monotonic_ns, time_ns, sleep

from b300_clock import Clocks
from device import init, groups_for
from protocol import RUNGS, WORLD, digest, dump, require

# The video list is used only as a historical COMM-2 residency stressor.
LAYOUT_SHA = "11ececddc1e76b4cd9d817f8424841fb275f1c339f746d5a66a3c787c3bcc28e"
WIDTHS = {"flex": tuple(range(1, 9)), "video": (1, 2, 3, 4, 6, 8)}
NS = 1_000_000_000


def roster(path):
    require(digest(path) == LAYOUT_SHA, "communicator source drift")
    data = json.loads(path.read_bytes())
    video = {
        tuple(t["gpus"])
        for p in data["plans"]
        for a in ("native", "joint")
        for t in p[a]["tasks"]
        if len(t["gpus"]) > 1
    }
    require(
        len(video) == 61 and all(12 % len(x) == 0 for x in video), "invalid video gangs"
    )
    flex = {
        tuple(range(base, base + w)) for w in (1, 2, 4, 8) for base in range(0, 8, w)
    }
    return {"flex": sorted(flex), "video": sorted(video | flex)}


def schedule(mode):
    # Width is the delta mask cardinality. It is independent of attention SP.
    forward = []
    for i, freq in enumerate(RUNGS[1:]):
        widths = WIDTHS[mode]
        for width in widths if i % 2 == 0 else widths[::-1]:
            selected = sorted((2 * i + j) % WORLD for j in range(width))
            forward.append(dict(mode=mode, width=width, mhz=freq, ranks=selected))
    for order, seq in (("forward", forward), ("reverse", forward[::-1])):
        for spec in seq:
            yield dict(**spec, load="stream", order=order)
    for freq in (1350, 1650):
        for w in (1, 4, 8) if freq == 1350 else (8, 4, 1):
            yield dict(
                mode=mode,
                width=w,
                mhz=freq,
                ranks=list(range(w)),
                load="gemm",
                order="shadow",
            )


def run(path, out, cycle_trace=False):
    layouts = roster(path)
    with ExitStack() as stack:
        torch, dist, nv, handle, dev, rank = init()
        stack.callback(dist.destroy_process_group)
        stack.callback(nv.nvmlShutdown)
        uid = nv.nvmlDeviceGetUUID(handle)
        if isinstance(uid, bytes):
            uid = uid.decode()
        require(
            uid.removeprefix("GPU-")
            == str(torch.cuda.get_device_properties(rank).uuid).removeprefix("GPU-"),
            "CUDA/device binding",
        )

        def gather(local):
            result = [None] * WORLD
            dist.all_gather_object(result, local)
            return result

        peers = gather(
            [
                g == rank or torch.cuda.can_device_access_peer(rank, g)
                for g in range(WORLD)
            ]
        )
        require(all(map(all, peers)), "single-node peer mapping")
        if not rank:
            clocks = Clocks()
            stack.callback(clocks.close)
            writer = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            stream = stack.enter_context((out / "iter_progress.jsonl").open("x"))

            def emit(kind, **kw):
                print(
                    dump(dict(kind=kind, time_ns=time_ns(), **kw)),
                    file=stream,
                    flush=True,
                )

            emit(
                "header",
                layout_sha256=LAYOUT_SHA,
                layouts=layouts,
                peers=peers,
                nccl=torch.cuda.nccl.version(),
                widths=WIDTHS,
                env={
                    k: os.environ[k]
                    for k in (
                        "NCCL_CUMEM_ENABLE",
                        "NCCL_CUMEM_HOST_ENABLE",
                        "NCCL_NVLS_ENABLE",
                        "NCCL_MAX_CTAS",
                        "NCCL_BUFFSIZE",
                    )
                },
            )
            require(clocks.apply([0] * WORLD)["clock_writes"] == 0, "entry state")

        def apply(target):
            entered = monotonic_ns()
            receipt = clocks.apply(target)
            return dict(entered_ns=entered, returned_ns=monotonic_ns(), receipt=receipt)

        # Memory-bandwidth load permits observing Boost after reset. Saturated
        # matrix products can cap below even 1350 MHz and mask both transitions.
        x = torch.ones((8192, 8192), dtype=torch.bfloat16, device=dev)
        y = torch.empty_like(x)

        def streaming(ns, load="stream"):
            t = monotonic_ns()
            iterations = 0
            while monotonic_ns() - t < ns:
                for _ in range(32):
                    if load == "stream":
                        torch.add(x, x, out=y)
                    else:
                        torch.mm(x, x, out=y)
                torch.cuda.current_stream(dev).synchronize()
                iterations += 32
            return iterations

        timing = None
        if cycle_trace:
            from phase_ticks import Trace

            timing = Trace(torch, dev)
            stack.callback(timing.close)

        def transition(spec, target, reset):
            traced = timing is not None and rank in spec["ranks"]
            dist.barrier()
            if traced:
                timing.start()
            if cycle_trace:
                streaming(40_000_000, spec["load"])
            t0 = monotonic_ns()
            if rank == 0:
                submitted = monotonic_ns()
                future = writer.submit(apply, target)
            iterations = streaming(1_560_000_000, spec["load"])
            end = monotonic_ns()
            if rank == 0:
                host = future.result(timeout=30)
                host["submitted_ns"] = submitted
                r = host["receipt"]
                require(
                    r["targets"] == target
                    and r["changed"] == spec["ranks"]
                    and r["clock_writes"] == spec["width"]
                    and r["lock_writes"] == (0 if reset else spec["width"]),
                    "write mismatch",
                )
            reads = gather(
                dict(
                    rank=rank,
                    begin_ns=t0,
                    **(dict(ticks=timing.finish()) if traced else {}),
                    end_ns=end,
                    iterations=iterations,
                    sm_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                    temperature=nv.nvmlDeviceGetTemperature(
                        handle, nv.NVML_TEMPERATURE_GPU
                    ),
                    throttle=int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle)),
                )
            )
            if rank == 0:
                return dict(host=host, devices=reads)

        groups = {}
        completed = 0
        for mode, layout in layouts.items():
            groups.update(
                groups_for(
                    dist,
                    torch,
                    dev,
                    sorted(
                        set(layout) - set(layouts["flex"])
                        if mode == "video"
                        else layout
                    ),
                )
            )
            require(
                set(groups) == {g for g in layout if rank in g}, "communicator roster"
            )
            a = torch.full((8, 1024, 1024), rank + 1, dtype=torch.bfloat16, device=dev)
            b = torch.empty_like(a)
            pg = groups[tuple(range(8))]
            dist.all_to_all_single(b, a, group=pg)
            torch.cuda.synchronize()
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            for _ in range(32):
                dist.all_to_all_single(b, a, group=pg)
            end.record()
            end.synchronize()
            link = begin.elapsed_time(end) / 32
            require(link > 0 and b[:, 0, 0].tolist() == list(range(1, 9)), "A2A probe")
            local = dict(
                rank=rank,
                pg_count=len(groups),
                fds=len(os.listdir("/proc/self/fd")),
                a2a_bytes=a.numel() * a.element_size(),
                a2a_ms=link,
            )
            setup = gather(local)
            if not rank:
                emit("setup", mode=mode, resources=setup)
            streaming(250_000_000)
            for spec in schedule(mode):
                target = [
                    spec["mhz"] if g in spec["ranks"] else 0 for g in range(WORLD)
                ]
                # Deterministic sweep across the 20 ms sampling grid.
                sleep(0.10 + ((completed * 7) % 20) * 0.001)
                dist.barrier()
                energy0 = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
                lock = transition(spec, target, False)
                reset = transition(spec, [0] * WORLD, True)
                energy1 = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
                require(energy1 > energy0, "meter")
                mj = gather([energy0, energy1])
                completed += 1
                if not rank:
                    emit(
                        "pair",
                        index=completed,
                        spec=spec,
                        lock=lock,
                        reset=reset,
                        mJ=mj,
                    )
                    print(
                        completed,
                        mode,
                        spec["width"],
                        spec["mhz"],
                        *(
                            round(
                                (p["host"]["returned_ns"] - p["host"]["submitted_ns"])
                                / 1e6,
                                2,
                            )
                            for p in (lock, reset)
                        ),
                        flush=True,
                    )
        dist.barrier()
        if not rank:
            emit("complete", pairs=completed, reset_ack=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true", required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cycle-trace", action="store_true")
    args = p.parse_args()
    run(args.plan, args.out, args.cycle_trace)

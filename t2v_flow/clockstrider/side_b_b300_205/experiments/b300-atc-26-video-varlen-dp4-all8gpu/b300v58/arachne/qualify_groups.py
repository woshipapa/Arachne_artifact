"""Independent clock-latency diagnostic. No measurement is a five-arm result."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from multiprocessing.shared_memory import SharedMemory
import argparse
import hashlib
import os
from pathlib import Path
from time import monotonic_ns as now, time_ns
import time

from b300_clock import Clocks
from device import init, groups_for
from policy import verify
from protocol import dump, require
from transport import join_shm_tracker

TUNING = {
    "NCCL_NVLS_ENABLE": "0",
    "NCCL_CUMEM_ENABLE": "0",
    "NCCL_CUMEM_HOST_ENABLE": "0",
}


def memberships(b):
    gangs = {
        tuple(t["gpus"])
        for p in b["plans"]
        for g in ("native", "joint")
        for t in p[g]["tasks"]
        if len(t["gpus"]) > 1
    }
    return sorted(gangs, key=lambda g: hashlib.sha256(bytes(g)).digest())


def run(path, out, mode):
    b = verify(path)
    gangs = memberships(b)
    require(
        len(gangs) == 61 and b["model"] == "wan21_1_3b" and b["res"] == "360p",
        "frozen diagnostic layout",
    )
    if mode in ("legacy_alloc", "small_buffers"):
        os.environ.update(TUNING)
    if mode == "small_buffers":
        os.environ.update(NCCL_MAX_CTAS="4", NCCL_BUFFSIZE="1048576")
    cl = Clocks()
    with ExitStack() as stack:
        torch, dist, nv, handle, dev, rank = init()
        stack.callback(dist.destroy_process_group)
        stack.callback(nv.nvmlShutdown)
        stack.callback(cl.close)
        stack.callback(join_shm_tracker)
        uid = nv.nvmlDeviceGetUUID(handle)
        if isinstance(uid, bytes):
            uid = uid.decode()
        require(
            uid.removeprefix("GPU-")
            == str(torch.cuda.get_device_properties(rank).uuid).removeprefix("GPU-"),
            "device mapping",
        )
        block = SharedMemory(create=True, size=4096)
        block.close()
        block.unlink()

        def gather(x):
            rows = [None] * 8
            dist.all_gather_object(rows, x)
            return rows

        if rank == 0:
            progress = stack.enter_context((out / "iter_progress.jsonl").open("x"))
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))

            def emit(**items):
                print(
                    dump(dict(**items, mode=mode, time_ns=time_ns())),
                    file=progress,
                    flush=True,
                )

            emit(
                kind="header",
                gangs=gangs,
                plan_sha256=b["plan_sha256"],
                nccl=torch.cuda.nccl.version(),
                env={
                    k: os.environ.get(k)
                    for k in (*TUNING, "NCCL_MAX_CTAS", "NCCL_BUFFSIZE")
                },
            )

            def apply():
                return cl.apply([1500] * 4 + [0] * 4)

        torch.manual_seed(20519)
        x = torch.randn((4096, 4096), device=dev, dtype=torch.bfloat16)
        y = torch.empty_like(x)

        def busy(seconds):
            t = now()
            loops = 0
            while now() - t < seconds * 1e9:
                for _ in range(32):
                    torch.mm(x, x, out=y)
                torch.cuda.current_stream(dev).synchronize()
                loops += 1
            return 32 * loops

        busy(0.2)
        groups = {}
        previous = 0
        for n in (0, 8, 32, len(gangs)):
            start = now()
            groups.update(groups_for(dist, torch, dev, gangs[previous:n]))
            previous = n
            setup = (now() - start) / 1e6
            resources = gather(
                dict(
                    rank=rank,
                    local_groups=len(groups),
                    setup_ms=setup,
                    free_bytes=torch.cuda.mem_get_info(dev)[0],
                    fds=len(os.listdir("/proc/self/fd")),
                )
            )
            if not rank:
                emit(kind="setup", n=n, resources=resources)
            for repeat in range(3):
                busy(0.1)
                dist.barrier()
                start = now()
                e0 = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
                if not rank:
                    lock = pool.submit(apply)
                loops = busy(2.0)
                done = now()
                sm = nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM)
                if not rank:
                    a = lock.result(timeout=30)
                    require(a["changed"] == [0, 1, 2, 3], "target receipt")
                dist.barrier()
                if not rank:
                    reset = cl.apply([0] * 8)
                    require(reset["changed"] == [0, 1, 2, 3], "reset receipt")
                dist.barrier()
                end = now()
                e1 = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
                require(e1 > e0, "meter")
                rows = gather(
                    dict(
                        rank=rank,
                        loops=loops,
                        start_ns=start,
                        compute_end_ns=done,
                        end_ns=end,
                        mJ=[e0, e1],
                        sample_mhz=sm,
                    )
                )
                if not rank:
                    emit(
                        kind="probe",
                        n=n,
                        repeat=repeat,
                        ranks=rows,
                        lock=a,
                        reset=reset,
                    )
                    print(
                        n,
                        repeat,
                        round(a["duration_ms"], 2),
                        round(reset["duration_ms"], 2),
                        flush=True,
                    )
                time.sleep(0.05)
        dist.barrier()
        require(join_shm_tracker(), "tracker missing")
        if not rank:
            emit(kind="complete", windows=12, tracker_joined=True)
        dist.barrier()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true", required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--mode", required=True, choices=("default", "legacy_alloc", "small_buffers")
    )
    args = p.parse_args()
    run(args.plan, args.out, args.mode)

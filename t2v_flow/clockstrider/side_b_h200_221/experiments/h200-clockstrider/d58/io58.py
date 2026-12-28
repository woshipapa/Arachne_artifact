"""CPU telemetry. Control submissions and progress writes do not wait for device work."""

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import threading
import os
import statistics
import math
from pathlib import Path
from time import monotonic_ns as ns


class Journal:
    def __init__(self, name):
        self.path = Path(name)
        self.file = (
            gzip.open(name, "xt", compresslevel=2)
            if name.endswith(".gz")
            else open(name, "x", buffering=1)
        )
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="journal")
        self.done = []

    def push(self, row):
        self.done.append(self.pool.submit(self.append, row))

    def append(self, row):
        self.file.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        self.file.flush()

    def close(self):
        self.pool.shutdown()
        self.file.close()
        for req in self.done:
            req.result()


class Board:
    def __init__(self, rank, handle, nv):
        self.rank, self.handle, self.nv = rank, handle, nv
        self.raw = Journal("telemetry-%02d.jsonl.gz" % rank)
        self.index = 0
        self.idle = threading.Event()
        self.current = None
        self.failed = None
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def sample(self):
        n, h = self.nv, self.handle
        a = ns()
        x = n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)
        y = n.nvmlDeviceGetPowerUsage(h)
        z = n.nvmlDeviceGetCurrentClocksThrottleReasons(h)
        return [(a + ns()) // 2, x, y, z]

    def _worker(self):
        try:
            while not self.idle.is_set():
                v = self.current
                if v is not None:
                    v.append(self.sample())
                self.idle.wait(0.019)
        except Exception as exc:
            self.failed = exc

    def start(self):
        assert self.current is None
        self.current = [self.sample()]
        self.pre = ns()
        self.e0 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        self.a = ns()
        return self.a

    def stop(self):
        b = ns()
        e1 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.handle)
        post = ns()
        v = self.current
        self.current = None
        points = v.copy() + [self.sample()]
        if self.failed:
            raise self.failed
        assert b > self.a and e1 >= self.e0
        active = [p for p in points if self.a <= p[0] <= b]
        self.last_points = active
        self.raw.push(
            dict(
                i=self.index,
                a=self.a,
                b=b,
                e0=self.e0,
                e1=e1,
                pre=self.pre,
                post=post,
                points=points,
            )
        )
        self.index += 1
        return dict(
            i=self.index - 1,
            rank=self.rank,
            ns=b - self.a,
            a=self.a,
            b=b,
            mj=e1 - self.e0,
            meter_ns=[self.a - self.pre, post - b],
            n=len(active),
            c4=sum(bool(q[3] & 4) for q in active),
            sm=statistics.mean(q[1] for q in active) if active else None,
            mean_w=statistics.mean(q[2] for q in active) / 1000 if active else None,
            max_w=max((q[2] for q in active), default=0) / 1000,
        )

    def close(self):
        self.idle.set()
        self.thread.join()
        self.raw.close()


class Clock:
    """Single writer per physical GPU. Waiting is only legal outside measured calls."""

    def __init__(self, handle, nv):
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="nvml-setter")
        self.handle, self.nv = handle, nv
        self.requested = 0
        self.all = []

    def _change(self, target, phase, submitted):
        a = ns()
        if target:
            self.nv.nvmlDeviceSetGpuLockedClocks(self.handle, target, target)
        else:
            self.nv.nvmlDeviceResetGpuLockedClocks(self.handle)
        b = ns()
        return dict(
            target=target,
            phase=phase,
            submitted=submitted,
            start=a,
            end=b,
            queue_ns=a - submitted,
            call_ns=b - a,
        )

    def submit(self, target, phase):
        assert type(target) is int and target in (0, 1350, 1500, 1650)
        if target == self.requested:
            return
        self.requested = target
        self.all.append(self.pool.submit(self._change, target, phase, ns()))

    def drain(self):
        rows = [f.result(timeout=10) for f in self.all]
        self.all = []
        return rows

    def close(self):
        try:
            self.submit(0, "cleanup")
            self.drain()
        finally:
            self.pool.shutdown()


def telemetry(rows):
    n = sum(r["n"] for r in rows)
    return dict(
        samples=n,
        c4_frac=sum(r["c4"] for r in rows) / n if n else None,
        sm_mhz=math.fsum(r["n"] * (r["sm"] or 0) for r in rows) / n if n else None,
        power_w=math.fsum(r["n"] * (r["mean_w"] or 0) for r in rows) / n if n else None,
        max_w=max(r["max_w"] for r in rows),
    )


def touch():
    if os.environ.get("LOCAL_RANK") == "0":
        Path("heartbeat").touch()

"""One host sequencer, live-gated delta vectors and a separate 50 Hz observer."""

import json
import threading
import os
import struct
import socket
from contextlib import contextmanager
from time import monotonic_ns as ns


def require(x, why):
    if not x:
        raise ValueError(why)


def line(f, v):
    print(json.dumps(v, allow_nan=False, separators=(",", ":")), file=f, flush=True)


class Sequencer:
    def __init__(self, update, allowed):
        self.update = update
        self.state = [0] * 8
        self.mode = None
        self.allowed = {0, *allowed}
        self.writes = 0
        self.locks = 0

    def change(self, rank, mode, val):
        require(
            type(rank) is int
            and 0 <= rank < 8
            and mode in ("local", "all")
            and self.mode in (None, mode),
            "invalid change",
        )
        self.mode = mode
        if mode == "local":
            target = self.state.copy()
            target[rank] = val
        else:
            require(
                rank == 0 and type(val) is list and len(val) == 8,
                "whole vector from rank zero",
            )
            target = val.copy()
        return self._apply(rank, target)

    def voted_group(self, ranks, mhz):
        # Only reachable after the service authenticated every member.
        require(
            self.mode in (None, "group")
            and type(ranks) is tuple
            and ranks
            and all(type(i) is int and 0 <= i < 8 for i in ranks)
            and tuple(sorted(set(ranks))) == ranks,
            "unregistered group",
        )
        self.mode = "group"
        target = self.state.copy()
        for i in ranks:
            target[i] = mhz
        return self._apply(ranks[0], target)

    def _apply(self, rank, target):
        require(
            all(type(x) is int and x in self.allowed for x in target),
            "rung not registered",
        )
        old = self.state
        changed = [g for g in range(8) if old[g] != target[g]]
        start = ns()
        if changed:
            self.state = None
            self.update(dict(enumerate(target)))
            self.state = target
        end = ns()
        locks = sum(target[g] > 0 for g in changed)
        self.writes += len(changed)
        self.locks += locks
        return dict(
            ok=True,
            rank=rank,
            targets=target,
            previous=old,
            changed=changed,
            clock_writes=len(changed),
            lock_writes=locks,
            begin_ns=start,
            end_ns=end,
            duration_ms=(end - start) / 1e6,
        )


@contextmanager
def service(path, pids, ctl, out):
    stop = threading.Event()
    errors = []
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
        (out / "clock.jsonl").open("x") as log,
    ):
        server.bind(str(path))
        server.listen(16)
        server.settimeout(0.2)

        def loop():
            try:
                while not stop.is_set():
                    try:
                        client, _ = server.accept()
                    except socket.timeout:
                        continue
                    with client:
                        client.settimeout(5)
                        pid, uid, _ = struct.unpack(
                            "3i",
                            client.getsockopt(
                                socket.SOL_SOCKET, socket.SO_PEERCRED, 12
                            ),
                        )
                        require(
                            uid == os.getuid() and os.getsid(pid) == os.getsid(0),
                            "foreign client",
                        )
                        rank, mode, val = json.loads(
                            client.makefile("rb").readline(512)
                        )
                        require(pids.get(rank) == pid, "rank mismatch")
                        ans = ctl.change(rank, mode, val)
                        line(log, ans)
                        client.sendall(json.dumps(ans).encode() + b"\n")
            except BaseException as e:
                errors.append(e)

        t = threading.Thread(target=loop, daemon=True)
        t.start()
        try:
            yield errors
        finally:
            stop.set()
            t.join(timeout=32)
            require(not t.is_alive(), "sequencer blocked")
            if errors:
                raise errors[0]


@contextmanager
def observe(dest):
    import pynvml as nv
    import gzip

    stop = threading.Event()
    errors = []
    nv.nvmlInit()
    try:
        handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(8)]
        with gzip.open(dest, "xt", compresslevel=1) as f:
            line(
                f,
                [
                    "mono_ns",
                    "per_gpu[sm_mhz,power_mw,clock_reason,energy_mj]",
                    "end_ns",
                ],
            )

            def poll():
                try:
                    due = ns()
                    while not stop.is_set():
                        begin = ns()
                        rows = [
                            [
                                nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM),
                                nv.nvmlDeviceGetPowerUsage(h),
                                int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h)),
                                nv.nvmlDeviceGetTotalEnergyConsumption(h),
                            ]
                            for h in handles
                        ]
                        line(f, [begin, rows, ns()])
                        due = max(due + 20_000_000, ns())
                        stop.wait(max(0, due - ns()) / 1e9)
                except BaseException as e:
                    errors.append(e)

            t = threading.Thread(target=poll, daemon=True)
            t.start()
            try:
                yield errors
            finally:
                stop.set()
                t.join(timeout=10)
                require(not t.is_alive(), "observer blocked")
                if errors:
                    raise errors[0]
    finally:
        nv.nvmlShutdown()


@contextmanager
def per_card(dest, period_ms=20):
    """Dedicated staggered workers. Cumulative energy stays on rank endpoints."""
    import gzip
    import pynvml as nv

    stop = threading.Event()
    lock = threading.Lock()
    errors = []
    period = int(period_ms * 1e6)
    nv.nvmlInit()
    try:
        handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(8)]
        with gzip.open(dest, "xt", compresslevel=1) as f:
            line(
                f,
                [
                    "rank",
                    "begin_ns",
                    "sm_mhz",
                    "sm_done_ns",
                    "power_mw",
                    "power_done_ns",
                    "reason",
                    "end_ns",
                ],
            )
            origin = ns() + 10_000_000

            def poll(rank):
                try:
                    due = origin + (rank * period) // 8
                    handle = handles[rank]
                    while not stop.wait(max(0, due - ns()) / 1e9):
                        start = ns()
                        sm = nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM)
                        a = ns()
                        power = nv.nvmlDeviceGetPowerUsage(handle)
                        b = ns()
                        reason = int(
                            nv.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
                        )
                        end = ns()
                        with lock:
                            line(f, [rank, start, sm, a, power, b, reason, end])
                        due += period * (1 + max(0, (end - due) // period))
                except BaseException as e:
                    errors.append(e)
                    stop.set()

            threads = [
                threading.Thread(target=poll, args=(i,), daemon=True) for i in range(8)
            ]
            for t in threads:
                t.start()
            try:
                yield errors
            finally:
                stop.set()
                for t in threads:
                    t.join(timeout=10)
                    require(not t.is_alive(), "stuck meter")
                if errors:
                    raise errors[0]
    finally:
        nv.nvmlShutdown()

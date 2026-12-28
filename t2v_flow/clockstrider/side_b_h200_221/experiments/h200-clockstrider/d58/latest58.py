"""Persistent, single-pending-slot NVML writer for new video applications."""

from pathlib import Path
import json
import threading
from time import monotonic_ns as ns

from io58 import Clock
from register import CLOCKS


class LatestClock:
    """Only an undispatched release before another lock may be coalesced.

    One CUDA producer and one CPU writer per physical GPU. A missed lock or
    required Boost transition fails the block after the meter closes. No
    driver calls, device waits, or file I/O while holding the condition.
    """

    def __init__(self, handle, nv, rank):
        self.handle, self.nv = handle, nv
        self.failure_file = Path(f"clock-failure-{rank:02d}.json")
        self.requested = 0
        self.cv = threading.Condition()
        self.all = []
        self.pending = None
        self.active = None
        self.records = []
        self.errors = []
        self.closed = False
        self.thread = threading.Thread(
            target=self._worker, name="nvml-latest", daemon=True
        )
        self.thread.start()

    def submit(self, target, phase):
        assert type(target) is int and target in CLOCKS
        # Include control-plane scheduling before acquiring the short CPU lock.
        submitted = ns()
        with self.cv:
            assert not self.closed
            if self.requested == target:
                # A Boost task in between forbids dropping its release.
                if not target and self.pending is not None:
                    self.pending["required"] = True
                return
            item = dict(target=target, phase=phase, submitted=submitted)
            old = self.pending
            if old is not None:
                if (
                    old["phase"] == "release"
                    and old["target"] == 0
                    and not old.get("required")
                    and target
                ):
                    item["superseded_reset"] = dict(
                        phase="release",
                        target=0,
                        submitted=old["submitted"],
                        replaced=submitted,
                        queue_ns=submitted - old["submitted"],
                    )
                else:
                    self.errors.append(
                        dict(reason="missed_required_request", old=old, new=item)
                    )
            self.pending = item
            self.requested = target
            self.all.append(item)
            self.cv.notify()

    def _worker(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.pending is not None or self.closed)
                if self.pending is None:
                    return
                item = self.active = self.pending
                self.pending = None
            try:
                row = Clock._change(
                    self, item["target"], item["phase"], item["submitted"]
                )
                if "superseded_reset" in item:
                    row["superseded_reset"] = item["superseded_reset"]
            except BaseException as exc:
                error = dict(
                    reason="nvml_failure", request=item, exception=repr(exc), at=ns()
                )
                with self.cv:
                    self.errors.append(error)
            else:
                with self.cv:
                    self.records.append(row)
            finally:
                with self.cv:
                    self.active = None
                    self.cv.notify_all()

    def drain(self):
        with self.cv:
            if not self.cv.wait_for(
                lambda: self.active is None and self.pending is None, timeout=10
            ):
                self.errors.append(
                    dict(
                        reason="driver_timeout",
                        active=self.active,
                        pending=self.pending,
                    )
                )
            rows, self.records = self.records, []
            problems, self.errors = self.errors, []
            requests, self.all = self.all, []
        if problems:
            if not self.failure_file.exists():
                with self.failure_file.open("x") as f:
                    json.dump(dict(requests=requests, calls=rows, errors=problems), f)
            raise RuntimeError(f"incomplete asynchronous clock commands: {problems}")
        assert len(rows) + sum("superseded_reset" in r for r in rows) == len(requests)
        return rows

    def close(self):
        try:
            self.submit(0, "cleanup")
            self.drain()
        finally:
            with self.cv:
                self.closed = True
                self.cv.notify()
            self.thread.join(timeout=10)
            if self.thread.is_alive():
                raise TimeoutError("NVML worker failed to exit")

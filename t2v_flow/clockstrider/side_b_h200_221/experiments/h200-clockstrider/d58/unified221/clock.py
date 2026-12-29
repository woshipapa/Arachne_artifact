"""One asynchronous NVML writer and one condition timer per device.

Only the original end-of-window audit can wait for the writer. A superseded
timer cannot unlock a subsequent command. All attempted operations get a
timestamped outcome, including a refused park while the queue is occupied.
"""

from threading import RLock
from time import monotonic_ns as ns

from io58 import Clock
from unified221.clockstrider_unified_r123 import PersistentUnlockTimer
from unified221.registry import DEVICE


class MeteredClock(Clock):
    def __init__(self, handle, nv):
        super().__init__(handle, nv)
        self.lock = RLock()
        self.due = None
        self.error = None
        self.parks = []
        self.decisions = []
        self.timer = PersistentUnlockTimer(self._fire)

    def _submit(self, target, phase):
        if type(target) is not int or target not in (*DEVICE.rungs, DEVICE.park_mhz):
            raise ValueError(target)
        if target == self.requested:
            return False
        self.requested = target
        self.all.append(self.pool.submit(self._change, target, phase, ns()))
        return True

    def _fire(self):
        with self.lock:
            try:
                # The timer releases its own condition before invoking us.
                # A stale callback racing a re-arm must see the NEW deadline.
                if self.due is None or ns() < self.due:
                    return
                self._release("timer")
            except BaseException as e:
                self.error = e

    def _release(self, trigger):
        assert self.due is not None and self.requested == DEVICE.park_mhz
        self.due = None
        self.timer.cancel()
        self.parks[-1].update(
            trigger=trigger, restore_submit_ns=ns(), release_index=len(self.all)
        )
        self._submit(0, "park-release-" + trigger)

    def submit(self, target, phase):
        with self.lock:
            if self.due is not None:
                self._release("early-arrival")
            return self._submit(target, phase)

    def quiescent(self):
        with self.lock:
            return self.due is None and (not self.all or self.all[-1].done())

    def park(self, record, label):
        with self.lock:
            if not record.get("park"):
                self.decisions.append(dict(label=label, **record))
                return False
            if not self.quiescent():
                self.decisions.append(
                    dict(label=label, park=False, reason="queue_not_quiescent")
                )
                return False
            assert (
                record["park_mhz"] == DEVICE.park_mhz
                and record["net_saved_j"] > record["switch_j"]
            )
            assert record["restore_after_ms"] > 0
            assert self._submit(DEVICE.park_mhz, "park-" + label)
            start = ns()
            delay = record["restore_after_ms"] / 1000
            self.due = start + int(delay * 1e9)
            gen = self.timer.schedule(delay)
            item = dict(
                record,
                label=label,
                start_ns=start,
                deadline_ns=self.due,
                generation=gen,
            )
            self.parks.append(item)
            self.decisions.append(item)
            return True

    def arrive(self, label):
        """No blocking on CUDA, the timer thread, futures or other ranks."""
        with self.lock:
            if not self.parks or self.parks[-1]["label"] != label:
                return
            item = self.parks[-1]
            item["arrived_ns"] = ns()
            if self.due is not None:
                self._release("early-arrival")

    def begin(self):
        with self.lock:
            assert (
                not self.all
                and not self.requested
                and self.due is None
                and self.error is None
            )
            self.parks = []
            self.decisions = []

    def drain(self):
        with self.lock:
            if self.due is not None:
                self._release("drain")
            pending = self.all
            self.all = []
        result = [r.result(timeout=10) for r in pending]
        if self.error is not None:
            raise RuntimeError("clock timer failed") from self.error
        return result

    def close(self):
        try:
            self.timer.close()
        finally:
            super().close()


def inspect_writes(rank, points):
    """Use only local times. No imputation outside a sampled interval."""
    writes = rank["writes"]
    end = rank["b"]
    errors = []
    for i, w in enumerate(writes):
        assert rank["a"] <= w["submitted"] <= w["start"] <= w["end"]
        assert w["queue_ns"] == w["start"] - w["submitted"]
        assert w["call_ns"] == w["end"] - w["start"]
        if i:
            assert writes[i - 1]["end"] <= w["start"]
        if w["end"] > end:
            errors.append("late_lock" if w["target"] else "late_release")
        if w["queue_ns"] > 5_000_000:
            errors.append("clock_queue_gt5")
        if not w["target"]:
            continue
        # Lower bound measured after this set returned and before the next
        # hardware call began. Never assign pre-return samples to this set.
        stop = min(end, writes[i + 1]["start"] if i + 1 < len(writes) else end)
        samples = [p for p in points if w["end"] <= p[0] < stop]
        hits = [x for x in samples if abs(x[1] - w["target"]) <= 15]
        dwell = sum(
            y[0] - x[0]
            for x, y in zip(samples, samples[1:])
            if max(abs(x[1] - w["target"]), abs(y[1] - w["target"])) <= 15
        )
        w.update(samples=len(samples), hits=len(hits), hit_span_ns=dwell)
        if not hits:
            errors.append("unobserved_set")
    assert not writes or not writes[-1]["target"]
    for park in rank["parking"]:
        if not park["park"]:
            continue
        release = writes[park["release_index"]]
        assert (
            release["submitted"] >= park["restore_submit_ns"] and not release["target"]
        )
        assert release["phase"] == "park-release-" + park["trigger"]
        if "arrived_ns" not in park or release["end"] > park["arrived_ns"]:
            errors.append("park_restore_after_arrival")
        if park["trigger"] != "timer":
            errors.append("park_early_arrival")
    from unified221.edge import inspect

    errors.extend(inspect(rank, points))
    return sorted(set(errors))

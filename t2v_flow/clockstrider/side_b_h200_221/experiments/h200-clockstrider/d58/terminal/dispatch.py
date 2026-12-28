"""An opt-in release on completed DiT recompute work. No extra CUDA waits.

A single host observer queries a non-timing marker. Only the existing clock
writer owns NVML. The original stream completion remains the fallback. The
observer never holds the condition while it queries a CUDA event.
"""

import threading
import time
from time import monotonic_ns as now
from dataclasses import dataclass

VERSION = "dit-terminal-quarter-v1"
POLL_S = 0.0005


def remaining(depth):
    assert type(depth) is int and depth in (30, 42, 60)
    return (depth + 3) // 4


@dataclass(eq=False)
class Marker:
    event: object
    clock: object
    target: int
    block: int
    visits: int = 0
    recorded: int = 0
    posted: int = 0
    decision: int = 0
    done: int = 0
    source: str = ""


class Terminal:
    """One marker per final local DiT in all five arms, including Boost."""

    def __init__(self, blocks, make_event, bind=lambda: None):
        self.depth = len(blocks)
        self.make_event = make_event
        self.bind = bind
        self.block = remaining(self.depth) - 1
        self.cv = threading.Condition()
        self.current = None
        self.error = None
        self.closed = False
        self.hook = blocks[self.block].register_forward_pre_hook(self.visit)
        self.worker = threading.Thread(
            target=self._loop, name="terminal-event", daemon=True
        )
        self.worker.start()

    def begin(self, clock, target):
        # Called by the rank thread after its real target has been submitted.
        event = self.make_event()
        with self.cv:
            self._check()
            assert self.current is None and clock.requested == target
            self.current = Marker(event, clock, target, self.block)

    def visit(self, module, inputs):
        pending = self.current
        if pending is None:
            return
        pending.visits += 1
        if pending.visits == 1:
            return
        assert pending.visits == 2
        pending.recorded = now()
        pending.event.record()
        with self.cv:
            assert self.current is pending
            pending.posted = now()
            self.cv.notify_all()

    @staticmethod
    def _submit(item, reason):
        assert not item.source and item.clock.requested == item.target
        item.source = reason
        item.decision = now()
        # A zero target takes the same observer path but emits no request.
        if item.target:
            item.clock.submit(0, "release")
        item.done = now()

    def _check(self):
        if self.error is not None:
            raise RuntimeError("terminal observer failed") from self.error
        assert not self.closed

    def _loop(self):
        try:
            self.bind()
            while True:
                with self.cv:
                    self.cv.wait_for(
                        lambda: self.closed
                        or (
                            self.current is not None
                            and self.current.posted
                            and not self.current.source
                        )
                    )
                    if self.closed:
                        return
                    marker = self.current
                completed = marker.event.query()
                with self.cv:
                    # The original phase may have completed or a new iteration
                    # may even be running. A stale result has no write authority.
                    if self.current is not marker or self.closed:
                        continue
                    if completed:
                        self._submit(marker, "marker")
                        self.cv.notify_all()
                        continue
                time.sleep(POLL_S)
        except BaseException as exc:
            with self.cv:
                self.error = exc
                self.cv.notify_all()

    def finish(self):
        # Invoke only after the original stream completion. No marker wait here.
        with self.cv:
            item = self.current
            assert item is not None
            if not item.source:
                self._submit(item, "phase_end")
            self.current = None
            self.cv.notify_all()
        self._check()
        assert item.visits == 2 and item.posted and not item.clock.requested
        return dict(
            version=VERSION,
            block=item.block,
            depth=self.depth,
            visits=item.visits,
            target=item.target,
            recorded=item.recorded,
            posted=item.posted,
            decision=item.decision,
            done=item.done,
            source=item.source,
        )

    def close(self):
        with self.cv:
            self.closed = True
            self.current = None
            self.cv.notify_all()
        self.hook.remove()
        self.worker.join(timeout=10)
        if self.worker.is_alive():
            raise TimeoutError("terminal observer shutdown")
        if self.error is not None:
            raise RuntimeError("terminal observer failed") from self.error


def create(net):
    import torch

    blocks = (
        list(net.mod)
        if net.model != "hunyuan_60l"
        else list(net.mod[0]) + list(net.mod[1])
    )
    assert len(blocks) == net.depth
    return Terminal(
        blocks,
        lambda: torch.cuda.Event(enable_timing=False),
        lambda: torch.cuda.set_device(net.dev),
    )

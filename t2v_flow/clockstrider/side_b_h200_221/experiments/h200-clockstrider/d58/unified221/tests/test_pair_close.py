"""A slow final observer must see both shared blocks before either owner closes."""

import sys
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, local

import pytest
from unified221 import pair_ops


def test_reader_lag_at_last_observation(monkeypatch):
    tls = local()
    blocks = set()
    after_read = Event()
    gate = Barrier(2, timeout=5)
    samples = {}

    class Transport:
        def begin_iteration(self, tasks):
            blocks.add(tls.rank)

        def schedule_prefetch(self, tasks):
            assert not tasks

        def end_iteration(self):
            return dict(pool_stats=dict(in_use=0))

        def close(self):
            blocks.remove(tls.rank)
            after_read.set()

    def pools():
        tls.reads += 1
        if tls.reads == 1:
            return set()
        if tls.rank == 4 and tls.reads == 9:
            assert after_read.wait(4)
        return blocks.copy()

    def barrier():
        if tls.rank == 1 and tls.reads == 9:
            after_read.set()
        gate.wait()

    def worker(rank):
        tls.rank = rank
        tls.reads = 0
        board = SimpleNamespace(start=lambda: None, stop=lambda: {"rank": rank})
        model = (None,) * 7
        rows = pair_ops.latent_trial(
            dict(shape=[1, 13, 352, 656], repeats=8),
            model,
            {"transport": {}},
            rank,
            None,
            board,
            lambda msg: [msg],
        )
        samples[rank] = [r["blocks"] for r in rows]

    fake = SimpleNamespace(pools=pools, runtime=lambda *args: Transport())
    monkeypatch.setitem(sys.modules, "handoff58", fake)
    monkeypatch.setattr(pair_ops, "touch", lambda: None)
    monkeypatch.setattr(pair_ops.dist, "barrier", barrier)
    monkeypatch.setattr(pair_ops.torch.cuda, "synchronize", lambda: None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, [1, 4]))
    assert samples == {1: [2] * 8, 4: [2] * 8}
    assert not blocks


def test_failure_before_all_observers_still_closes(monkeypatch):
    calls = []

    class Fail:
        def begin_iteration(self, tasks):
            raise RuntimeError("abort")

        def close(self):
            calls.append("closed")

    monkeypatch.setitem(
        sys.modules,
        "handoff58",
        SimpleNamespace(pools=lambda: [], runtime=lambda *args: Fail()),
    )
    monkeypatch.setattr(pair_ops, "touch", lambda: None)
    monkeypatch.setattr(
        pair_ops.dist, "barrier", lambda: pytest.fail("no join on failure")
    )
    with pytest.raises(RuntimeError, match="abort"):
        pair_ops.latent_trial(
            dict(shape=[1, 13, 352, 656], repeats=8),
            (None,) * 7,
            {"transport": {}},
            1,
            None,
            None,
            None,
        )
    assert calls == ["closed"]

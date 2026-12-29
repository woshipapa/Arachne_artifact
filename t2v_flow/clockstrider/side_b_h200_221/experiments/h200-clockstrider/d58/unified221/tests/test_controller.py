import threading
from time import monotonic_ns as ns

import pytest

from unified221.clock import MeteredClock, inspect_writes
from unified221.decision import key
from unified221.feedback import Feedback
from unified221.program import Program
from unified221.receipt import account
from unified221.replay import validate, inputs
from unified221.physics import profile


class NV:
    def __init__(self):
        self.restored = threading.Event()
        self.calls = []

    def nvmlDeviceSetGpuLockedClocks(self, h, f, k):
        assert h == 1 and f == k
        self.calls.append(f)

    def nvmlDeviceResetGpuLockedClocks(self, h):
        self.calls.append(0)
        self.restored.set()


def park_args(delay=20.0):
    return dict(
        park=True, park_mhz=900, net_saved_j=9.0, switch_j=1.5, restore_after_ms=delay
    )


def test_async_timer_and_receipt():
    nv = NV()
    clock = MeteredClock(1, nv)
    try:
        t0 = ns()
        clock.begin()
        assert clock.park(park_args(), "tail")
        assert nv.restored.wait(3.0)
        clock.arrive("tail")
        raw = dict(a=t0, b=ns(), writes=clock.drain(), parking=clock.decisions)
        assert nv.calls == [900, 0] and raw["parking"][0]["trigger"] == "timer"
        w = raw["writes"][0]
        assert "unobserved_set" in inspect_writes(raw, [])
        assert "unobserved_set" not in inspect_writes(raw, [[w["end"] + 1, 900]])
        raw["writes"][1]["end"] = raw["b"] + 1
        raw["writes"][1]["call_ns"] = raw["b"] + 1 - raw["writes"][1]["start"]
        assert "late_release" in inspect_writes(raw, [])
    finally:
        clock.close()


def test_timer_stale_callback():
    nv = NV()
    clock = MeteredClock(1, nv)
    try:
        clock.begin()
        assert clock.park(park_args(20000), "old")
        clock.arrive("old")
        clock.submit(1350, "next")
        clock._fire()
        assert clock.requested == 1350
        clock.submit(0, "end")
        assert [w["target"] for w in clock.drain()] == [900, 0, 1350, 0]
        assert clock.park(park_args(20000), "new")
        clock._fire()
        assert clock.requested == 900
        clock.arrive("new")
        with pytest.raises(ValueError):
            clock.submit(1980, "invalid")
    finally:
        clock.close()


def test_refuse_busy_queue():
    nv = NV()
    wait = threading.Event()
    nv.nvmlDeviceSetGpuLockedClocks = lambda *_: wait.wait(5)
    clock = MeteredClock(1, nv)
    try:
        clock.submit(1500, "compute")
        assert not clock.park(park_args(), "denied")
        assert clock.decisions[0]["reason"] == "queue_not_quiescent"
        wait.set()
    finally:
        clock.close()


def toy(i, rank, ms):
    power = {f: [dict(alpha=0.2, gamma=1.7)] for f in [1650, 1500, 1350, 1200]}
    return dict(
        name="x" + str(i),
        args={"task_type": "VAE"},
        shape=[1, ms, 96, 96],
        slot=i,
        gpus=[rank],
        phys=profile(ms, ms * 0.65, 1, 0.0, 1850, 0.01, power),
        slack_ms=700,
        parents=[],
    )


def test_bridge_and_dag():
    tasks = [toy(0, 0, 1700), toy(1, 0, 49), toy(2, 0, 700), toy(3, 1, 3200)]
    tasks[0]["phys"]["anchor_ms"] = 1720.0
    tasks[2]["phys"]["anchor_ms"] = 900.0
    tasks[1]["parents"] = [0]
    tasks[2]["parents"] = [1]
    fb = Feedback(8, 80)
    p = Program(tasks, [1350, 0, 1500, 0], 0, fb, 140, True)
    assert p.actions == {1: "extended_bridge"} and p.targets[1] == 1500
    lower, d = p.tail_bound(100.0)
    assert lower == 0.0  # no known remaining shape after this rank finishes
    assert d["x1"] == d["x3"] == 0.0
    tasks[1]["slack_ms"] = 0
    assert not Program(tasks, [1350, 0, 1350, 0], 0, fb, 140, True).actions
    tasks[1]["slack_ms"] = 1000
    tasks[1]["phys"]["ms"] = 50.0
    assert not Program(tasks, [1350, 0, 1350, 0], 0, fb, 140, True).actions


def test_real_step_and_no_cross_clip_veto():
    tasks = [toy(0, 0, 1000), toy(1, 1, 3000)]
    fb = Feedback(8, 80)

    def rows(ts):
        return [
            dict(
                rank=i,
                b=int(1e6 * max(ts)),
                phases=[
                    dict(i=i, start=0, end=int(x * 1e6), a2a_ms=0, mean_sm_mhz=1840)
                ],
            )
            for i, x in enumerate(ts)
        ]

    for i in (10, 11):
        targets, c, decisions = fb.choose(tasks, [0, 0], i)
        assert targets == [0, 0] and c["feedback_evals"] == 2
        fb.observe(tasks, targets, rows([1000, 3000]), i, c)
    targets, c, d = fb.choose(tasks, [0, 0], 12)
    assert targets == [1650, 0] and c["step_downs"] == 1
    out = fb.observe(tasks, targets, rows([1005, 6000]), 12, c)
    assert out[0]["action"] == "ok"
    targets, c, d = fb.choose(tasks, [1650, 0], 13)
    assert c["phase_vetoes"] == 0
    fb.observe(tasks, targets, rows([1550, 3000]), 13, c)
    assert c["phase_vetoes"] == 1 and fb.loop.is_in_cooldown(key(tasks[0], targets[0]))
    targets, c, d = fb.choose(tasks, [targets[0], 0], 14)
    assert targets == [0, 0] and c["rollbacks"] == 1
    assert fb.estimate(dict(tasks[0], gpus=[3])) == fb.estimate(tasks[0])


def test_d49_unrelated_epochs():
    rows = [
        dict(
            rank=i,
            a=a,
            b=a + n,
            ns=n,
            mj=200 + i,
            events=[["active", a + 80]],
            writes=[],
        )
        for i, (a, n) in enumerate([(10000000000, 100), (300, 90)])
    ]
    raw = account(rows, 2)
    assert (
        raw["wall_ns"] == 100 and raw["board_mj"] == 401 and raw["bubble_gpu_ns"] == 40
    )
    assert raw["d49_ns"]["tail"] == 10
    assert raw["d49_ns"]["sync"] == 30
    rows[0]["d49_ns"]["active"] += 1
    with pytest.raises(AssertionError):
        account(rows, 2)




def test_only_awaited_dependencies_contribute_to_park():
    tasks = [toy(0, 0, 1400), toy(1, 1, 1200), toy(2, 0, 500), toy(3, 2, 2500)]
    for t in tasks:
        t["phys"]["anchor_ms"] = t["phys"]["ms"]
    tasks[1]["parents"] = [0]
    tasks[2]["parents"] = [0, 1]
    tasks[3]["parents"] = [2]
    p = Program(tasks, [0] * 4, 0, Feedback(8, 80), 140, True)
    assert p.tail_bound(0, before=0)[0] == 0
    assert p.tail_bound(100, before=2)[0] == pytest.approx(1200 * 0.99 - 100)
    assert p.tail_bound(100)[0] == pytest.approx(2500 * 0.99 - 100)
    assert p.tail_bound(3000)[0] == 0

import pytest
import torch
from unified221.edge import Boundary, enabled, inspect, support, MODE
from unified221.edge_trial import variant
from unified221.gradient import HostGrads


@pytest.mark.parametrize("target", [0, 1350])
@pytest.mark.parametrize("ready", [True, False])
def test_existing_d2h_is_the_only_anchor(target, ready):
    net = torch.nn.Linear(8, 16, dtype=torch.bfloat16)
    host = HostGrads(net)
    calls = []

    class Signal:
        def record(self):
            calls.append("record")

        def query(self):
            calls.append("query")
            assert torch.all(host.host[0] == 1)
            return ready

    class Plan:
        local = [2, 4]
        targets = {4: target}
        lookahead = 0

        def after(self, writer, i, next_i):
            assert (i, next_i) == (4, None)
            if self.targets[i]:
                writer.append("submit")
                self.lookahead += 1

    marker = Boundary(Plan(), calls, 4, Signal())
    with pytest.raises(AssertionError):
        marker.after_copy(5)
    for x in net.parameters():
        x.grad = torch.ones_like(x)
    marker.backward_enqueued()
    n = host.flush(marker)
    assert calls == ["record", "query"] + (["submit"] if target and ready else [])
    receipt = marker.finish()
    assert receipt["requested"] == bool(ready and target)
    assert receipt["copied"] == 8 * 16 * 2 and receipt["copied"] < n["payload_bytes"]
    assert calls.count("submit") == int(bool(target))
    assert all(x.grad is None for x in net.parameters())
    with pytest.raises(AssertionError):
        marker.after_copy(32)


def test_locked_terminal_uses_complete_cpu_interval_and_never_fills_gaps():
    points = [[t * 10**6, 1350] for t in [0, 10, 20, 70, 130, 140, 150, 160, 170, 180]]
    assert support(points, 9 * 10**6, 175 * 10**6, 1, 200 * 10**6, 1350) == 100 * 10**6
    p = dict(
        i=5,
        start=0,
        end=200 * 10**6,
        target=1350,
        gradient=dict(payload_bytes=100),
        release_edge=dict(
            index=5,
            expected=1350,
            following=0,
            enqueued=155 * 10**6,
            check=158 * 10**6,
            queried=160 * 10**6,
            copied=40,
            ready=True,
            posted=177 * 10**6,
            requested=True,
        ),
    )
    r = dict(
        b=203 * 10**6,
        phases=[p],
        writes=[
            dict(phase="5", target=1350, end=9 * 10**6),
            dict(phase="upshift-5", target=0, submitted=175 * 10**6, end=190 * 10**6),
        ],
    )
    assert not inspect(r, points)
    assert p["release_edge"]["observed_ns"] == 100 * 10**6
    assert not inspect(r, points)
    with pytest.raises(AssertionError):
        inspect(r, points[2:])
    del p["release_edge"]["observed_ns"]
    assert inspect(r, points[2:]) == ["terminal_coverage_lt_half"]
    assert support(points[:1], 0, 99, 1, 100, 1350) == 0


def test_trial_never_rewrites_its_parent():
    a = dict(
        kind="video",
        world=8,
        model="wan21_1_3b",
        domain="360p",
        scheme="five",
        provenance=dict(pilot="c123w360"),
        chronology=dict(schedule=[0, 1]),
        records=[[0, 1]],
    )
    b = variant(a, "sha0", "sha1", "sha2")
    assert not enabled(a) and enabled(b)
    assert b["chronology"].pop("release_edge")["mode"] == MODE and a == b
    with pytest.raises(AssertionError):
        variant(dict(a, world=16), "sha0", "sha1", "sha2")


def test_direct_edge_pinned_time_does_not_mutate_original():
    from unified221.edge_trial import DIRECT_TRIAL
    from unified221.feedback import Feedback
    from unified221.registry import DEVICE
    from unified221.calibration import TAG
    from unified221.program import Program
    from time import monotonic_ns

    parent = dict(
        kind="video",
        world=8,
        model="wan21_1_3b",
        domain="360p",
        scheme="five",
        direct=dict(version=TAG, parent="a" * 64, protocol="b" * 64, mhz=[1050, 900]),
        provenance=dict(pilot="c123dw360", idle_w=80.0),
        chronology={},
    )
    trial = variant(parent, "record", "original", "sha", DIRECT_TRIAL)
    assert not enabled(parent) and enabled(trial)
    ctrl = Feedback.for_plan(trial)
    assert ctrl.policy.dev.restore_lead_ms == 120.0
    assert (
        DEVICE.restore_lead_ms
        == Feedback.for_plan(parent).policy.dev.restore_lead_ms
        == 80.0
    )

    class Probe:
        def park(self, f, l):
            return f

        def quiescent(self):
            return True

    pr = Program([], [], 0, ctrl, 250.0, True)
    for dt in (700, 1000):
        pr.tail_bound = lambda *a: (dt, {})
        res = pr.park(Probe(), "dp", monotonic_ns(), flex=True)
        assert res["park"] == (dt == 1000)
        assert res["effective_park_ms"] == dt * 0.90 - 120 - 30
        assert res["restore_after_ms"] == 0.9 * dt - 120
    trial["chronology"]["release_edge"]["restore_lead_ms"] = 80.0
    with pytest.raises(AssertionError):
        Feedback.for_plan(trial)


def test_short_park_and_forged_deadline_rejected():
    from unified221.edge import verify_park

    p = dict(
        park=True,
        restore_lead_ms=120.0,
        min_lock_phase_ms=500.0,
        predicted_wait_ms=1000.0,
        restore_after_ms=780.0,
        effective_park_ms=750.0,
        start_ns=1000,
        deadline_ns=780001000,
    )
    verify_park(p)
    for name, v in (
        ("restore_lead_ms", 80.0),
        ("effective_park_ms", 400.0),
        ("deadline_ns", 780001001),
    ):
        with pytest.raises(AssertionError):
            verify_park(dict(p, **{name: v}))

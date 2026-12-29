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

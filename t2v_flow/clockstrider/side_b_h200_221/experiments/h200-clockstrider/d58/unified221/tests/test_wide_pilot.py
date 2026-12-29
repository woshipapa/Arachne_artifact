from copy import deepcopy

import pytest

from unified221 import wide_pilot as guard


def example():
    return dict(
        kind="video-pilot",
        world=16,
        pair2=dict(operators="op123d", channels=16),
        menu=[[1, 1], [12, 1]],
        grid=[dict(op=k, sp=12, target=0, split="fit") for k in ("VAE", "DIT")],
    )


@pytest.mark.parametrize(
    "change",
    [{"kind": "video"}, {"world": 8}, {"grid": [dict(sp=6)]}, {"kind": "flexpilot"}],
)
def test_narrow_no_change(change):
    plan = dict(example(), **change)
    assert guard.default_minutes(plan) == 10
    assert guard.before(plan, 0, None) is None
    guard.after(plan, 0, None, None)


def test_waiters_and_unchanged_source(monkeypatch):
    plan = example()
    original = deepcopy(plan)
    seen = []

    def observer(rank, gather, minimum, previous=None):
        seen.append((rank, minimum, previous))
        return {"link": 1}

    monkeypatch.setattr(guard.peer_liveness, "audit", observer)
    assert guard.default_minutes(plan) == 30
    for rank in (0, 8, 12, 15):
        h = guard.before(plan, rank, None)
        guard.after(plan, rank, None, h)
        assert seen[-2:] == [(rank, 17, None), (rank, 17, h)]
    assert plan == original


def test_refuse_wrong_anchors_and_missing_endpoints():
    for key, value in (
        ("sp", 16),
        ("target", 900),
        ("split", "held"),
        ("op", "unknown"),
    ):
        plan = example()
        plan["grid"][0][key] = value
        with pytest.raises(AssertionError):
            guard.default_minutes(plan)
    with pytest.raises(AssertionError):
        guard.after(example(), 0, None, None)

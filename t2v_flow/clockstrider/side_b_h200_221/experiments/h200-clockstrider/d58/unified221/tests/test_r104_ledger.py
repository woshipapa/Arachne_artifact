"""Controlled fixtures for exact per-direction SP2 transport and uncapped NVML."""

from copy import deepcopy
from statistics import mean

import pytest

from diagnostics.r104_ledger import wire, points
from register import micros
from unified221.pair_matched import payload


def pair_and_record(method, world):
    p = micros(world)["pairs"][0]
    u = method == "ulysses"
    ranks = [{} for _ in range(world)]
    row = dict(
        arm=method,
        sp=2,
        u=2 if u else 1,
        r=1 if u else 2,
        flops=p["flops"],
        FLOP_r=1,
        gang=p["ranks"],
        target=0,
        targets_mhz=[0, 0],
        peak_gib=2,
        a2a_ms=0.75 if u else 0,
        ring_ms=0 if u else 1.5,
        cell=p["model"] + "/" + p["res"],
        rank_records=ranks,
    )
    if world == 16:
        row["wire"] = payload(p, method, 3)
    for index in p["ranks"]:
        ranks[index].update(
            peak_bytes=2**31, a2a_ms=row["a2a_ms"], ring_ms=row["ring_ms"]
        )
        if world == 16:
            ranks[index]["transport"] = deepcopy(row["wire"])
    return p, row


@pytest.mark.parametrize("method", ["ulysses", "ring"])
@pytest.mark.parametrize("world", [8, 16])
def test_r104_observed_geometry_and_path(method, world):
    p, x = pair_and_record(method, world)
    assert wire(p, method, 3, x) == x.get("wire", {})
    for k, v in (
        ("sp", 5),
        ("u", 0),
        ("r", 0),
        ("flops", 1),
        ("targets_mhz", [0, 1500]),
        ("peak_gib", 0),
    ):
        with pytest.raises(AssertionError):
            wire(p, method, 3, {**x, k: v})
    x["rank_records"][p["ranks"][-1]][
        "ring_ms" if method == "ulysses" else "a2a_ms"
    ] = 0.1
    with pytest.raises(AssertionError):
        wire(p, method, 3, x)


@pytest.mark.parametrize("key", ["bytes", "calls", "channels"])
@pytest.mark.parametrize("replicas", [1, 2, 3])
def test_equal_but_wrong_wire_is_not_accepted(key, replicas):
    p, x = pair_and_record("ring", 16)
    entries = [x["rank_records"][i]["transport"] for i in p["ranks"]] + [x["wire"]]
    for e in entries[:replicas]:
        e[key] += 1
    with pytest.raises(AssertionError):
        wire(p, "ring", 3, x)


def test_r104_exact_window_c4_and_power_limit_are_independent():
    v = [
        [8, 1980, 800000, 4],
        [9, 1980, 700000, 0],
        [10, 1950, 680820, 5],
        [12, 1920, 700001, 0],
        [13, 1920, 760000, 4],
    ]
    r = dict(a=9, b=12, pre=8, post=13, e0=9, e1=16, i=0, points=v)
    t = dict(
        i=0,
        a=9,
        b=12,
        ns=3,
        meter_ns=[1, 1],
        mj=7,
        sm=1950,
        n=3,
        c4=1,
        mean_w=mean([700000, 680820, 700001]) / 1000,
        max_w=700.001,
    )
    assert points(t, r, 0) == 1
    for k, v in (
        ("n", 5),
        ("c4", 2),
        ("mj", 0),
        ("ns", 4),
        ("max_w", 700),
        ("sm", 1951),
    ):
        with pytest.raises(AssertionError):
            points({**t, k: v}, r, 0)

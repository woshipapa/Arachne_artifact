"""CPU invariants for the registered PAIR-2 two-tier controls."""

from copy import deepcopy
import pytest

from link58 import bytes_per_direction
from register import VIDEO, read
from plan58 import base_dir, EXP
from unified221.pair_contract import (
    schedule,
    groups,
    direction,
    SHAPE,
    MODEL,
    SPLIT,
    LOCAL,
)
from unified221.pair_audit import residuals, layers, dp, handoff
from unified221.megatron_uniform_l2_portable_r123 import abba_order


def test_matrix():
    local = {0: [], 1: []}
    cross = []
    for g in groups():
        assert g == sorted(set(g))
        b, f, h, w = SHAPE
        key = (MODEL, "360p", h, w, "DIT", b, f, len(g), 0)
        assert (
            bytes_per_direction(key, sum(k < 8 for k in g))
            == direction(g) * VIDEO[MODEL][0]
        )
        if direction(g):
            cross.append(len(g))
        else:
            local[g[0] // 8].append(len(g))
    assert tuple(cross) == SPLIT and all(tuple(v) == LOCAL for v in local.values())
    slots = schedule()
    assert len(slots) == 30
    assert [x["target"] for x in slots[-8:]] == [
        int(s == "Megatron_L2_DVFS") * 900 for i in range(4) for s in abba_order(i)
    ]
    assert [x["mib"] for x in slots if x["op"] == "allreduce"] == [64, 1024]


def test_directed_pairs():
    points = []
    for item in schedule():
        if item["op"] != "layer":
            continue
        g = item["gang"]
        volume = direction(g)
        n = item["repeats"]
        ms = 30.0 + volume / 1e5
        data = []
        for k in range(16):
            wire = None
            if volume and k in g:
                tx = volume // sum((k < 8) == (i < 8) for i in g)
                wire = dict(tx=tx, rx=tx, calls=6)
            parts = dict(
                micro=1,
                added_bytes=0,
                payload_bytes=45678,
                fwd_ms=2.0,
                bwd_ms=10.0,
                blocking_ns=10,
                a2a_calls=6 * int(len(g) > 1),
                a2a_ms=2 * int(len(g) > 1),
                wire=wire,
                ring_ms=0.0,
            )
            lane = dict(
                rank=k,
                ns=ms * 1e6 * n,
                mj=ms * n * 50,
                n=20,
                readings=[deepcopy(parts) for _ in range(n)] if k in g else [],
            )
            data.append(dict(lanes=[lane]))
        points.append(layers(item, data))
        if volume:
            data[0]["lanes"][0]["readings"][-1]["wire"]["tx"] += 1
            with pytest.raises(AssertionError):
                layers(item, data)
    x = residuals(points)
    assert all(r["ms_per_byte"] == pytest.approx(1e-5) for r in x)
    assert all(r["j_per_byte_rank"] == pytest.approx(5e-7) for r in x)
    with pytest.raises(AssertionError):
        residuals(points[3:])


def test_allreduce_and_real_bucket_sizes():
    for item in schedule():
        if item["op"] != "allreduce":
            continue
        q = item["bytes_per_direction"]
        lane = dict(
            ns=20_000_000,
            local_ns=1_000_000,
            tcp_ns=18_000_000,
            n=2,
            mj=250,
            tx=q // 8,
            rx=q // 8,
            bytes_per_direction=q,
            channels=4,
            buckets=1,
        )
        data = [dict(lanes=[deepcopy(lane) for _ in range(3)]) for _ in range(16)]
        assert dp(item, data)["tcp_ms"] == 18.0
        data[15]["lanes"][-1]["rx"] -= 1
        with pytest.raises(AssertionError):
            dp(item, data)


def test_handoff_content_and_pool():
    item = next(r for r in schedule() if r["op"] == "handoff")
    data = []
    for rank in range(16):
        role = "VAE" if rank in (0, 10) else "DIT" if rank in (8, 9, 2, 3) else None
        stats = dict(
            parallel_h2d_count=int(role == "DIT"),
            remote_publish_count=int(role == "VAE"),
            remote_get_count=int(role == "DIT"),
            prefetch_hits=int(role == "DIT"),
            bytes_transferred=2,
            pool_stats=dict(in_use=0),
        )
        lane = dict(
            sha256="b" * 64 if rank in (0, 8, 9) else "a" * 64,
            ns=5000000,
            latency_ns=2000000,
            mj=50,
            blocks=2,
            role=role,
            stats=stats,
            consumer=dict(a2a_calls=6, ring_ms=0),
        )
        data.append(dict(lanes=[deepcopy(lane) for _ in range(8)]))
    assert handoff(item, data)["blocks"] == [2, 2]
    for k, v in [("blocks", 3), ("sha256", "e" * 64)]:
        corrupt = deepcopy(data)
        corrupt[9]["lanes"][-1][k] = v
        with pytest.raises(AssertionError):
            handoff(item, corrupt)


def test_single_transport_charge_and_phase_split():
    from unified221.pair_prices import charge

    supported = dict(layer_pairs=[dict(sp=2, ms_per_byte=1e-5, j_per_byte_rank=2e-7)])
    full = dict(points=[1], ms_per_byte=7e-6, j_per_byte_rank=4e-9)
    key = MODEL, "360p", 352, 656, "DIT", 1, 13, 2, 0
    for left in [0, 2]:
        assert charge((421, 42), supported, full, key, left) == (421, 42)
    q = bytes_per_direction(key, 1)
    assert charge((421, 42), supported, full, key, 1) == (
        421 + 1e-5 * q,
        42 + 2e-7 * q * 2,
    )
    long = (*key[:-2], 16, 0)
    q = bytes_per_direction(long, 8)
    assert charge((421, 42), supported, full, long, 8) == (
        421 + 7e-6 * q,
        42 + 4e-9 * q * 16,
    )
    with pytest.raises(AssertionError):
        charge((421, 42), supported, dict(full, points=[]), long, 8)
    with pytest.raises(ValueError):
        charge((421, 42), dict(layer_pairs=[]), full, key, 1)


def test_common_dp_buckets_and_wait_budget():
    from unified221.pair_prices import gradient_charge, measured_wait
    from unified221.registry import DEVICE

    def panel(m):
        return dict(mib=m, ms=2 * m, total_j=4 * m, local_ms=0.25 * m, tcp_ms=1.75 * m)

    allreduce = [panel(64), panel(1024)]
    for size in (32, 64, 512, 1024, 2050, 13824):
        p = gradient_charge(size * 2**19, allreduce)
        assert p["bytes_per_direction"] == size * 2**20
        assert p["buckets"] == (size + 1023) // 1024
        assert p["ms"] == 2 * size and p["total_j"] == 4 * size
    with pytest.raises(AssertionError):
        gradient_charge(2049, allreduce)
    for flags in [[], [1]]:
        gain = 0.0 if flags else 60.0
        base = DEVICE.park_w
        link = dict(
            barrier=dict(flags=flags, wait_equivalent_w=base + gain, net_w=gain)
        )
        video = dict(wait_w=199.0)
        measured_wait(video, link)
        assert video == dict(wait_w=base + gain, service_wait_w=199.0)
        flex = dict(wait_w=base + 19.0, barrier=dict(wait_equivalent_w=base + 19.0))
        measured_wait(flex, link)
        assert flex["wait_w"] == base + min(19.0, gain)

"""Audit grouped meters while retaining independent per-call and legacy evidence."""

from copy import deepcopy

import pytest

from unified221.pair_audit import dp
from unified221.pair_contract import schedule


def test_only_the_short_collective_changes():
    legacy, grouped = schedule(), schedule(grouped=True)
    assert len(legacy) == len(grouped) == 30
    assert grouped[19].pop("calls_per_window") == 8
    assert grouped == legacy
    assert legacy[19]["mib"] == 64 and legacy[20]["mib"] == 1024


def case():
    plan = schedule(grouped=True)[19]
    size = 64 * 2**20
    records = []
    for rank in range(16):
        windows = []
        for j in range(3):
            start = 10**12 + j * 10**9
            calls = []
            for k in range(8):
                t = start + k * 50_000_000
                calls.append(
                    dict(
                        start=t,
                        local_end=t + 1_000_000,
                        end=t + 50_000_000,
                        channels=4,
                        tx=size // 8,
                        rx=size // 8,
                        buckets=1,
                        leader=True,
                        bytes_per_direction=size,
                        elements=size // 2,
                        verified_sum=120 + 16 * (1 + 8 * j + k),
                    )
                )
            windows.append(
                dict(
                    rank=rank,
                    a=start,
                    b=start + 401_000_000,
                    ns=401_000_000,
                    local_ns=8_000_000,
                    tcp_ns=392_000_000,
                    mj=48000,
                    n=20,
                    calls=calls,
                )
            )
        records.append(dict(rank=rank, lanes=windows))
    return plan, records


def test_normalization_keeps_whole_window_energy():
    item, records = case()
    result = dp(item, records)
    assert result["ms"] == 50.125 and result["local_ms"] == 1 and result["tcp_ms"] == 49
    assert result["total_j"] == 96 and len(result["windows"]) == 3
    for w in result["windows"]:
        assert w["mj"] == 768000 and w["directed_bytes"] == 8 * 64 * 2**20
        assert w["call_max_ns"] == [50_000_000] * 8


@pytest.mark.parametrize(
    "field", ["n", "mj", "ns", "local_ns", "tcp_ns", "a", "b", "calls"]
)
def test_missing_or_zero_window_is_never_repaired(field):
    item, records = case()
    r = records[15]["lanes"][1]
    r[field] = [] if field == "calls" else 0
    with pytest.raises(AssertionError):
        dp(item, records)


@pytest.mark.parametrize(
    "field",
    [
        "start",
        "local_end",
        "end",
        "verified_sum",
        "bytes_per_direction",
        "elements",
        "channels",
        "leader",
        "buckets",
        "tx",
        "rx",
    ],
)
def test_every_inner_receipt_is_required(field):
    item, records = case()
    records[8]["lanes"][2]["calls"][4][field] = 0
    with pytest.raises(AssertionError):
        dp(item, records)


def test_overlapping_and_reused_calls_are_rejected():
    item, records = case()
    calls = records[0]["lanes"][0]["calls"]
    calls[2] = deepcopy(calls[1])
    calls[2]["verified_sum"] += 16
    with pytest.raises(AssertionError):
        dp(item, records)
    wrong = deepcopy(item)
    wrong["calls_per_window"] = 7
    with pytest.raises(AssertionError):
        dp(wrong, records)

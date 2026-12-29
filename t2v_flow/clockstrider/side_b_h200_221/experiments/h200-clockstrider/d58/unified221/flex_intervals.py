"""Shared barrier tariff for video execution and isolated link evidence."""

def wait_price(trials, world):
    """Both orderings must have positive savings. Missing evidence cannot enable parking."""
    from statistics import median
    from unified221.megatron_uniform_l2_portable_r123 import abba_order
    from unified221.registry import DEVICE

    assert len(trials) == 8
    by_order = {0: [], 1: []}
    observed = {}
    flags = []
    for i, item in enumerate(trials):
        assert item["pair"] == i // 2 and item["arm"] == abba_order(i // 2)[i % 2]
        assert len(item["lanes"]) == world
        for rank, r in enumerate(item["lanes"]):
            assert rank == r["rank"]
            target = (
                DEVICE.park_mhz if rank and item["arm"] == "Megatron_L2_DVFS" else 0
            )
            assert target == r["target"]
            assert [w["target"] for w in r["writes"]] == ([target, 0] if target else [])
            assert r["pre"] <= r["a"] < r["b"] <= r["post"]
            if target:
                start, end = r["writes"]
                assert start["end"] <= r["pre"] < r["post"] <= end["submitted"]
                if max(w["queue_ns"] for w in r["writes"]) > 5_000_000:
                    flags.append([i, rank, "clock_queue_gt5"])
            if rank == 0:
                continue
            pts = r["points"]
            assert all(r["a"] <= p[0] <= r["b"] for p in pts)
            if not pts or r["e1"] <= r["e0"]:
                flags.append([i, rank, "missing_meter"])
            elif target and not any(abs(p[1] - target) <= 15 for p in pts):
                flags.append([i, rank, "unobserved_park"])
            else:
                observed[rank, i // 2, target] = (
                    (r["e1"] - r["e0"]) * 1e6 / (r["b"] - r["a"])
                )
    for j in range(4):
        for rank in range(1, world):
            if (rank, j, 0) in observed and (rank, j, DEVICE.park_mhz) in observed:
                by_order[int(abba_order(j)[0] == "Megatron_L2_DVFS")].append(
                    observed[rank, j, 0] - observed[rank, j, DEVICE.park_mhz]
                )
    gain = [median(rows) if rows else None for rows in by_order.values()]
    lower = 0.0 if flags else max(0.0, min(gain))
    return dict(
        order_gains_w=gain,
        paired=sum(map(len, by_order.values())),
        flags=flags,
        net_w=lower,
        wait_equivalent_w=DEVICE.park_w + lower,
    )

# Pure functions to check an R104 row and its raw meter.

import statistics

from unified221.pair_matched import payload

def wire(pair, method, repeats, row):
    """A byte count shared by both ranks is insufficient without the shape and call counts."""
    assert method in ("ulysses", "ring") and row["arm"] == method
    u = method == "ulysses"
    assert (row["sp"], row["u"], row["r"]) == (2, 1 + int(u), 2 - int(u))
    assert row["FLOP_r"] == 1 and row["flops"] == pair["flops"]
    assert row["gang"] == pair["ranks"] and row["target"] == pair["target"]
    assert row["cell"] == pair["model"] + "/" + pair["res"]
    assert row["targets_mhz"] == [pair["target"]] * 2
    lanes = [row["rank_records"][r] for r in pair["ranks"]]
    assert row["peak_gib"] == max(r["peak_bytes"] for r in lanes) / 2**30 > 0
    for kind, present in (("a2a_ms", u), ("ring_ms", not u)):
        assert all((r[kind] > 0 if present else r[kind] == 0) for r in lanes)
        assert row[kind] == max(r[kind] for r in lanes)
    if pair["ranks"] == [0, 8]:
        expected = payload(pair, method, repeats)
        assert row["wire"] == expected
        assert all(r["transport"] == expected for r in lanes)
        return expected
    assert pair["ranks"] == [0, 1]
    assert "wire" not in row and all(not r.get("transport") for r in lanes)
    return {}

def points(layer, raw, i):
    """The registered 700 W limit and the NVML 0x4 bit are independent observations."""
    assert layer["i"] == raw["i"] == i
    a, b = raw["a"], raw["b"]
    assert raw["pre"] <= a < b <= raw["post"]
    assert [a - raw["pre"], raw["post"] - b] == layer["meter_ns"]
    assert (a, b, b - a) == (layer["a"], layer["b"], layer["ns"])
    assert raw["e1"] - raw["e0"] == layer["mj"] > 0
    v = [q for q in raw["points"] if a <= q[0] <= b]
    assert len(v) == layer["n"] > 0
    assert all(x[0] <= y[0] for x, y in zip(v, v[1:]))
    assert layer["c4"] == sum(bool(q[3] & 4) for q in v)
    assert layer["max_w"] == max(q[2] for q in v) / 1000
    assert layer["mean_w"] == statistics.mean(q[2] for q in v) / 1000
    assert layer["sm"] == statistics.mean(q[1] for q in v)
    return sum(q[2] > 700000 for q in v)

"""Reconstruct actual B300 transition latencies from signed receipts and SM readbacks."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from audit205_b300 import ROOT, EXP, main, lines, check

WIDTHS = {"flex": tuple(range(1, 9)), "video": (1, 2, 3, 4, 6, 8)}
RUNGS = (1350, 1500, 1650, 1800)


def detect(series, begin, end, target):
    # Require two consecutive SM confirmations. Bound onset by completion of
    # the first confirmed read, not the centre of a guessed sampling interval.
    idx = bisect_left(series, (begin,))
    first = None
    while idx < len(series):
        t, sm, done = series[idx]
        if done >= end:
            break
        hit = abs(sm - target) <= 30 if target else sm >= 1905
        if hit and first is not None:
            return first
        first = done if hit else None
        idx += 1
    return None


def summarize(direction):
    values = [r["effective_ms"] for r in direction]
    return dict(
        n=len(direction),
        failures=values.count(None),
        median_ms=None if None in values else median(values),
        max_ms=None if None in values else max(values),
        p95_ms=None
        if None in values
        else sorted(values)[math.ceil(0.95 * len(values)) - 1],
        post_misses=sum(x["outside"] for r in direction for x in r["post"]),
        post_samples=sum(x["samples"] for r in direction for x in r["post"]),
        median_by_pass_ms={
            k: median(r["rpc_ms"] for r in direction if r["order"] == k)
            for k in ("forward", "reverse")
        },
        rpc_median_ms=median(r["rpc_ms"] for r in direction),
    )


def check_pair(p, data, spec, direction):
    lock = direction == "lock"
    freq = spec["mhz"] if lock else 0
    host = p["host"]
    q = host["receipt"]
    begin, ret = host["submitted_ns"], host["returned_ns"]
    check(
        begin <= host["entered_ns"] <= q["begin_ns"] <= q["end_ns"] <= ret,
        "transition time order",
    )
    check(
        q["targets"] == [freq if i in spec["ranks"] else 0 for i in range(8)]
        and q["changed"] == spec["ranks"],
        "transition mismatch",
    )
    check(len(p["devices"]) == 8, "rank coverage")
    read, post, skew = [], [], []
    for rank, row in enumerate(p["devices"]):
        check(
            rank == row["rank"]
            and row["end_ns"] - row["begin_ns"] >= 1_500_000_000
            and row["iterations"] > 0
            and row["sm_mhz"] > 0,
            "short load",
        )
        if rank in spec["ranks"]:
            trace = data[rank]
            stop = row["end_ns"]
            hit = detect(trace, q["begin_ns"], stop, freq)
            read.append(hit)
            idx = bisect_left(trace, (q["begin_ns"],))
            skew.append((trace[idx][0] - q["begin_ns"]) / 1e6)
            seg = trace[bisect_left(trace, (hit or ret,)) : bisect_left(trace, (stop,))]
            post.append(
                dict(
                    rank=rank,
                    samples=len(seg),
                    outside=sum(
                        abs(s - freq) > 30 if freq else s < 1905 for _, s, _ in seg
                    ),
                    min_sm=min((s for _, s, _ in seg), default=None),
                    temp_c=row["temperature"],
                    throttle_end=row["throttle"],
                )
            )
    effective = None if None in read else (max([ret, *read]) - begin) / 1e6
    return dict(
        direction=direction,
        **spec,
        submit_ns=begin,
        returned_ns=ret,
        readback_ns=read,
        first_poll_spread_ms=max(skew) - min(skew),
        post=post,
        rpc_ms=(ret - begin) / 1e6,
        effective_ms=effective,
        queue_ms=(q["begin_ns"] - begin) / 1e6,
    )


def compute(prices):
    result = {}
    for mode, widths in WIDTHS.items():
        envelope = 15
        sub = {}
        for width in widths:
            lock, reset = (summarize(prices[mode, width, d]) for d in ("lock", "reset"))
            check(lock["n"] == reset["n"] == 8, "need all four rungs both directions")
            good = not lock["failures"] and not reset["failures"]
            if good:
                envelope = max(
                    envelope,
                    math.ceil(lock["median_ms"]),
                    math.ceil(reset["median_ms"]),
                )
            sub[str(width)] = dict(
                lock=lock, reset=reset, switch_ms=envelope if good else None
            )
        result[mode] = sub
    return result


def verify(n, meter):
    report = main(n)
    check(
        report["worker"] == "arachne/switch_probe.py" and report["node_rc"] == 0,
        "worker",
    )
    raw = ROOT / "results" / EXP / f"run-{n}" / "artifacts/outputs"
    meta = ROOT / "docs/research/checks/cs114" / f"205-{n}"
    digest = sha256(meter.read_bytes()).hexdigest()
    check(
        [
            a.split()[0]
            for a in (meta / "RAW_SHA256SUMS").read_text().splitlines()
            if a.endswith("/nvml.jsonl.gz")
        ]
        == [digest],
        "meter provenance",
    )
    data = [[] for _ in range(8)]
    with gzip.open(meter) as f:
        check(json.loads(next(f))[0] == "rank", "sensor format")
        for r, start, mhz, a, mw, b, mask, end in map(json.loads, f):
            check(
                0 <= r < 8 and start <= a <= b <= end and mhz > 0 and mw >= 0,
                "sensor order",
            )
            check(not data[r] or data[r][-1][0] < start, "stale meter")
            data[r].append((start, mhz, a))
    log = lines(raw / "iter_progress.jsonl")
    header = log[0]
    check(
        header["kind"] == "header" and header["peers"] == [[True] * 8] * 8,
        "not one fully connected node",
    )
    pairs = [r for r in log if r["kind"] == "pair"]
    check(
        len(pairs) == 124
        and len(log) == 128
        and log[-1]["kind"] == "complete"
        and log[-1]["pairs"] == 124
        and log[-1]["reset_ack"],
        "incomplete",
    )
    expected, topology = [], {}
    for mode, widths in WIDTHS.items():
        groups = header["layouts"][mode]
        check(
            len(groups)
            == len(set(map(tuple, groups)))
            == (15 if mode == "flex" else 70),
            "layout mismatch",
        )
        (setup,) = [
            v["resources"] for v in log if v["kind"] == "setup" and v["mode"] == mode
        ]
        check(len(setup) == 8, "incomplete setup")
        for r, row in enumerate(setup):
            check(
                r == row["rank"]
                and row["pg_count"] == sum(r in g for g in groups)
                and row["a2a_bytes"] == 16777216
                and row["a2a_ms"] > 0,
                "COMM-2",
            )
        topology[mode] = dict(resources=setup, groups=len(groups))
        forward = []
        for i, freq in enumerate(RUNGS):
            for w in widths if i % 2 == 0 else widths[::-1]:
                forward.append(
                    dict(
                        mode=mode,
                        width=w,
                        mhz=freq,
                        ranks=sorted((2 * i + j) % 8 for j in range(w)),
                    )
                )
        expected.extend(dict(**z, load="stream", order="forward") for z in forward)
        expected.extend(
            dict(**z, load="stream", order="reverse") for z in reversed(forward)
        )
        expected.extend(
            dict(
                mode=mode,
                width=w,
                mhz=f,
                ranks=list(range(w)),
                load="gemm",
                order="shadow",
            )
            for f, w in [
                (1350, 1),
                (1350, 4),
                (1350, 8),
                (1650, 8),
                (1650, 4),
                (1650, 1),
            ]
        )
    rates = [(len(v) - 1) * 1e9 / (v[-1][0] - v[0][0]) for v in data]
    gaps = [max((b[0] - a[0]) / 1e6 for a, b in zip(v, v[1:])) for v in data]
    logq = [r for r in lines(raw / "clock.jsonl") if r["clock_writes"]]
    check(
        logq == [r[d]["host"]["receipt"] for r in pairs for d in ("lock", "reset")],
        "clock receipt pairing",
    )
    records, prices = [], defaultdict(list)
    for i, (r, s) in enumerate(zip(pairs, expected, strict=True), 1):
        check(
            r["index"] == i
            and r["spec"] == s
            and len(r["mJ"]) == 8
            and all(a < b for a, b in r["mJ"]),
            "pair order/energy",
        )
        for d in ("lock", "reset"):
            rec = check_pair(r[d], data, s, d)
            records.append(rec)
            if s["load"] == "stream":
                prices[s["mode"], s["width"], d].append(rec)
    profile = compute(prices)
    for rec in records:
        ref = profile[rec["mode"]][str(rec["width"])]["switch_ms"]
        rec["outside_median_charge"] = (
            ref is None or rec["effective_ms"] is None or rec["effective_ms"] > ref
        )
        rec["slow_rpc"] = ref is None or rec["rpc_ms"] > ref
    return dict(
        schema="switch.b300.r108.1",
        receipt=report,
        topology=topology,
        peers=header["peers"],
        video_nccl=header["env"],
        meter_sha256=digest,
        hz=rates,
        max_gap_ms=gaps,
        records=records,
        profile=profile,
        claim="Isolated transition cost only. Median onset incl. RPC and verified SM. No model result.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=int)
    p.add_argument("meter", type=Path, nargs="?")
    args = p.parse_args()
    print(
        json.dumps(
            verify(
                args.run,
                args.meter
                or ROOT
                / "docs/research/checks/cs114"
                / f"205-{args.run}"
                / "nvml.jsonl.gz",
            ),
            indent=2,
            allow_nan=False,
        )
    )

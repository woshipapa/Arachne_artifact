"""Bound the observed transition time from the existing signed per-GPU journal.

Take timestamps on the raw SM reads, not power reads. The left edge is
conservatively the start of the last non-matching SM query. The right edge is
the *first* matching query end, confirmed by the immediately following read.
An absent observation never becomes a time or a successful transition.
"""

from bisect import bisect_left
from collections import defaultdict
import gzip
import json
from statistics import median
from pathlib import Path
import argparse
from audit205_b300 import ROOT, EXP, load, digest, check
from audit205_cell import write
from audit205_switch import verify


def interval(samples, start, matched, target):
    i = bisect_left(samples, (matched,))
    while i > 0 and samples[i - 1][2] >= matched:
        i -= 1

    def hit(q):
        return abs(q[1] - target) <= 30 if target else q[1] >= 1905

    check(
        0 <= i < len(samples) - 1
        and samples[i][2] == matched
        and hit(samples[i])
        and hit(samples[i + 1]),
        "unconfirmed SM",
    )
    prior = next(
        (
            q
            for q in reversed(samples[max(0, i - 200) : i])
            if q[0] >= start and not hit(q)
        ),
        None,
    )
    return (prior[0] if prior else start), matched, samples[i + 1][2], prior is not None


def calc(n):
    r = ROOT / "results" / EXP / f"run-{n}"
    base = ROOT / "docs/research/checks/cs114" / f"205-{n}"
    meter = base / "nvml.jsonl.gz"
    doc = verify(n, meter)
    f = ROOT / "experiments" / EXP / "b300v58/profiles" / f"p{n}" / "switch.json"
    check(doc == load(f), "signed switch calibration drift")
    recovery = r / "clock_recovery.json"
    commands = iter(load(recovery)["turns"][-1]["scopes"][-1]["commands"])
    data = [[] for _ in range(8)]
    with gzip.open(meter) as stream:
        next(stream)
        for gpu, t, sm, end, *_ in map(json.loads, stream):
            data[gpu].append((t, sm, end))
    splits = defaultdict(list)
    records = []
    for q in doc["records"]:
        t = q["submit_ns"]
        ret = q["returned_ns"]
        is_lock = q["direction"] == "lock"
        expected = q["mhz"] if is_lock else 0
        ranks = []
        for rank, match in zip(q["ranks"], q["readback_ns"], strict=True):
            i, freq, a, b = next(commands)
            check(
                rank == i and freq == expected and t <= a <= b <= ret,
                "command alignment",
            )
            row = dict(
                rank=i,
                command_start_ns=a,
                command_end_ns=b,
                driver_ms=(b - a) / 1e6,
                dispatch_ms=(a - t) / 1e6,
            )
            if match is not None:
                left, right, second, prior = interval(data[i], t, match, expected)
                row.update(
                    last_miss_begin_ns=left if prior else None,
                    first_hit_end_ns=right,
                    second_hit_end_ns=second,
                    submit_lower_ms=(left - t) / 1e6,
                    submit_upper_ms=(right - t) / 1e6,
                    from_driver_lower_ms=max(0, left - a) / 1e6,
                    from_driver_upper_ms=max(0, right - a) / 1e6,
                    after_driver_lower_ms=max(0, left - b) / 1e6,
                    after_driver_upper_ms=max(0, right - b) / 1e6,
                    confirm_extra_ms=(second - right) / 1e6,
                )
            ranks.append(row)
        row = {
            k: q[k]
            for k in (
                "mode",
                "width",
                "direction",
                "order",
                "load",
                "mhz",
                "submit_ns",
                "returned_ns",
                "rpc_ms",
                "effective_ms",
            )
        }
        row.update(gpus=ranks, complete=all(x is not None for x in q["readback_ns"]))
        if row["complete"]:
            for k in (
                "submit_lower_ms",
                "submit_upper_ms",
                "from_driver_lower_ms",
                "from_driver_upper_ms",
                "after_driver_lower_ms",
                "after_driver_upper_ms",
                "driver_ms",
            ):
                row[k] = max(v[k] for v in ranks)
            check(
                row["effective_ms"] == max(row["rpc_ms"], row["submit_upper_ms"]),
                "timestamp mismatch",
            )
        if q["load"] == "stream":
            splits[q["mode"], q["width"], q["direction"]].append(row)
        records.append(row)
    check(next(commands, None) is None, "unused command")
    stats = {}
    for (mode, w, d), rows in sorted(splits.items()):
        check(len(rows) == 8 and all(q["complete"] for q in rows), "missing edge")
        values = {
            k: median(r[k] for r in rows)
            for k in (
                "rpc_ms",
                "effective_ms",
                "submit_lower_ms",
                "submit_upper_ms",
                "from_driver_lower_ms",
                "from_driver_upper_ms",
                "after_driver_lower_ms",
                "after_driver_upper_ms",
                "driver_ms",
            )
        }
        values["single_driver_ms"] = median(
            r["driver_ms"] for q in rows for r in q["gpus"]
        )
        values["first_to_second_ms"] = median(
            r["confirm_extra_ms"] for q in rows for r in q["gpus"]
        )
        stats.setdefault(mode, {}).setdefault(str(w), {})[d] = values
    return dict(
        run=n,
        code_sha=doc["receipt"]["sha"],
        meter_sha256=doc["meter_sha256"],
        recovery_sha256=digest(recovery.read_bytes()),
        profile_sha256=digest(f.read_bytes()),
        records=records,
        medians=stats,
        definition="Per-direction medians of width-wise maxima over eight forward and reverse STREAM requests. Observer bounds, not sub-sample estimates. Single driver and first to second medians are per device. GEMM is diagnostic only.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("number", type=int)
    p.add_argument("--out", required=True, type=Path)
    opt = p.parse_args()
    result = calc(opt.number)
    write(opt.out, result)
    for w, pair in result["medians"]["video"].items():
        for direction, z in pair.items():
            print(
                w,
                direction,
                *(
                    f"{z[k]:.2f}"
                    for k in (
                        "single_driver_ms",
                        "rpc_ms",
                        "from_driver_lower_ms",
                        "from_driver_upper_ms",
                        "submit_lower_ms",
                        "submit_upper_ms",
                        "effective_ms",
                    )
                ),
            )

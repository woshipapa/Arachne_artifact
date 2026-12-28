"""Disentangle command latency, a device cycle ramp and sampled SM readback.

Replays the *entire* clock journal and original 50 Hz evidence first.
No timing trace belongs to the BF16 model experiments. The STREAM profile
requires both sweeps, all four settings, all affected devices and both edges.
"""

import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import median
import sys
from audit205_b300 import ROOT, EXP, check, digest, lines, load
from audit205_cell import write
from settle205 import calc

sys.path.insert(0, str(ROOT / "experiments" / EXP / "b300v58/arachne"))
from phase_ticks import decode, POINTS, NS  # noqa: E402


def bracket(q):
    before, stamp, after = q
    check(0 < before < after and stamp > 0, "cross-clock marker")
    return before - stamp, after - stamp


def hit(v, target):
    return abs(v - target) <= 30 if target else v >= 1905


def measure(ticks, command, submitted, mhz, reset):
    check(ticks["ns"] == NS and ticks["n"] == POINTS, "sample grid")
    pairs = decode(ticks["dt_dc_zlib_b64"])
    (a, b), (x, y) = map(bracket, [ticks["before"], ticks["after"]])
    lo = min(a, x)
    up = max(b, y)
    check(
        ticks["before"][1] < pairs[0][0] < pairs[-1][0] < ticks["after"][1],
        "marker order",
    )
    target, prior = (0, mhz) if reset else (mhz, 0)
    start = command["command_start_ns"]
    periods = [
        (t + lo, u + up, u - t, (d - c) * 1000 / (u - t))
        for (t, c), (u, d) in zip(pairs, pairs[1:])
    ]

    def valid(k, f):
        i, j, length, sm = periods[k]
        return 0.99 * NS <= length <= 1.5 * NS and hit(sm, f)

    def consecutive(i, f):
        return valid(i, f) and valid(i + 1, f)

    before = any(
        end < start and begin >= start - 50 * NS and consecutive(i - 1, prior)
        for i, (begin, end, _, _) in enumerate(periods)
        if i
    )
    stable = next(
        (
            i
            for i, (t, _, _, _) in enumerate(periods[:-1])
            if t >= start and consecutive(i, target)
        ),
        None,
    )
    final = any(
        consecutive(i, target) for i in range(len(periods) - 6, len(periods) - 1)
    )
    issues = []
    if up - lo > 500000:
        issues.append("host_uncertainty")
    if not before:
        issues.append("prior")
    if stable is None:
        issues.append("no_pair")
    if not final:
        issues.append("end")
    admissible = not issues
    info = dict(
        rank=command["rank"],
        host_span_us=(up - lo) / 1e3,
        ok=admissible,
        issues=issues,
        confirmed_before=before,
        confirmed_end=final,
        first_pair=stable,
        trace_start_lower_ns=periods[0][0],
        trace_end_upper_ns=periods[-1][1],
        longest_interval_ms=max(p[2] for p in periods) / 1e6,
        first_10_median_mhz=median(p[3] for p in periods[:10]),
        last_10_median_mhz=median(p[3] for p in periods[-10:]),
        onset_ms=None,
        device_ms=None,
    )
    if stable is not None:
        endpoint = periods[stable][1]
        info.update(
            first_hit_upper_ns=endpoint,
            from_command_upper_ms=(endpoint - start) / 1e6,
            from_submit_upper_ms=(endpoint - submitted) / 1e6,
            post_intervals=len(periods) - stable,
            post_misses=sum(not valid(j, target) for j in range(stable, len(periods))),
        )
        if admissible:
            info["onset_ms"] = info["from_submit_upper_ms"]
            info["device_ms"] = info["from_command_upper_ms"]
    return info


def tariff(records):
    group = defaultdict(list)
    for q in records:
        if q["load"] == "stream":
            group[q["mode"], q["width"], q["direction"]].append(q)
    result = {}
    for mode in ["flex", "video"]:
        floors = {"lock": 15, "reset": 15}
        result[mode] = {}
        for w in range(1, 9) if mode == "flex" else (1, 2, 3, 4, 6, 8):
            values = {}
            for d in ("lock", "reset"):
                seq = group[mode, w, d]
                check(
                    len(seq) == 8
                    and {(p["mhz"], p["order"]) for p in seq}
                    == {
                        (m, o)
                        for m in [1350, 1500, 1650, 1800]
                        for o in ["forward", "reverse"]
                    },
                    "incomplete clock sweep",
                )
                failures = [q["index"] for q in seq if q["elapsed_ms"] is None]
                z = dict(n=len(seq), failures=failures, charge_ms=None)
                if not failures:
                    for field in [
                        "elapsed_ms",
                        "device_ms",
                        "rpc_ms",
                        "onset_ms",
                        "effective_ms",
                        "driver_ms",
                    ]:
                        z[field] = median(p[field] for p in seq)
                    z["max_ms"] = max(p["elapsed_ms"] for p in seq)
                    floors[d] = max(floors[d], math.ceil(z["elapsed_ms"]))
                    z["charge_ms"] = floors[d]
                values[d] = z
            result[mode][str(w)] = dict(
                **values,
                enabled=all(x["charge_ms"] is not None for x in values.values()),
            )
    return result


def audit(n):
    doc = calc(n)
    raw = ROOT / "results" / EXP / f"run-{n}" / "artifacts/outputs"
    event = raw / "iter_progress.jsonl"
    block = load(raw / "details.json")["block"]
    check(block["cycle_trace"] and "--cycle-trace" in block["argv"], "not signed")
    pairs = [r for r in lines(event) if r["kind"] == "pair"]
    trace = iter(doc.pop("records"))
    records = []
    for i, p in enumerate(pairs, 1):
        for d in ("lock", "reset"):
            row = next(trace)
            check(row["direction"] == d, "ordering")
            gpu = {}
            for dev in p[d]["devices"]:
                if "ticks" in dev:
                    gpu[dev["rank"]] = dev["ticks"]
            check(sorted(gpu) == [g["rank"] for g in row["gpus"]], "probe roster drift")
            obs = [
                measure(gpu[g["rank"]], g, row["submit_ns"], row["mhz"], d == "reset")
                for g in row["gpus"]
            ]
            ok = all(g["ok"] for g in obs) and row["complete"]
            record = dict(
                index=i,
                **{
                    k: row[k]
                    for k in (
                        "mode",
                        "width",
                        "mhz",
                        "load",
                        "order",
                        "direction",
                        "submit_ns",
                        "rpc_ms",
                        "effective_ms",
                    )
                },
                gpus=obs,
                sampler_confirmed=row["complete"],
                driver_ms=max(g["driver_ms"] for g in row["gpus"]),
                elapsed_ms=None,
            )
            if ok:
                onset = max(g["onset_ms"] for g in obs)
                record.update(
                    onset_ms=onset,
                    device_ms=max(g["device_ms"] for g in obs),
                    elapsed_ms=max(onset, row["rpc_ms"]),
                )
            records.append(record)
    check(next(trace, None) is None and len(records) == 248, "missing transitions")
    return dict(
        schema="b300.phase-ticks.1",
        run=n,
        sha=doc["code_sha"],
        progress_sha256=digest(event.read_bytes()),
        meter_sha256=doc["meter_sha256"],
        profile_sha256=doc["profile_sha256"],
        recovery_sha256=doc["recovery_sha256"],
        definition="Diagnostic. 1 ms cycle intervals. First of two complete post-command matches, final pair and pre-state required. Clock-domain envelope at most 0.5 ms. Each direction charges the monotone ceil median of the later of the last changed device and the signed callback, at least 15 ms. Independent SM confirmation required. Missing evidence disables the width. No GEMM calibration.",
        profile=tariff(records),
        records=records,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("number", type=int)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = audit(a.number)
    write(a.out, result)
    for mode, groups in result["profile"].items():
        for w, pair in groups.items():
            print(
                mode,
                w,
                *(pair[d]["charge_ms"] for d in ("lock", "reset")),
                pair["enabled"],
            )

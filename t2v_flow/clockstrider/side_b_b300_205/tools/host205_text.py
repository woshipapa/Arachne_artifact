"""Descriptive host and pre-gradient timing checks. Never remove slow trials."""

import argparse
from bisect import bisect_right
from collections import Counter
import gzip
import json
import math
from pathlib import Path
from statistics import median

from audit205_b300 import ROOT, EXP, digest, check, load, lines
from audit205_cell import write


def host_delta(rec):
    first, last = rec["host_observation"]
    check(first["ns"] <= rec["t0_ns"] < rec["t1_ns"] <= last["ns"], "host cuts")
    out = {
        name: last[name] - first[name]
        for name in (
            "voluntary",
            "involuntary",
            "minor_faults",
            "major_faults",
            "thread_cpu_ns",
        )
    }
    check(len(first["collections"]) == len(last["collections"]) == 3, "counter width")
    for i, (a, b) in enumerate(
        zip(first["collections"], last["collections"], strict=True)
    ):
        out[f"gc{i}"] = b - a
    check(
        all(isinstance(v, int) and v >= 0 for v in out.values()), "host counter drift"
    )
    return out


def summarize(visits):
    if not visits:
        return {"n": 0}

    def stats(key):
        values = [q[key] for q in visits]
        return dict(
            mean=math.fsum(values) / len(values),
            median=median(values),
            maximum=max(values),
        )

    return dict(
        n=len(visits),
        **{k: stats(k) for k in ("T_ms", "pre_dp_max_ms", "submit_max_ms", "E_j")},
    )


def analyze(n, meter):
    path = ROOT / "results" / EXP / f"run-{n}/artifacts/outputs"
    info = load(path / "details.json")
    block = info["block"]
    check(block["worker"] == "flex/replay.py", "wrong worker")
    host = bool(block.get("host_counters"))
    leaf = ROOT / "docs/research/checks/cs114" / f"205-{n}"
    trial = load(leaf / "cell.json")
    check(
        digest(meter.read_bytes()) == trial["observer_sha256"]
        and info["sha"] == trial["code_sha"],
        "journal drift",
    )
    raw = path / "iter_progress.jsonl"
    steps = [j for j in lines(raw) if j["kind"] == "iteration" and j["index"] >= 10]
    check(len(steps) == 250 and all(len(j["records"]) == 8 for j in steps), "coverage")
    begins = [[j["records"][r]["t0_ns"] for j in steps] for r in range(8)]
    check(all(all(a < b for a, b in zip(s, s[1:])) for s in begins), "out of order")
    observed = {a: Counter() for a in trial["arms"]}
    reasons = {a: Counter() for a in trial["arms"]}
    with gzip.open(meter, "rt") as fp:
        check(json.loads(next(fp))[0] == "rank", "rank samples required")
        for r, t0, mhz, _, power, _, reason, t1 in map(json.loads, fp):
            index = bisect_right(begins[r], t0) - 1
            if index < 0:
                continue
            j = steps[index]
            if t1 <= j["records"][r]["t1_ns"]:
                observed[j["arm"]][mhz] += 1
                reasons[j["arm"]][reason] += 1
    controls = trial["cell"] == "balanced"
    records = []
    for visit, j in enumerate(steps):
        rows = j["records"]
        timing = [q["timer"]["pre_dp_ms"] for q in rows]
        elapsed = [(q["dp_submit_ns"] - q["t0_ns"]) / 1e6 for q in rows]
        check(
            min(*elapsed, *timing) > 0
            and all(
                c["t0_ns"] < c["dp_submit_ns"] < c["compute_end_ns"] <= c["t1_ns"]
                for c in rows
            ),
            "timing",
        )
        rank_stats = [host_delta(v) for v in rows] if host else []
        rec = dict(
            position=visit % 5,
            index=j["index"],
            arm=j["arm"],
            ordinal=visit + 50,
            T_ms=j["iter_ts"] * 1000,
            E_j=j["iter_es"],
            pre_dp_max_ms=max(timing),
            submit_max_ms=max(elapsed),
            pre_dp_ms=timing,
            submit_ms=elapsed,
            last_rank=timing.index(max(timing)),
            gc2_ranks=[i for i, h in enumerate(rank_stats) if h["gc2"]]
            if host
            else None,
            involuntary_max=max((q["involuntary"] for q in rank_stats), default=None),
            cpu_ms_max=max(
                (q["thread_cpu_ns"] / 1e6 for q in rank_stats), default=None
            ),
        )
        if controls:
            check(
                not j["clock_writes"] and not any(j["requested"]) and not j["feedback"],
                "acted on control",
            )
        records.append(rec)
    by_arm = {}
    for arm in trial["arms"]:
        rr = [q for q in records if q["arm"] == arm]
        check([r["index"] for r in rr] == list(range(10, 60)), "missing input")
        report = dict(
            all=summarize(rr),
            sm_mhz_counts=dict(sorted(observed[arm].items())),
            clock_reason_counts=dict(sorted(reasons[arm].items())),
            rank_last_pre_dp=Counter(r["last_rank"] for r in rr),
        )
        if host:
            report.update(
                gc2_observed=summarize([r for r in rr if r["gc2_ranks"]]),
                gc2_absent=summarize([r for r in rr if not r["gc2_ranks"]]),
            )
        by_arm[arm] = report
    result = dict(
        run=n,
        code_sha=info["sha"],
        raw_sha256=digest(raw.read_bytes()),
        observer_sha256=trial["observer_sha256"],
        host_available=host,
        arms=by_arm,
        visits=records,
        scope="All measured steps. Device pre-DP spans include inter-stream waits. Host submit includes launch backpressure. "
        "Scheduler and collector counts enclose the cuts. No cause is inferred and no observations are removed.",
    )
    if controls and trial["model"] == "qwen3_8b":
        slow = [r for r in records if r["pre_dp_max_ms"] > 1180]
        result["descriptive_cut"] = dict(
            note="1180 ms selected descriptively from run 37. Not an acceptance condition.",
            ordinals=[r["ordinal"] for r in slow],
            arms=Counter(r["arm"] for r in slow),
            all_ranks_long_submit=sum(min(r["submit_ms"]) > 1120 for r in slow),
            gc2_observed=sum(bool(r["gc2_ranks"]) for r in slow) if host else None,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=int)
    parser.add_argument("--meter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, analyze(args.run, args.meter))

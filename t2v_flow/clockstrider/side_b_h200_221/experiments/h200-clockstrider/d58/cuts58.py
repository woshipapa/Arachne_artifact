"""Emit the exact D49 and independent hardware-energy endpoints, without imputation."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path
import sys

from package58 import EXP
from plan58 import committed, check_list, seal
from register import ARMS, read

parts = ("active", "sync", "handoff", "tail", "clock")


def endpoint(m, r, i, j):
    a, b, pre, post, e0, e1 = (m[k] for k in ("a", "b", "pre", "post", "e0", "e1"))
    assert i == r["rank"] and j == r["i"] == m["i"]
    assert pre <= a == r["a"] < b == r["b"] <= post and r["meter_ns"] == [
        a - pre,
        post - b,
    ]
    assert r["ns"] == b - a and r["mj"] == e1 - e0 >= 0
    return [pre, e0, a, b, e1, post, e1 - e0]


def partition(r, w):
    d = r["d49_ns"]
    assert set(d) == set(parts) and all(type(x) is int and x >= 0 for x in d.values())
    assert sum(d.values()) == w and d["tail"] >= w - r["ns"] >= 0
    return d, w - d["active"]


def produce(raw, out):
    check_list(raw)
    hashed = committed(raw / "SHA256SUMS")
    proof = read(raw / "receipt.json")
    assert proof["process_pass"]
    sites = sorted(proof["sites"])
    width = 8 * len(sites)
    src = raw / sites[0] / EXP
    result = read(src / "result.json")
    app = (src / "rank-audit.jsonl.gz").exists()
    assert result["world"] == width and result["code"]["code"] == proof["code"]
    groups = defaultdict(Counter)
    out.mkdir(parents=True)
    with ExitStack() as stack:

        def rows(p):
            f = stack.enter_context(
                gzip.open(p, "rt") if p.suffix == ".gz" else p.open()
            )
            return map(json.loads, f)

        table = csv.writer(
            stack.enter_context((out / "endpoints.csv").open("x", newline="")),
            lineterminator="\n",
        )
        table.writerow(
            [
                "window",
                "input",
                "arm",
                "rank",
                "in_sample",
                "reps",
                "pre_ns",
                "e0_mJ",
                "t0_ns",
                "t1_ns",
                "e1_mJ",
                "post_ns",
                "gross_mJ",
                "max_ns",
                *(k + "_ns" for k in parts),
                "bubble_ns",
            ]
        )
        progress = rows(src / "iter_progress.jsonl")
        audit = rows(src / "rank-audit.jsonl.gz") if app else result["rows"]
        channels = [
            rows(raw / sites[i // 8] / EXP / f"telemetry-{i:02d}.jsonl.gz")
            for i in range(width)
        ]
        prior = [None] * width
        count = 0
        for j, (x, event, *meters) in enumerate(
            zip(progress, audit, *channels, strict=True)
        ):
            arm = x["arm"]
            index = x["iter"]
            if app:
                assert (arm, index, x["warmup"]) == (
                    event["arm"],
                    event["iter"],
                    event["warmup"],
                )
                assert (j < 50) == x["warmup"] == (index < 10)
                rank = event["raw"]
                n = width
                reps = 1
            else:
                assert (
                    arm == event["split"]
                    and x["sp"] == event["sp"]
                    and x["n"] == event["count"]
                )
                rank = event["ranks"]
                n = width if "groups" in event else event["sp"]
                reps = event["count"]
            assert len(rank) == width and reps >= 1
            w = max(r["ns"] for r in rank[:n])
            e = sum(r["mj"] for r in rank[:n])
            assert abs(x["T_iter_ms"] * reps * 1e6 - w) < 0.0001
            assert abs(x["E_iter_j"] * reps * 1e3 - e) < 0.0001
            lanes = Counter()
            for i, (m, r) in enumerate(zip(meters, rank, strict=True)):
                ends = endpoint(m, r, i, j)
                assert prior[i] is None or prior[i] <= m["pre"]
                prior[i] = m["post"]
                included = int(i < n and (not app or not x["warmup"]))
                fields = [""] * 6
                if app:
                    d, b = partition(r, w)
                    lanes.update(d)
                    fields = [*(d[k] for k in parts), b]
                    if included:
                        groups[(arm, i)].update(
                            **d, bubble=b, wall=w, energy=r["mj"], windows=1
                        )
                table.writerow([j, index, arm, i, included, reps, *ends, w, *fields])
            if app:
                assert dict(lanes) == x["d49_ns"]
                assert abs(x["B_gpu_s"] * 1e9 - (width * w - lanes["active"])) < 0.0001
            else:
                assert x["B_gpu_s"] is None
            count += 1
        assert count == (300 if app else len(result["rows"])) and count > 0
    if app:
        with (out / "by_rank.csv").open("x", newline="") as f:
            table = csv.writer(f, lineterminator="\n")
            table.writerow(
                [
                    "arm",
                    "rank",
                    "windows",
                    "gross_mJ",
                    "wall_ns",
                    *(p + "_ns" for p in parts),
                    "bubble_ns",
                ]
            )
            for arm in ARMS:
                for rank in range(width):
                    s = groups[arm, rank]
                    assert s["windows"] == 50 and s["active"] + s["bubble"] == s["wall"]
                    table.writerow(
                        [
                            arm,
                            rank,
                            50,
                            s["energy"],
                            s["wall"],
                            *(s[k] for k in parts),
                            s["bubble"],
                        ]
                    )
    with (out / "README.md").open("x") as f:
        print(
            f"# {raw.name} · {count * width} rank windows\n\nRaw SHA256SUMS digest `{hashed}`, code `{proof['code']}`. All endpoints use local monotonic nanoseconds. NVML reads are bounded by [pre,t0] and [t1,post]. Gross energy is e1 minus e0 in mJ. No cross-host subtraction. See [exact endpoints](endpoints.csv).",
            file=f,
        )
        if app:
            print(
                "\nEach [arm and rank](by_rank.csv) sums only its 50 measured windows. Each window uses the maximum local duration and the sum of all boards' gross energy. Tail includes padding to the maximum. Active plus bubble equals that maximum in integer ns. Warmup endpoints have in_sample=0.",
                file=f,
            )
        else:
            print(
                "\nCalibration uses the active group maximum duration and group counter sum divided by repetitions. FlexSP measures all disjoint groups. Video counts the first SP boards. Per-rank D49 and bubble are unavailable in isolated calibration.",
                file=f,
            )
    seal(out)


if __name__ == "__main__":
    produce(*map(Path, sys.argv[1:]))

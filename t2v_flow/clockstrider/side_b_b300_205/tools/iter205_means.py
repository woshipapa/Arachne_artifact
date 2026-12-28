"""Per-iteration #205 reporting for already checked blocks. Never pool trials."""

import argparse
from pathlib import Path
import csv
import json
from hashlib import sha256
from math import fsum, isclose, isfinite

MEAS = tuple(range(10, 60))
LABELS = ("Base/Native", "L1", "L2-only", "L1+L2-open", "L1+L2-full")
UNIFORM = ("Megatron_Base", "Megatron_L2_Open", "Megatron_L2_ClosedLoop")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def close(a, b):
    return (
        (a is b)
        if a is None or b is None
        else isclose(a, b, rel_tol=1e-11, abs_tol=1e-10)
    )


def means(row, base):
    """Only for totals checked against all 50 distinct measured positions."""
    n = len(MEAS)
    t, e = row["T_s"] / n, row["E_j"] / (1000 * n)
    t0, e0 = base["T_s"] / n, base["E_j"] / (1000 * n)
    check(all(isfinite(x) and x > 0 for x in (t, e, t0, e0)), "nonpositive")
    return dict(
        mean_T_s=t,
        mean_E_kj=e,
        iter_energy_saved_kj=e0 - e,
        delta_iter_time_s=t - t0,
        delta_iter_time_pct=100 * (t / t0 - 1),
        delta_iter_energy_pct=100 * (e / e0 - 1),
        iter_energy_reduction_pct=100 * (1 - e / e0),
        P_avg_w=e * 1000 / t,
        mean_B_gpu_s=row["B_gpu_s"] / n,
    )


def summarize(receipt, rows):
    check(
        receipt["node_rc"] == 0
        and receipt["FLOP_r"] == 1
        and receipt["warmup"] == 10
        and receipt["measured"] == len(MEAS),
        "no qualified 10+50 record",
    )
    arms = receipt["arms"]
    labels = tuple(a["label"] for a in arms.values())
    expected = UNIFORM if len(arms) == 3 else LABELS[:2] if len(arms) == 2 else LABELS
    check(sorted(labels) == sorted(expected), "arm mismatch")
    check(
        len(rows) == len(expected) * len(MEAS)
        and set(r["arm"] for r in rows) == set(arms),
        "coverage",
    )
    records = {}
    for key, r in arms.items():
        take = [x for x in rows if x["arm"] == key]
        check(
            sorted(str(x["index"]) for x in take) == list(map(str, MEAS)),
            "position coverage",
        )
        for x in take:
            t, e, b = map(float, (x["T_s"], x["E_j"], x["B_gpu_s"]))
            check(
                isfinite(t)
                and isfinite(e)
                and t > 0
                and e > 0
                and 0 <= b <= 8 * t
                and close(float(x["P_avg_w"]), e / t),
                "bad iteration",
            )
        sums = {k: fsum(float(x[k]) for x in take) for k in ("T_s", "E_j", "B_gpu_s")}
        sums["P_avg_w"] = sums["E_j"] / sums["T_s"]
        check(all(close(r[k], v) for k, v in sums.items()), "raw sum")
        counts = {}
        for name, column in (
            ("clock_writes", "clock_writes"),
            ("lock_writes", "lock_writes"),
            ("feedback_evals", "feedback_evals"),
            ("feedback_rewrites", "rewrites"),
            ("rollbacks", "rollbacks"),
        ):
            v = fsum(float(x[column]) for x in take)
            check(v == r[name] and v.is_integer() and v >= 0, "action counts")
            counts[name] = int(v)
        records[r["label"]] = dict(arm=key, totals=sums, **counts)
    base = records[expected[0]]["totals"]
    for label in expected:
        row = records[label]
        source = arms[row["arm"]]
        v = row["totals"]
        delta = {k: 100 * (v[k] / base[k] - 1) if base[k] else None for k in v}
        check(
            all(close(source["vs_base"][k], d) for k, d in delta.items()), "delta drift"
        )
        stats = means(v, base)
        check(
            close(stats["delta_iter_time_pct"], delta["T_s"])
            and close(stats["delta_iter_energy_pct"], delta["E_j"]),
            "ratio mismatch",
        )
        for k, x in stats.items():
            if k in source:
                check(close(source[k], x), "precomputed metric mismatch")
        row.update(stats, delta_pct=delta)
    return {k: records[k] for k in expected}


def publish(directory, out):
    candidates = [
        p for p in (directory / "cell.json", directory / "pair.json") if p.is_file()
    ]
    check(len(candidates) == 1, "need one complete independent block")
    src = candidates[0]
    table = directory / "iterations.csv"
    c = json.loads(src.read_bytes())
    with table.open(newline="") as f:
        r = summarize(c, list(csv.DictReader(f)))
    scope = (
        "uniform"
        if len(r) == 3
        else "diagnostic_pair"
        if len(r) == 2
        else "R108"
        if c.get("schema")
        else "historical"
    )
    record = dict(
        schema="b300.iter205.1",
        scope=scope,
        metric="Gross. E and T are means of positions 10..59. P is total E over total T. Positive iter_energy_saved_kj means lower energy. No population pooling or change to eligibility.",
        source_sha256=sha256(src.read_bytes()).hexdigest(),
        csv_sha256=sha256(table.read_bytes()).hexdigest(),
        warmup_excluded=10,
        measured=50,
        arms=r,
        **{
            k: c[k]
            for k in (
                "framework",
                "model",
                "cell",
                "code_sha",
                "plan_sha256",
                "status",
                "all_pass",
            )
        },
    )
    encoded = json.dumps(record, allow_nan=False, indent=2) + "\n"
    if out.exists():
        check(out.read_text() == encoded, "different receipt")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.open("x").write(encoded)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = publish(a.directory, a.out)
    x = list(r["arms"].values())[-1]
    print(
        a.directory.name,
        r["scope"],
        r["status"],
        *[round(x[k], 6) for k in ("mean_T_s", "mean_E_kj", "iter_energy_saved_kj")],
    )

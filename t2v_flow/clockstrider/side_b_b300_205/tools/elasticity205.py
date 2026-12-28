"""Matched sparse training pairs only. Never used to select a frozen action."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from math import fsum, isclose, isfinite, log
from pathlib import Path
from statistics import mean, median
from audit205_b300 import ROOT, EXP, check, digest, load, lines
from audit205_cell import write

CS = (1024, 2048, 4096, 16384, 32768)
HELD = (512, 8192, 65536)
RUNGS = (0, 1350, 1500, 1650, 1800)
WIDTHS = {
    "wan21_1_3b": (12, (1, 2, 3, 4, 6)),
    "cogvideox_5b": (48, (1, 2, 3, 6)),
    "hunyuan_60l": (24, (2, 4, 6, 8)),
}


def point(ms, j, rows):
    n = sum(r[0] for r in rows)
    check(
        n > 0 and all(a > 0 and f > 0 and 0 <= c <= 1 for a, f, c, _ in rows),
        "invalid telemetry",
    )
    check(ms > 0 and j > 0 and isfinite(ms + j), "bad calibration cost")
    return dict(
        ms=ms,
        j=j,
        n=n,
        sm=fsum(a * f for a, f, _, _ in rows) / n,
        c4=fsum(a * c for a, _, c, _ in rows) / n,
        masks=sorted({i for *_, m in rows for i in m}),
    )


def text(rows):
    (conf,) = [r for r in rows if r["kind"] == "calibration"]
    (model,) = conf["models"]
    check(
        conf["held"] == list(HELD)
        and conf["rungs"] == list(RUNGS)
        and conf["sweeps"] == 2
        and rows[-1]["kind"] == "complete",
        "text schedule",
    )
    widths = (1, 2, 4) if model == "qwen25_7b" else (1, 2, 4, 8)
    seen = set()
    for r in rows:
        if r["kind"] != "point":
            continue
        w, s, f, d = r["sp"], r["s_full"], r["target_sm_mhz"], r["sweep"]
        k = (w, s, f, d)
        check(k not in seen and r["model"] == model, "duplicate or wrong model")
        seen.add(k)
        if s in HELD:
            continue
        check(s in CS and w in widths, "non-anchor")
        a, n = r["ranks"], r["count"]
        check(len(a) == 8 and n > 0, "text ranks")
        for t in a:
            check(
                t["ms"] == (t["t1_ns"] - t["t0_ns"]) / 1e6 >= conf["window_ms"]
                and t["joules"] == (t["e1_mj"] - t["e0_mj"]) / 1000 > 0
                and len(t["samples"]) == n,
                "rank counter",
            )
        g = [a[i : i + w] for i in range(0, 8, w)]
        ms = mean(max(t["ms"] for t in z) for z in g) / n
        joules = mean(fsum(t["joules"] for t in z) for z in g) / n
        q = point(
            ms,
            joules,
            [
                (1, t["sm_mhz"], bool(t["reasons"] & 4), [t["reasons"]])
                for r1 in a
                for t in r1["samples"]
            ],
        )
        for x, y in (
            ("sm", "sm_eff_mhz_mean"),
            ("c4", "c4_frac"),
            ("ms", "ms"),
            ("j", "group_j"),
        ):
            check(isclose(q[x], r[y], rel_tol=1e-12), "mismatched group summary")
        yield (model, "F+B", w, (s,), d, f), q
    check(
        seen == set(product(widths, CS + HELD, RUNGS, (0, 1))), "incomplete text sweep"
    )


def video(rows):
    hdr = rows[0]
    model = hdr["model"]
    heads, widths = WIDTHS[model]
    roles = {tuple(k): v for k, v in hdr["keys"]}
    check(len(roles) == len(hdr["keys"]) and rows[-1]["complete"], "video schedule")
    seen = set()
    for row in rows:
        if row["kind"] != "window":
            continue
        k, d = tuple(row["key"]), row["direction"]
        check((k, d) not in seen and row["roles"] == roles[k], "role or duplicate")
        seen.add((k, d))
        op, b, t, h, width, w, f = k
        check(
            w in widths and heads % w == 0 and row["attention"] == "pure_ulysses",
            "SP drift",
        )
        if "held" in roles[k]:
            check(roles[k] == ["held"], "mixed training and held")
            continue
        check(
            "cs" in roles[k] and ("native" not in roles[k] or f == 0), "training role"
        )
        phases = ("first", "steady") if op == "DIT" else ("steady",)
        check(set(row["parts"]) == set(phases), "phase absence")
        for name in phases:
            part = row["parts"][name]
            a, n = part["ranks"], part["repeats"]
            check([r["rank"] for r in a] == list(range(w)) and n > 0, "video ranks")
            check(
                all(
                    r["window_ms"] >= 1500 and r["mJ"][1] > r["mJ"][0] and r["masks"]
                    for r in a
                ),
                "window or counter",
            )
            ms = max(r["window_ms"] for r in a) / n
            joules = fsum(r["mJ"][1] - r["mJ"][0] for r in a) / 1000 / n
            check(ms == part["ms"] and joules == part["energy_j"], "video summary")
            q = point(
                ms,
                joules,
                [(r["samples"], r["sm_eff_mhz"], r["c4_frac"], r["masks"]) for r in a],
            )
            yield (model, op + "-" + name, w, (b, t, h, width), d, f), q
    check(seen == set(product(roles, ("forward", "reverse"))), "incomplete video sweep")


def stats(a):
    return dict(lo=min(a), median=median(a), hi=max(a)) if a else None


def analyze(n):
    raw = ROOT / "results" / EXP / f"run-{n}" / "artifacts" / "outputs"
    p = raw / "cal.jsonl"
    data = lines(p)
    kind = "text" if any(r.get("kind") == "point" for r in data) else "video"
    bykey = dict((text if kind == "text" else video)(data))
    groups = defaultdict(list)
    for (model, op, w, shape, d, f), q in sorted(bykey.items()):
        if not f:
            continue
        boost = bykey[model, op, w, shape, d, 0]
        delta = boost["sm"] / q["sm"]
        alpha = log(q["ms"] / boost["ms"]) / log(delta) if delta > 1 else None
        groups[model, op, w, f].append(
            dict(
                shape=shape,
                sweep=d,
                boost=boost,
                locked=q,
                elasticity=alpha,
                stretch_pct=100 * (q["ms"] / boost["ms"] - 1),
                delta_group_e_pct=100 * (q["j"] / boost["j"] - 1),
            )
        )
    check(
        groups
        and all(len(v) == 2 * len({t["shape"] for t in v}) for v in groups.values()),
        "unpaired sweeps",
    )
    summaries = []
    for (m, op, w, f), pairs in sorted(groups.items()):
        summaries.append(
            dict(
                model=m,
                phase=op,
                sp=w,
                target_mhz=f,
                n=len(pairs),
                shapes=len(pairs) // 2,
                delivered_boost_mhz=stats([z["boost"]["sm"] for z in pairs]),
                delivered_locked_mhz=stats([z["locked"]["sm"] for z in pairs]),
                boost_c4=stats([z["boost"]["c4"] for z in pairs]),
                locked_c4=stats([z["locked"]["c4"] for z in pairs]),
                locked_mean_miss30=sum(abs(z["locked"]["sm"] - f) > 30 for z in pairs),
                stretch_pct=stats([z["stretch_pct"] for z in pairs]),
                elasticity=stats(
                    [z["elasticity"] for z in pairs if z["elasticity"] is not None]
                ),
                unmatched_frequency_order=sum(z["elasticity"] is None for z in pairs),
                pairs=pairs,
            )
        )
    return dict(
        run=n,
        code=load(raw / "details.json")["sha"],
        sha256=digest(p.read_bytes()),
        kind=kind,
        scope="[C] Descriptive matched training slopes from [M] calibration windows only. No held data or official iterations. Each pair matches sweep, shape, phase and width. A sample-weighted mean within 30 MHz cannot prove sustained delivery. C4 is the observed fraction with mask 0x4. Group energy excludes idle peers. This file cannot certify end-to-end savings or change the frozen planner.",
        formula="log(T_locked/T_boost)/log(SM_boost/SM_locked) when the denominator is positive. Both sweep directions are retained. One shape cannot establish generalization to a different SP.",
        training_windows=len(bykey),
        rows=summaries,
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("run", type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = analyze(args.run)
    write(args.out, report)
    print(
        args.run,
        report["training_windows"],
        len(report["rows"]),
        sum(r["locked_mean_miss30"] for r in report["rows"]),
    )

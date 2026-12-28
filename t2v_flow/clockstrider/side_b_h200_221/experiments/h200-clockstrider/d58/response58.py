"""Post-run audit of realized SM response. This module supplies no training rows."""

from collections import defaultdict
from contextlib import ExitStack
from statistics import median
from pathlib import Path
import gzip
import json
import sys
from plan58 import root, check_list, seal
from register import read, write, CLOCKS, filehash
from policy58 import action
from package58 import EXP


def summaries(raw):
    data = {}
    meta = read(raw / "receipt.json")
    check_list(raw)
    assert meta["process_pass"]
    plan = read(root() / meta["plan"])
    indices = list(meta["sites"])
    folder = raw / indices[0] / EXP
    with ExitStack() as stack:
        meters = [
            stack.enter_context(
                gzip.open(
                    raw / indices[k // 8] / EXP / f"telemetry-{k:02d}.jsonl.gz", "rt"
                )
            )
            for k in range(plan["world"])
        ]
        src = stack.enter_context(gzip.open(folder / "rank-audit.jsonl.gz", "rt"))
        progress = stack.enter_context((folder / "iter_progress.jsonl").open())
        for line, cut in zip(src, progress, strict=True):
            item, log = json.loads(line), json.loads(cut)
            a, i = item["arm"], item["iter"]
            assert (a, i) == (log["arm"], log["iter"])
            sample = plan["records"][i]
            tasks, _ = action(sample, a)
            accum = [
                dict(
                    n=0,
                    c4=0,
                    mw=0,
                    mhz=0,
                    match=0,
                    max_mw=0,
                    above_700w=0,
                    absent=0,
                    sets=[],
                )
                for t in tasks
            ]
            for r, stream in zip(item["raw"], meters, strict=True):
                x = json.loads(next(stream))
                assert [x["a"], x["b"], x["i"]] == [r["a"], r["b"], r["i"]]
                if i < 10:
                    continue
                for phase in r["phases"]:
                    j = phase["i"]
                    pts = [
                        p for p in x["points"] if phase["start"] <= p[0] <= phase["end"]
                    ]
                    assert len(pts) == phase["samples"]
                    v = accum[j]
                    v["absent"] += int(not pts)
                    if phase.get("held_from") is not None:
                        assert phase["target"] and not any(
                            w["phase"] == str(j) for w in r["writes"]
                        )
                        v.setdefault("continued", []).append(
                            [r["rank"], phase["held_from"], phase["observed"]]
                        )
                    for _, hz, mw, mask in pts:
                        v["n"] += 1
                        v["c4"] += int(bool(mask & 4))
                        v["mw"] += mw
                        v["mhz"] += hz
                        v["match"] += int(abs(hz - phase["target"]) <= 15)
                        v["max_mw"] = max(mw, v["max_mw"])
                        v["above_700w"] += int(mw > 700000)
                    for w in r["writes"]:
                        if w["target"] and w["phase"] == str(j):
                            assert w["target"] == phase["target"]
                            v["sets"].append([w["call_ns"], w["queue_ns"]])
            if i >= 10:
                assert (a, i) not in data
                data[a, i] = (accum, log)
        assert all(not next(m, None) for m in meters)
    assert len(data) == 250
    audits = []
    arms = (("L2-only", "Base"), ("L2-open", "L1"), ("L2-full", "L1"))
    for a, ref in arms:
        for i in range(10, 60):
            sample = plan["records"][i]
            tasks, _ = action(sample, a)
            assert tasks == action(sample, ref)[0]
            aligned, log = data[a, i]
            control, b = data[ref, i]
            for j, hz in enumerate(log["targets_mhz"]):
                if not hz:
                    continue
                t = tasks[j]
                price = t["prices"]
                f = CLOCKS.index(hz)
                obs, baseline = aligned[j], control[j]
                assert (
                    len(obs["sets"]) + len(obs.get("continued", ())) == len(t["gpus"])
                    and not baseline["sets"]
                )
                assert not baseline.get("continued")
                audits.append(
                    dict(
                        arm=a,
                        ref=ref,
                        index=i,
                        task=j,
                        op=t["args"]["task_type"],
                        sp=len(t["gpus"]),
                        mhz=hz,
                        predicted_ms=price[f][0],
                        predicted_boost_ms=price[0][0],
                        boost_ms=b["phase_ms"][j],
                        observed_ms=log["phase_ms"][j],
                        locked=obs,
                        boost=baseline,
                    )
                )
    assert sum(len(r["locked"]["sets"]) for r in audits) == sum(
        v["clock_writes"] for _, v in data.values()
    )
    return audits


def stats(items):
    def stat(key):
        n = sum(v[key]["n"] for v in items)
        return dict(
            samples=n,
            mean_mhz=sum(v[key]["mhz"] for v in items) / n if n else None,
            mean_w=sum(v[key]["mw"] for v in items) / n / 1000 if n else None,
            max_w=max(v[key]["max_mw"] for v in items) / 1000 if n else None,
            c4=sum(v[key]["c4"] for v in items) / n if n else None,
            hits=sum(v[key]["match"] for v in items) / n if n else None,
            absent_ranks=sum(v[key]["absent"] for v in items),
            above_700w=sum(v[key]["above_700w"] for v in items),
        )

    def error(a, b):
        return 100 * (sum(v[a] for v in items) / sum(v[b] for v in items) - 1)

    calls = [s[0] for v in items for s in v["locked"]["sets"]]
    return dict(
        n=len(items),
        writes=len(calls),
        call_median_ms=median(calls) / 1e6 if calls else None,
        call_max_ms=max(calls) / 1e6 if calls else None,
        boost=stat("boost"),
        locked=stat("locked"),
        predicted_pct=error("predicted_ms", "predicted_boost_ms"),
        measured_pct=error("observed_ms", "boost_ms"),
    )


def emit(raw, dest):
    items = summaries(raw)
    bins = defaultdict(list)
    for v in items:
        bins[v["arm"], v["op"], v["mhz"]].append(v)
    result = [dict(arm=a, op=b, mhz=c, **stats(z)) for (a, b, c), z in bins.items()]
    dest.mkdir(parents=True)
    write(
        dest / "response.json",
        dict(rows=items, summary=result, manifest=filehash(raw / "SHA256SUMS")),
    )
    with (dest / "README.md").open("x") as out:
        print(
            f"""### {raw.name} · 同放置同任务的实际频率响应

每条非零目标与同一输入、同一任务、同一组 GPU 的 Boost 对照配对。L2-only 对 Base，L2-open 和 L2-full 对 L1。按任务用时之和计算相对减速，[C] 为封存价格，不含保护带，[M] 为实测阶段时间，分组与调用次序均可能影响差值。命中按目标 ±15 MHz 的采样点统计。功率为该阶段样本均值，未用于替代总板卡能耗计数器。记录所有功耗墙标记和超过节点 700 W 限制的样本。诊断结果不进入拟合或选择器。

|组别|任务|目标 MHz|任务 / 写入|减速 [C] / [M]|实频 Boost / 锁定|0x4 Boost / 锁定|均功率 W Boost / 锁定|命中|锁频调用中位数 / 峰值 ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|""",
            file=out,
        )
        for r in result:

            def both(k, fmt):
                return "/".join(
                    format(r[a][k], fmt) if r[a][k] is not None else "—"
                    for a in ("boost", "locked")
                )

            services = "/".join(
                format(r[k], ".3f") if r[k] is not None else "—"
                for k in ("call_median_ms", "call_max_ms")
            )
            hit = r["locked"]["hits"]
            hit = "—" if hit is None else f"{hit:.2%}"
            print(
                f"|{r['arm']}|{r['op']}|{r['mhz']}|{r['n']}/{r['writes']}|{r['predicted_pct']:+.2f}% / {r['measured_pct']:+.2f}%|{both('mean_mhz', '.1f')}|{both('c4', '.2%')}|{both('mean_w', '.1f')}|{hit}|{services}|",
                file=out,
            )
        if not items:
            print("\n本块没有实际锁频任务。", file=out)
        print(
            "\n写入调用用时为异步线程执行时间。排队等待按逐轮回执中的 cw_wait_ms 另计。",
            file=out,
        )
    seal(dest)


if __name__ == "__main__":
    emit(*map(Path, sys.argv[1:]))

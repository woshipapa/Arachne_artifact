"""Full R104 queue audit, with separate model cleanup and in-window counter checks."""

from contextlib import ExitStack
from pathlib import Path
import gzip
import json
import sys
from package58 import EXP
from plan58 import root, check_list, seal
from register import read, write, filehash, micros


def reconcile(raw):
    check_list(raw)
    meta = read(raw / "receipt.json")
    assert meta["process_pass"]
    plan = root() / meta["plan"]
    assert meta["plan_sha256"] == filehash(plan)
    spec = read(plan)
    world = spec["world"]
    source = micros(world)
    assert spec["pairs"] == [
        source["pairs"][i] for i in spec.get("indices", range(len(source["pairs"])))
    ]
    active = spec["pairs"][0]["ranks"]
    hostnames = list(meta["sites"])
    path = raw / "a" / EXP
    data = read(path / "result.json")
    assert (
        data["world"] == world
        and data["plan"] == filehash(plan)
        and data["code"]["code"] == meta["code"]
    )
    observed = data["rows"]
    assert 2 * len(spec["pairs"]) == len(observed) == meta["sites"]["a"]["progress"]
    prog = [
        json.loads(line)
        for line in (path / "iter_progress.jsonl").read_text().splitlines()
    ]
    events, rows = [], []
    with ExitStack() as ctx:
        meters = [
            ctx.enter_context(
                gzip.open(
                    raw / hostnames[k // 8] / EXP / f"telemetry-{k:02d}.jsonl.gz", "rt"
                )
            )
            for k in range(world)
        ]
        for i, (record, x) in enumerate(zip(prog, observed, strict=True)):
            s = spec["pairs"][i // 2]
            assert active == x["gang"] == s["ranks"] and x["arm"] == s["arms"][i % 2]
            assert x["target"] == s["target"] and x["FLOP_r"] == 1
            assert all(x[k] == v for k, v in record.items())
            raw_ranks = x["rank_records"]
            for rank, (stream, r) in enumerate(zip(meters, raw_ranks, strict=True)):
                m = json.loads(next(stream))
                assert (
                    m["b"] == r["b"]
                    and m["a"] == r["a"]
                    and m["e1"] - m["e0"] == r["mj"] > 0
                )
                points = [v for v in m["points"] if m["a"] <= v[0] <= m["b"]]
                assert r["n"] == len(points) and r["c4"] == sum(
                    bool(v[3] & 4) for v in points
                )
                assert r["rank"] == rank
            active_rows = [raw_ranks[k] for k in active]
            n = spec["repeats"]
            assert x["T_iter_ms"] == max(r["ns"] for r in active_rows) / 1e6 / n
            assert x["E_iter_j"] == sum(r["mj"] for r in active_rows) / 1000 / n
            assert x["all_board_j"] == sum(r["mj"] for r in raw_ranks) / 1000 / n
            assert x["samples"] == sum(r["n"] for r in active_rows)
            entries = []
            for r in active_rows:
                for w in r["writes"]:
                    assert w["target"] == x["target"] and w["end"] <= r["a"]
                    entries.append(dict(rank=r["rank"], row=i, reset=False, **w))
            q = max((v["queue_ns"] for v in entries), default=0) / 1e6
            legacy = "clock_writes" not in x
            if legacy:
                assert raw.name == "matched8c" and x["cw_wait_ms"] == 0
            else:
                assert x["cw_wait_ms"] == q and x["clock_writes"] == sum(
                    bool(e["target"]) for e in entries
                )
                assert ("clock_queue_gt5" in x["anomalies"]) == (q > 5)
            events += entries
            for rank, batch in enumerate(x.get("reset", [])):
                for w in batch:
                    assert (
                        rank in active
                        and w["target"] == 0
                        and w["submitted"] >= raw_ranks[rank]["b"]
                    )
                    events.append(dict(rank=rank, row=i, reset=True, **w))
            if world == 16:
                assert (
                    x["wire"]
                    == active_rows[0]["transport"]
                    == active_rows[1]["transport"]
                )
                assert (
                    x["wire"]["channels"] == spec["channels"] == 16
                    and x["wire"]["bytes"] > 0
                )
            rows.append(
                dict(
                    row=i,
                    queue_ms=q,
                    reported_ms=x["cw_wait_ms"],
                    legacy=legacy,
                    target=x["target"],
                    actual=x["sm_mhz"],
                    all_j=x["all_board_j"],
                    active_j=x["E_iter_j"],
                    wire=x.get("wire"),
                    anomaly=x["anomaly_flag"],
                )
            )
        assert all(not next(m, None) for m in meters)
    assert events
    for e in events:
        assert e["start"] - e["submitted"] == e["queue_ns"] >= 0
        assert e["end"] - e["start"] == e["call_ns"] >= 0
    summary = {}
    for yes, kind in ((False, "set"), (True, "cleanup")):
        subset = [e for e in events if e["reset"] == yes]
        summary[kind] = dict(
            count=len(subset),
            peak_ms=max(e["queue_ns"] for e in subset) / 1e6,
            call_ms=max(e["call_ns"] for e in subset) / 1e6,
            flags=sum(e["queue_ns"] > 5000000 for e in subset),
        )
    return dict(
        rows=rows,
        events=events,
        summary=summary,
        sha=filehash(raw / "SHA256SUMS"),
        plan=filehash(plan),
    )


def emit(raw, out):
    d = reconcile(raw)
    out.mkdir(parents=True)
    write(out / "timing.json", d)
    with (out / "README.md").open("x") as f:
        print(f"### {raw.name} · 全深度 R104 计时复核\n", file=f)
        if d["rows"][0]["legacy"]:
            print(
                "初版只在逐 rank 回执中保留实际时间戳，进度字段固定为零。下表使用完整原始纳秒值。\n",
                file=f,
            )
        print(
            "按每张卡能耗计数器和采样边界复查，分别统计设频和每个模型结束后的解锁。连续同频复用已有设置。\n",
            file=f,
        )
        print(
            "|类型|次数|最大等待 ms|最大调用 ms|排队超 5 ms|\n|---|---:|---:|---:|---:|",
            file=f,
        )
        for k, label in (("set", "设置"), ("cleanup", "解锁")):
            z = d["summary"][k]
            print(
                f"|{label}|{z['count']}|{z['peak_ms']:.6f}|{z['call_ms']:.6f}|{z['flags']}|",
                file=f,
            )
        print(f"\n[逐窗证据](timing.json) · [原始文件](../../raw/{raw.name})", file=f)
    seal(out)
    print(d["summary"])


if __name__ == "__main__":
    emit(*map(Path, sys.argv[1:]))

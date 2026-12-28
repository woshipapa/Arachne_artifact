"""Recompute the global attention controls from rank meters and two sets of adjoints."""

import gzip
import json
from pathlib import Path
import sys
from global58 import design
from plan58 import root, check_list, seal
from package58 import EXP
from register import filehash, read, write, VIDEO
from matched_report import values


def inspect(raw):
    check_list(raw)
    meta = read(raw / "receipt.json")
    assert meta["process_pass"]
    cap = root() / meta["plan"]
    check_list(cap.parent)
    assert filehash(cap) == meta["plan_sha256"]
    plan = read(cap)
    assert plan == design(plan["world"], plan["indices"])
    sites = list(meta["sites"])
    base = raw / sites[0] / EXP
    data = read(base / "result.json")
    assert data["plan"] == meta["plan_sha256"] and data["code"]["code"] == meta["code"]
    assert data["world"] == plan["world"] == 8 * len(sites)
    logs = list(map(json.loads, (base / "iter_progress.jsonl").open()))
    rows = data["rows"]
    assert len(logs) == len(rows) == 2 * len(plan["pairs"])
    for rank in range(data["world"]):
        p = raw / sites[rank // 8] / EXP / f"telemetry-{rank:02d}.jsonl.gz"
        with gzip.open(p, "rt") as stream:
            for index, (line, m) in enumerate(zip(stream, rows, strict=True)):
                row = m["rank_records"][rank]
                meter = json.loads(line)
                assert row["rank"] == rank and row["i"] == meter["i"] == index
                assert row["ns"] == meter["b"] - meter["a"] == row["b"] - row["a"]
                assert row["mj"] == meter["e1"] - meter["e0"]
                points = [q for q in meter["points"] if row["a"] <= q[0] <= row["b"]]
                assert (
                    len(points) == row["n"]
                    and sum(bool(q[3] & 4) for q in points) == row["c4"]
                )
                assert max((q[2] for q in points), default=0) / 1000 == row["max_w"]
    dense = peak = wait = 0.0
    writes = 0
    pairs = []
    alerts = []
    for i, case in enumerate(plan["pairs"]):
        arms = {}
        _, heads, dim = VIDEO[case["model"]]
        size = case["total"] // 2 * heads * dim
        count = case["inner"] * plan["repeats"]
        for j, mode in enumerate(case["arms"]):
            row = rows[2 * i + j]
            assert all(row[k] == v for k, v in logs[2 * i + j].items())
            assert (
                row["arm"] == mode
                and row["cell"] == case["model"] + "/" + case["res"]
                and row["gang"] == case["ranks"]
            )
            assert row["target"] == case["target"] and row["steps"] == count
            assert row["sp"] == 2 and (row["u"], row["r"]) == (
                (2, 1) if mode == "ulysses" else (1, 2)
            )
            assert (
                row["flops"] == case["flops"] == 4 * heads * dim * case["total"] ** 2
                and row["FLOP_r"] == 1.0
            )
            g = [row["rank_records"][r] for r in case["ranks"]]
            assert row["T_iter_ms"] == max(x["ns"] for x in g) / 1e6 / count
            assert row["E_iter_j"] == sum(x["mj"] for x in g) / 1000 / count
            assert (
                row["all_board_j"]
                == sum(x["mj"] for x in row["rank_records"]) / 1000 / count
            )
            assert all(
                x["bytes"] == size * 8 * count
                and x["calls"] == count * (4 if mode == "ulysses" else 2)
                for x in g
            )
            assert row["each_way_bytes"] == size * 8
            assert row["samples"] == sum(x["n"] for x in g) > 0
            assert row["c4_frac"] == sum(x["c4"] for x in g) / row["samples"]
            assert row["peak_gib"] == max(x["peak_bytes"] for x in g) / 2**30
            assert (row["a2a_ms"] > 0) == (mode == "ulysses") and (
                row["ring_ms"] > 0
            ) == (mode == "ring")
            events = [e for x in g for e in x["writes"]]
            assert all(e["target"] == case["target"] for e in events)
            assert row["clock_writes"] == sum(bool(e["target"]) for e in events)
            assert row["cw_wait_ms"] == max(
                (e["queue_ns"] / 1e6 for e in events), default=0
            )
            writes += row["clock_writes"]
            wait = max(wait, row["cw_wait_ms"])
            for r in case["ranks"]:
                ref = row["reference"][r]
                assert len(ref["ring"]) == len(ref["ulysses"]) == 4
                dense = max(dense, max(ref["ring"] + ref["ulysses"]))
                if j:
                    err = row["full_error"][r]
                    assert len(err) == 4
                    peak = max(peak, max(err))
            if row["anomaly_flag"]:
                alerts.append(
                    dict(pair=case["source"], arm=mode, flags=row["anomalies"])
                )
            arms[mode] = values(row)
        pairs.append(
            dict(
                config=case, **arms, relative=rows[2 * i + 1]["errors"], bytes=size * 8
            )
        )
    assert max(dense, peak) < plan["relative_limit"] and writes > 0
    return dict(
        world=plan["world"],
        code=meta["code"],
        package=meta["package"],
        plan=filehash(cap),
        manifest=filehash(raw / "SHA256SUMS"),
        pairs=pairs,
        raw=raw.name,
        max_dense_relative=dense,
        max_pair_relative=peak,
        clock_writes=writes,
        max_queue_ms=wait,
        alerts=alerts,
        qualified=not alerts,
    )


def render(doc, out):
    out.mkdir(parents=True)
    write(out / "pairs.json", doc)
    fabric = "NVLink 0/1" if doc["world"] == 8 else "Gloo/TCP 0/8"
    with (out / "README.md").open("x") as f:
        print(f"### [M] 全局 softmax 单层自注意力，SP2，{fabric}", file=f)
        print(
            f"""
每格按 Ulysses / Ring 排列。全局归一化 BF16 前向和反向均计入，按调用取均值。能耗为活动两卡及全部 {doc["world"]} 卡分别求和，通信为各自的 all-to-all 或 Ring 耗时。此处没有 VAE、DiT 线性层、重算或优化器。原始 R104 全栈对照独立保留。

|模型|分辨率|MHz|总 ms|活动 J|全卡 J|通信 ms|峰值 GiB|平均 SM MHz|0x4|峰值 W|每方向 MiB|最大相对 L2 误差|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""",
            file=f,
        )
        for p in doc["pairs"]:
            c = p["config"]

            def pair(k, fmt=".3f"):
                return "/".join(format(p[m][k], fmt) for m in ("ulysses", "ring"))

            t = [
                c["model"],
                c["res"],
                str(c["target"] or "Boost"),
                *(pair(k) for k in ("ms", "j", "all_j", "comm", "peak")),
                pair("sm", ".1f"),
                pair("c4", ".2%"),
                pair("max_w"),
                f"{p['bytes'] / 2**20:.2f}",
                f"{p['relative']:.6f}",
            ]
            print("|" + "|".join(t) + "|", file=f)
        print(
            f"""
每模型均对独立 FP32 稠密小样本核对前向输出及 Q/K/V 梯度，最大相对误差 {doc["max_dense_relative"]:.6f}。全长两种方法间最大相对误差 {doc["max_pair_relative"]:.6f}，门槛 0.03。FLOP_r=1.0000，每方向字节数相等，锁频写入 {doc["clock_writes"]} 次，最长队列等待 {doc["max_queue_ms"]:.3f} ms。告警 {len(doc["alerts"])} 条，复位通过。未执行应用闭环。
""",
            file=f,
        )
    seal(out)


if __name__ == "__main__":
    result = inspect(Path(sys.argv[1]))
    render(result, Path(sys.argv[2]))
    print(
        result["qualified"],
        result["max_dense_relative"],
        result["max_pair_relative"],
        result["alerts"],
    )

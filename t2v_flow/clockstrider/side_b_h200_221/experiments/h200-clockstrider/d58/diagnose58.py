"""Per-input matched costs and communicator growth without altering any window."""

import gzip
import math
import json
from collections import Counter
from pathlib import Path
from register import ARMS, read
from package58 import EXP
from comm58 import traffic
from policy58 import action


def framing(rawdir, receipt, plan, logs):
    paths = [rawdir / host / EXP for host in receipt["sites"]]
    admission = paths[0] / "all-to-all-admission.json"
    world = plan["world"]
    ready = admission.is_file()
    opens = {}
    pos = {}
    if ready:
        records = read(admission)
        assert len(records) == world
        keys = traffic(plan)
        for i, v in enumerate(records):
            assert v["rank"] == i
            assert [tuple(e["ranks"]) for e in v["records"]] == sorted(
                k for k in keys if i in k
            )
            assert all(
                e["ns"] > 0 and e["bytes_per_peer"] == 64 * 2**20 for e in v["records"]
            )
            location = v["log"]
            pos[i] = location["offset"]
            assert isinstance(pos[i], int)
            opens[i] = (paths[i // 8] / location["file"]).read_bytes()
    decisions = Counter()
    seen = set()
    res = {}
    with gzip.open(paths[0] / "rank-audit.jsonl.gz", "rt") as f:
        for log, line in zip(logs, f, strict=True):
            r = json.loads(line)
            i, arm = r["iter"], r["arm"]
            assert (log["iter"], log["arm"]) == (i, arm)
            tasks, _ = action(plan["records"][i], arm)
            gangs = {
                tuple(t["gpus"])
                for t in tasks
                if t["args"]["task_type"] in {"DIT", "decoder"} and len(t["gpus"]) > 1
            }
            first = sorted(gangs - seen)
            seen.update(gangs)
            grown = None
            if ready:
                grown = 0
                for k, rec in enumerate(r["raw"]):
                    new = rec["nccl_log"]["offset"]
                    assert 0 <= pos[k] <= new <= len(opens[k])
                    part = opens[k][pos[k] : new]
                    grown += part.count(b"via P2P/")
                    pos[k] = new
            if log["warmup"]:
                continue
            reasons = Counter(a["reason"] for a in r["feedback"])
            decisions.update(reasons)

            def peak(name):
                return max(z.get(name, 0) for z in r["raw"])

            def metric(z, k):
                return z.get("cuda_intervals_ms", {}).get(k, 0)

            a2a = max(z.get("a2a_ms", metric(z, "a2a_wait_ms")) for z in r["raw"])
            dp = max(metric(z, "dp_ar_wait_ms") for z in r["raw"])
            res[arm, i] = dict(
                arm=arm,
                index=i,
                fresh_gangs=first,
                new_channel_lines=grown,
                T_ms=log["T_iter_ms"],
                E_j=log["E_iter_j"],
                B_gpu_s=log["B_gpu_s"],
                a2a_ms=a2a,
                dp_ms=dp,
                get_ms=log["transport"].get("get_wait_ms", 0),
                reasons=reasons,
                clock_writes=log["clock_writes"],
                cw_wait_ms=log["cw_wait_ms"],
                targets=log["targets_mhz"],
                anomalies=log["anomalies"],
                reserved_gib=peak("reserved") / 2**30,
            )
    groups = {}
    for arm in ARMS:
        rows = [res[arm, i] for i in range(10, 60)]
        for v in rows:
            ref = res["Base", v["index"]]
            v["T_minus_base_ms"] = v["T_ms"] - ref["T_ms"]
            v["E_minus_base_j"] = v["E_j"] - ref["E_j"]
            v["T_minus_l1_ms"] = v["T_ms"] - res["L1", v["index"]]["T_ms"]
        groups[arm] = dict(
            rows=rows,
            first_use=sum(bool(x["fresh_gangs"]) for x in rows),
            channels=sum(x["new_channel_lines"] for x in rows) if ready else None,
            largest_communication=max(rows, key=lambda r: r["a2a_ms"])["index"],
            worst_T=sorted(rows, key=lambda r: r["T_minus_base_ms"], reverse=True)[0][
                "index"
            ],
            worst_E=sorted(rows, key=lambda r: r["E_minus_base_j"], reverse=True)[0][
                "index"
            ],
            dp_total_ms=math.fsum(x["dp_ms"] for x in rows),
        )
    return dict(
        groups=groups,
        admission=ready,
        feedback=decisions,
        nccl_observed_clean=all(v["channels"] == 0 for v in groups.values())
        if ready
        else None,
    )


def emit(analysis, dest):
    with (Path(dest) / "inputs.jsonl").open("x") as out:
        for arm, z in analysis["groups"].items():
            for row in z["rows"]:
                print(
                    json.dumps(
                        row, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                    ),
                    file=out,
                )


def explain(info, line):
    line("")
    line("#### 逐输入通信和总时间差")
    line("")
    line(
        "|组别|计量期首次用于注意力的组所在轮数|新增 P2P 日志行|最长 all-to-all 所在输入与 ms|该轮总 ms|对 Base 最慢输入与多耗 ms|对 Base 能耗差最大的输入与 J|"
    )
    line("|---|" + "---:|" * 6)
    for arm, z in info["groups"].items():

        def item(k):
            return z["rows"][z[k] - 10]

        x, y, e = map(item, ("largest_communication", "worst_T", "worst_E"))
        growth = z["channels"] if z["channels"] is not None else "—"
        line(
            f"|{arm}|{z['first_use']}|{growth}|{x['index']} / {x['a2a_ms']:.2f}|{x['T_ms']:.2f}|{y['index']} / {y['T_minus_base_ms']:+.2f}|{e['index']} / {e['E_minus_base_j']:+.2f}|"
        )
    line("")
    line(
        "通信取逐 rank 累积时间的最大值，可能包括等待。输入索引为 10 至 59。所有记录按原始顺序计入，未扣除长尾。"
    )
    line(
        "已执行全组对称通信预检，按各 rank 计量期间 NCCL 日志的字节区间统计。"
        if info["admission"]
        else "本次仅有 all-reduce 准入，无逐轮 NCCL 日志偏移。不能排除首次建立连接对处理组比较的影响。"
    )
    line(
        "闭环原因计数为 "
        + ", ".join(f"{k} {v}" for k, v in info["feedback"].items())
        + "。"
    )

"""Independent timestamp reconciliation for legacy pilot logs and new pilot receipts."""

import sys
import json
from pathlib import Path
from package58 import EXP
from register import read, write, filehash
from plan58 import root, check_list, seal


def audit(raw):
    check_list(raw)
    meta = read(raw / "receipt.json")
    assert meta["process_pass"]
    cap = root() / meta["plan"]
    assert filehash(cap) == meta["plan_sha256"]
    spec = read(cap)
    assert spec["kind"] in ("video-pilot", "flexpilot")
    primary = sorted(meta["sites"])[0]
    exp = raw / primary / EXP
    data = read(exp / "result.json")
    log = [
        json.loads(s) for s in (exp / "iter_progress.jsonl").read_text().splitlines()
    ]
    assert data["plan"] == meta["plan_sha256"] and data["code"]["code"] == meta["code"]
    assert data["world"] == spec["world"]
    current = [0] * data["world"]
    out = []
    for i, (event, row) in enumerate(zip(log, data["rows"], strict=True), 1):
        assert i == event["iter"] and row["target"] == event["targets_mhz"][0]
        assert len(row["ranks"]) == data["world"]
        active = row["sp"] if spec["kind"] == "video-pilot" else data["world"]
        ticks = []
        for k, v in enumerate(row["ranks"]):
            assert v["rank"] == k
            target = row["target"] if k < active else 0
            assert len(v["writes"]) == int(current[k] != target)
            current[k] = target
            for w in v["writes"]:
                assert w["target"] == target and w["phase"] == "pilot"
                assert w["submitted"] <= w["start"] <= w["end"] <= v["a"]
                assert w["queue_ns"] == w["start"] - w["submitted"]
                assert w["call_ns"] == w["end"] - w["start"]
                ticks.append(dict(rank=k, **w))
        q = max((w["start"] - w["submitted"] for w in ticks), default=0) / 1e6
        d = max((w["end"] - w["start"] for w in ticks), default=0) / 1e6
        writes = sum(w["target"] > 0 for w in ticks)
        legacy = "clock_writes" not in event
        if legacy:
            assert raw.name in ("qcal8a", "wan360cal8a") and event["cw_wait_ms"] == 0
        else:
            assert (q, d, writes, len(ticks) - writes) == tuple(
                event[k]
                for k in ("cw_wait_ms", "cw_call_ms", "clock_writes", "clock_resets")
            )
            assert event["anomaly_flag"] == (q > 5) and event["feedback_evals"] == 0
        out.append(
            dict(
                index=i,
                legacy=legacy,
                wait_logged_ms=event["cw_wait_ms"],
                queue_ms=q,
                call_ms=d,
                sets=writes,
                resets=len(ticks) - writes,
                above_5ms=q > 5,
                events=ticks,
            )
        )
    assert (
        len(out) == meta["sites"][primary]["progress"]
        and len({v["legacy"] for v in out}) == 1
    )
    return dict(
        code=meta["code"],
        raw_manifest=filehash(raw / "SHA256SUMS"),
        source=filehash(exp / "result.json"),
        progress=filehash(exp / "iter_progress.jsonl"),
        records=out,
        legacy=out[0]["legacy"],
        sets=sum(v["sets"] for v in out),
        resets=sum(v["resets"] for v in out),
        queue_max_ms=max(v["queue_ms"] for v in out),
        call_max_ms=max(v["call_ms"] for v in out),
        flagged=[v["index"] for v in out if v["above_5ms"]],
    )


def emit(raw, dest):
    data = audit(raw)
    dest.mkdir(parents=True)
    write(dest / "events.json", data)
    status = (
        "首次版本的标定进度日志等待字段固定为零。另用每张卡的原始提交和执行时间戳复算。"
        if data["legacy"]
        else "逐轮日志和每张卡原始线程时间戳复核一致。"
    )
    with (dest / "README.md").open("x") as f:
        print(
            f"""### {raw.name} · 标定时钟命令复核

{status} 标定按设定连续复用同频点，在每个标定点进入计量前完成写入。这里只计标定点内发出的命令，包括闲置 rank 的解锁，不含全机能力检查或作业退出复位。五组正式应用走独立日志路径。

共 {len(data["records"])} 行，非零写入 {data["sets"]} 次、解锁 {data["resets"]} 次。排队峰值 {data["queue_max_ms"]:.6f} ms，调用耗时峰值 {data["call_max_ms"]:.6f} ms，超过 5 ms 的排队窗口 {len(data["flagged"])} 个。原始热身、输入、留出、拟合和实测结果均保持不变。

[逐 rank 命令与计数](events.json) · [原件](../../raw/{raw.name})""",
            file=f,
        )
    seal(dest)
    print(
        raw.name,
        data["queue_max_ms"],
        data["call_max_ms"],
        data["sets"],
        data["resets"],
        data["flagged"],
    )


if __name__ == "__main__":
    emit(*map(Path, sys.argv[1:]))

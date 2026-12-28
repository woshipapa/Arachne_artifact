"""Pair the R104 control at constant width and treat its local-mean reference explicitly."""

from pathlib import Path
import sys
from package58 import EXP
from plan58 import root, check_list, seal
from register import read, write, micros, pure


def values(row):
    ms = row["T_iter_ms"]
    return dict(
        ms=ms,
        j=row["E_iter_j"],
        all_j=row["all_board_j"],
        c4=row["c4_frac"],
        peak=row["peak_gib"],
        sm=row["sm_mhz"],
        max_w=row["max_w"],
        comm=row["a2a_ms"] + row["ring_ms"],
        samples=row["samples"],
    )


def report(raw, out):
    check_list(raw)
    rec = read(raw / "receipt.json")
    assert rec["process_pass"]
    base = raw / "a" / EXP
    rows = read(base / "result.json")["rows"]
    spec = read(root() / rec["plan"])
    expected = micros(8 * len(rec["sites"]))
    assert spec["pairs"] == [
        expected["pairs"][i] for i in spec.get("indices", range(len(expected["pairs"])))
    ]
    assert len(rows) == rec["sites"]["a"]["progress"] == len(spec["pairs"]) * 2
    lines = []
    pairs = []
    writes = 0
    for i, p in enumerate(spec["pairs"]):
        assert pure(p["model"], p["sp"], spec["world"]) == (p["sp"], 1)
        pair = {}
        for j, arm in enumerate(p["arms"]):
            r = rows[2 * i + j]
            assert r["arm"] == arm and r["cell"] == p["model"] + "/" + p["res"]
            assert r["gang"] == p["ranks"] and r["target"] == p["target"]
            assert r["flops"] == p["flops"] and r["FLOP_r"] == 1
            assert (r["u"], r["r"]) == ((2, 1) if arm == "ulysses" else (1, 2))
            assert not r["anomaly_flag"] and r["samples"] > 0
            assert (r["ring_ms"] == 0) == (arm == "ulysses") and (r["a2a_ms"] == 0) == (
                arm == "ring"
            )
            obs = values(r)
            if p["target"]:
                assert abs(obs["sm"] - p["target"]) < 60, obs
            for k in p["ranks"]:
                events = r["rank_records"][k]["writes"]
                writes += sum(bool(x["target"]) for x in events)
                assert all(x["target"] == p["target"] for x in events)
            pair[arm] = obs
        u, v = pair["ulysses"], pair["ring"]
        pairs.append(dict(config=p, **pair))
        lines.append(
            "|{}|{}|{}|{:.2f}/{:.2f}|{:.2f}/{:.2f}|{:.2f}/{:.2f}|{:.2f}/{:.2f}|{:.2%}/{:.2%}|{:.2f}/{:.2f}|".format(
                p["model"],
                p["res"],
                p["target"] or "Boost",
                u["ms"],
                v["ms"],
                u["j"],
                v["j"],
                u["comm"],
                v["comm"],
                u["peak"],
                v["peak"],
                u["c4"],
                v["c4"],
                u["max_w"],
                v["max_w"],
            )
        )
    assert writes > 0
    out.mkdir()
    write(
        out / "pairs.json",
        dict(
            pairs=pairs, clock_writes=writes, code=rec["code"], package=rec["package"]
        ),
    )
    title = (
        "单机 NVLink，rank 0/1"
        if spec["world"] == 8
        else "双机 Gloo/TCP 主机中转，rank 0/8"
    )
    intro = f"""### [M] 同 SP2 的 R104 对照，{title}

每列依次为 Ulysses / Ring。每个方法预热 1 次，计量 3 次，表中为每次均值。只激活同一对 GPU，耗时取最慢 rank，能耗列计两张活动卡，另存所有卡含空闲能耗。通信列对应 a2a_ms / ring_ms。功率为遥测采样峰值。R104 的 Ring 实现对分片内 softmax 输出取平均，仅用于通信和负载对照，不据此声称与全局 softmax 数值等价。所有配对具有相同逻辑注意力计算量。锁频写入 {writes} 次，连续同频窗口复用设定。微基准不采用应用层闭环。

|模型|分辨率|MHz|T ms|E J|通信 ms|峰值 GiB|0x4 占比|峰值 W|
|---|---|---|---|---|---|---|---|---|
"""
    (out / "README.md").open("x").write(intro + "\n".join(lines) + "\n")
    seal(out)
    print(
        title,
        "pairs",
        len(lines),
        "lock writes",
        writes,
        "maximum W",
        max(r["max_w"] for r in rows),
    )


if __name__ == "__main__":
    report(*map(Path, sys.argv[1:]))

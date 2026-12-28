"""Independent pilot meter audit. View held observations only after plan freeze."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys

from package58 import EXP
from plan58 import base_dir, check_list, committed, root, seal
from register import filehash, read, write


def read_lane(v, c):
    assert v["i"] == c["i"] and v["a"] == c["a"] and v["b"] == c["b"]
    assert v["ns"] == c["b"] - c["a"]
    assert v["mj"] == c["e1"] - c["e0"] >= 0
    pts = [t for t in c["points"] if c["a"] <= t[0] <= c["b"]]
    assert len(pts) == v["n"]
    assert sum(bool(t[3] & 4) for t in pts) == v["c4"]
    assert max((t[2] for t in pts), default=0) / 1000 == v["max_w"]
    return pts


def audit(raw, dest):
    plans = base_dir() / "plans" / raw.name
    check_list(plans)
    proof = read(raw / "receipt.json")
    assert proof["process_pass"]
    meta = read(root() / proof["plan"])
    assert meta["kind"] in ("flexpilot", "video-pilot")
    check_list(raw)
    oracle = base_dir() / "oracle" / (raw.name + ".json")
    assert read(oracle)["plan"] == committed(plans / "SHA256SUMS")
    test = committed(oracle)
    site = sorted(proof["sites"])
    f = meta["kind"] == "flexpilot"
    world = meta["world"]
    src = raw / site[0] / EXP
    rows = read(src / "result.json")["rows"]
    total = defaultdict(Counter)
    peaks = Counter()
    above = []
    with ExitStack() as stack:
        stream = [
            stack.enter_context(
                gzip.open(
                    raw / site[i // 8] / EXP / f"telemetry-{i:02d}.jsonl.gz", "rt"
                )
            )
            for i in range(world)
        ]
        for j, row in enumerate(rows):
            active = world if f else row["sp"]
            key = f"{row['split']}-{row['target']}"
            samples = c4 = peak = 0
            for i, h in enumerate(stream):
                r = row["ranks"][i]
                assert r["rank"] == i and r["i"] == j
                points = read_lane(r, json.loads(next(h)))
                if i >= active:
                    continue
                samples += r["n"]
                c4 += r["c4"]
                for t, hz, mw, mask in points:
                    peak = max(peak, mw)
                    if mw > 700000:
                        above.append(
                            dict(
                                index=j + 1,
                                rank=i,
                                split=row["split"],
                                target=row["target"],
                                sp=row["sp"],
                                op=row.get("op"),
                                shape=row.get("shape", row.get("length")),
                                sm=hz,
                                mw=mw,
                                t_ns=t,
                                mask=mask,
                                c4=bool(mask & 4),
                            )
                        )
                    total[key]["above_600W"] += int(mw > 600000)
                    total[key]["above_700W"] += int(mw > 700000)
                    total[key]["hit"] += int(
                        row["target"] > 0 and abs(row["target"] - hz) <= 15
                    )
            assert (
                samples == row["samples"] > 0
                and c4 / samples == row["c4_frac"]
                and peak / 1000 == row["max_w"]
            )
            total[key].update(dict(points=1, samples=samples, c4=c4))
            peaks[key] = max(peaks[key], peak)
        assert not any(next(h, None) for h in stream)
    dest.mkdir(parents=True)
    write(
        dest / "meter.json",
        dict(
            raw=committed(raw / "SHA256SUMS"),
            oracle=test,
            totals=total,
            peaks_mw=peaks,
            above=above,
        ),
    )
    with (dest / "README.md").open("x") as h:

        def line(s=""):
            print(s, file=h)

        line(f"# {raw.name} 标定功率与节流原始值")
        line()
        line(
            "只统计活动卡本地计量窗口内的原始读数，保留全部掩码，按采样数汇总 0x4。0 MHz 表示 Boost。分开列出观察到的功率范围和配置值。驱动功率采样和能量计数器独立，不用功率样本积分替换能量。"
        )
        line()
        line(
            "|集合和目标 MHz|窗口|样本|0x4 数量 / 比例|>600 W / >700 W|峰值 W|读回 ±15 MHz|"
        )
        line("|---|---:|---:|---:|---:|---:|---:|")
        for k, v in sorted(total.items()):
            observed = v["hit"] if int(k.split("-")[1]) else "—"
            line(
                f"|{k}|{v['points']}|{v['samples']}|{v['c4']} / {v['c4'] / v['samples']:.4%}|{v['above_600W']} / {v['above_700W']}|{peaks[k] / 1000:.3f}|{observed}|"
            )
        line()
        line(
            f"超过 700 W 的读数共有 {len(above)} 个。[明细](meter.json)包含超过配置值的每一条 rank、本地纳秒时间、实际 SM 和事件掩码。[原始遥测与复位记录](../../raw/{raw.name})。"
        )
    seal(dest)
    print(
        raw.name,
        sum(v["samples"] for v in total.values()),
        len(above),
        max(peaks.values()),
    )


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))

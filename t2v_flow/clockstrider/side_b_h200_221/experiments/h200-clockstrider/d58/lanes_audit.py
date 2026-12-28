"""Derive the prospective channel choice solely from the registered link tests."""

from math import ceil, fsum
from pathlib import Path
import json
import sys
from plan58 import check_list, committed, root, seal
from register import filehash, read, write
from package58 import EXP


def choose(timing):
    assert set(timing) == {0, 4, 8, 16}
    totals = {k: fsum(z) for k, z in timing.items()}
    assert min(totals.values()) > 0
    picked = min(k for k in timing if totals[k] <= min(totals.values()) * 1.02)
    return picked, totals


def audit(raw, dest):
    check_list(raw)
    proof = read(raw / "receipt.json")
    assert proof["process_pass"] and set(proof["sites"]) == {"a", "d"}
    p = root() / proof["plan"]
    assert proof["plan_sha256"] == committed(p)
    plan = read(p)
    assert plan["kind"] == "video-link" and plan["world"] == 16
    path = raw / "a" / EXP
    log = [json.loads(line) for line in (path / "iter_progress.jsonl").open()]
    f = read(path / "result.json")
    assert f["plan"] == proof["plan_sha256"] and f["code"]["code"] == proof["code"]
    assert len(f["rows"]) == len(log) == 8 and plan["repeats"] == 3
    cells = []
    times = {k: [] for k in plan["channels"]}
    for i, (entry, rec) in enumerate(zip(log, f["rows"], strict=True)):
        case, pos = divmod(i, 4)
        k = plan["channels"][pos if not case else 3 - pos]
        assert all(rec[key] == v for key, v in entry.items())
        assert rec["case"] == case and rec["iter"] == i and rec["lanes"] == k
        assert len(rec["ranks"]) == 16 and not rec["anomaly_flag"]
        amounts = [0, 0]
        for rank, x in enumerate(rec["ranks"]):
            g = x["ranks"]
            assert x["rank"] == rank and rank in g
            w = len(g)
            frame = plan["frames"][case][plan["gangs"].index(g)]
            assert frame == x["frames"] and 12 % w == 0
            n = ceil(ceil(frame / 4) * 22 * 41 / w) * (12 // w) * 128
            assert (
                n == x["n"]
                and 2 * 4 * n * sum(r // 8 != rank // 8 for r in g) == x["directed"]
            )
            amounts[rank // 8] += x["directed"]
            assert len(x["ns"]) == 3 and min(x["ns"]) > 0
        assert amounts[0] == amounts[1] == rec["directed"]
        ms = max(fsum(z["ns"]) / 3 / 1e6 for z in rec["ranks"])
        assert ms == rec["T_iter_ms"] and rec["MiB_s"] == amounts[0] / 2**20 * 1000 / ms
        times[k].append(ms)
        cells.append(
            dict(
                case=case,
                lanes=k,
                MiB_s=rec["MiB_s"],
                bytes_per_direction=amounts[0],
                ms=ms,
            )
        )
    channels, totals = choose(times)
    dest.mkdir(parents=True)
    write(
        dest / "choice.json",
        dict(
            code=proof["code"],
            package=proof["package"],
            plan=proof["plan_sha256"],
            raw=filehash(raw / "SHA256SUMS"),
            channels=channels,
            sums_ms=totals,
            cells=cells,
        ),
    )
    with (dest / "README.md").open("x") as out:
        print("### [M] 16 卡纯 Ulysses 并发通信通道比较\n", file=out)
        print(
            "载荷为 Wan 360p 的 QKV 及输出。四组并发。数字为每个方向，包括双方所有参与卡。计时覆盖 D2H、Gloo/TCP、H2D 和完成检查，按最慢进程的 3 次均值汇报。0 为原始 Gloo。只作通信探针。\n",
            file=out,
        )
        print(
            "|输入|通道数|单向字节|耗时 ms|单向 MiB/s|\n|---|---:|---:|---:|---:|",
            file=out,
        )
        for x in cells:
            print(
                f"|{x['case']}|{x['lanes']}|{x['bytes_per_direction']}|{x['ms']:.3f}|{x['MiB_s']:.3f}|",
                file=out,
            )
        print(
            f"\n所有 128 条 rank 记录及保护字核对通过。按[登记](../../VIDEO-LINK-1.md)选中 {channels}。完整记录见[选择凭据](choice.json)和[原始计量](../../raw/{raw.name})。",
            file=out,
        )
    seal(dest)
    print(channels, totals)


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))

"""Verify all eighteen identical SP2 cases on each fabric, reporting each separately."""

import csv
from pathlib import Path
import sys
from register import read, write, filehash
from plan58 import base_dir, check_list, seal
from global_report import inspect


def compare(names):
    local, remote = {}, {}
    sources = {}
    base = base_dir()
    for name in names:
        p = base / "global-M" / name
        check_list(p)
        data = read(p / "pairs.json")
        assert data == inspect(base / "raw" / name)
        assert data["raw"] == name
        kind = data["world"]
        assert kind in (8, 16)
        dest = local if kind == 8 else remote
        sources[name] = dict(
            sha=filehash(p / "SHA256SUMS"),
            code=data["code"],
            package=data["package"],
            raw_sha=data["manifest"],
            plan=data["plan"],
            qualified=data["qualified"],
            alerts=data["alerts"],
        )
        for rec in data["pairs"]:
            idx = rec["config"]["source"]
            assert idx not in dest
            dest[idx] = (rec, name)
    assert set(local) == set(remote) == set(range(18))
    rows = []
    for i in sorted(local):
        a, b = local[i][0], remote[i][0]
        keys = set(a["config"]) - {"ranks", "inner"}
        assert b.keys() == a.keys() and set(a["config"]) == set(b["config"])
        assert all(a["config"][k] == b["config"][k] for k in keys)
        assert a["bytes"] == b["bytes"]
        for net, dest, gang in [
            ("NVLink", local, [0, 1]),
            ("Gloo/TCP", remote, [0, 8]),
        ]:
            rec, name = dest[i]
            case = rec["config"]
            assert case["ranks"] == gang and case["sp"] == 2
            u, r = rec["ulysses"], rec["ring"]

            def delta(k):
                return (r[k] / u[k] - 1) * 100

            row = dict(
                hardware=net,
                run=name,
                source_index=i,
                model=case["model"],
                resolution=case["res"],
                frames=case["frames"],
                tokens=case["total"],
                sm_target=case["target"],
                repetitions_per_batch=case["inner"],
                bytes_each_way=rec["bytes"],
                max_rel_l2=rec["relative"],
                delta_T_pct=delta("ms"),
                delta_E_active_pct=delta("j"),
                delta_E_all_pct=delta("all_j"),
                delta_comm_pct=delta("comm"),
            )
            for mode, path in [("u", u), ("r", r)]:
                row.update({f"{mode}_{k}": v for k, v in path.items()})
            rows.append(row)
    assert len(rows) == 36
    results = {}
    for net in ("NVLink", "Gloo/TCP"):
        group = [r for r in rows if r["hardware"] == net]
        assert len(group) == 18
        results[net] = dict(
            n=len(group),
            faster=sum(r["delta_T_pct"] < 0 for r in group),
            active_saving=sum(r["delta_E_active_pct"] < 0 for r in group),
            full_saving=sum(r["delta_E_all_pct"] < 0 for r in group),
            both=sum(
                r["delta_T_pct"] < 0 and r["delta_E_active_pct"] < 0 for r in group
            ),
            max_rel_l2=max(r["max_rel_l2"] for r in group),
        )
    return dict(sources=sources, counts=results, rows=rows)


def emit(dest, names):
    doc = compare(names)
    dest.mkdir(parents=True)
    write(dest / "controls.json", doc)
    data = doc["rows"]
    with (dest / "paired.csv").open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)
    with (dest / "README.md").open("x") as f:

        def p(t=""):
            print(t, file=f)

        p("## [M] 同 SP2 单层全局 softmax 对照")
        p()
        p(
            "各链路分别比较同一输入、同一频点的两种实现。组内差值为 Ring 除以 Ulysses 减一。负值代表前者更低。前向和 Q、K、V 反向均计入。不合并两条链路，不推断全模型收益。"
        )
        p()
        p(
            "|链路|配对|时间较低|活动卡能耗较低|全卡能耗较低|时间及活动卡能耗都较低|最大相对误差|"
        )
        p("|---|---:|---:|---:|---:|---:|---:|")
        for net, v in doc["counts"].items():
            p(
                f"|{net}|{v['n']}|{v['faster']}|{v['active_saving']}|{v['full_saving']}|{v['both']}|{v['max_rel_l2']:.5%}|"
            )
        p()
        p(
            "每条链路 18 个配对均核对输入、频率、分片、梯度、运算量、每方向字节及遥测。两地管理标识不同，单机只激活 0/1，双机激活 0/8。全卡能耗分别包括另外 6 或 14 张等待卡。"
        )
        p()
        p(
            "|模型|分辨率|帧|MHz|单向 MiB|单机 ΔT / 活动 ΔE / 全卡 ΔE|双机 ΔT / 活动 ΔE / 全卡 ΔE|"
        )
        p("|---|---|---:|---:|---:|---|---|")
        for x, y in zip(data[::2], data[1::2], strict=True):

            def fmt(t):
                return " / ".join(
                    f"{t[k]:+.2f}%"
                    for k in ("delta_T_pct", "delta_E_active_pct", "delta_E_all_pct")
                )

            p(
                f"|{x['model']}|{x['resolution']}|{x['frames']}|{x['sm_target'] or 'Boost'}|{x['bytes_each_way'] / 2**20:.2f}|{fmt(x)}|{fmt(y)}|"
            )
        p()
        p(
            "[逐项 CSV](paired.csv)中 u 和 r 分别为 Ulysses 与 Ring。comm 为各自通信时间 ms，j 为两张活动卡能耗 J，all_j 含空闲卡，peak 为峰值 GiB，sm 为平均 MHz，c4 为 0x4 样本占比，max_w 为采样功率峰值。各方法只做三次正式批计量，小差距不能视作统计显著。"
        )
        p()
        for name, s in doc["sources"].items():
            p(
                f"- [{name}](../global-M/{name}/README.md) 的 SHA256SUMS 为 `{s['sha']}`，告警 {len(s['alerts'])} 条。"
            )
        p()
        p(
            "[登记](../GLOBAL-1.md) · [原版全深度 R104 单机通信对照](../R104-local/README.md) · [双机传输设计](../PAIRED-16.md)"
        )
    seal(dest)
    print(doc["counts"])


if __name__ == "__main__":
    emit(Path(sys.argv[1]), sys.argv[2:])

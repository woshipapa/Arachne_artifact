"""Recreate R120 from historical CPU-readable receipts only."""

import json
from pathlib import Path
from statistics import mean
from collections import Counter, defaultdict

from cost_model_r120 import (
    old,
    training,
    VAERegimeModelR120,
    DiTNetworkModelR120,
    ape,
    values,
)
from network_aware_5090_r120 import read_receipt, analyze, summary

NOTES = Path(__file__).resolve().parents[3] / "icml27_clockstrider/notes"
LIVE = NOTES / "r76_arachne_turnkey/5090_9of9_r103_broker_live"
OUT = NOTES / "r120_accuracy_and_5090_net"
METRICS = ("ms", "energy_j")
CELLS = {old.name(c): c for c in old.cells()}


def compare(knots):
    result = dict(n=len(knots))
    for q in METRICS:
        if not knots:
            result[q] = None
            continue
        a, b = [
            mean(ape(k[m][q], k["measured"][q]) for k in knots)
            for m in ("R103", "R120")
        ]
        delta = 0.0 if abs(b - a) < 1e-9 else b - a
        flag = "flat" if abs(delta) < 1e-9 else "better" if delta < 0 else "worse"
        result[q] = dict(R103=a, R120=b, delta_pp=delta, flag=flag)
    return result


def accuracy():
    frozen, audit, sparse = {}, {}, {}
    for name, c in CELLS.items():
        boost, sparse[name] = training(c)
        vae = VAERegimeModelR120(boost)
        dit = DiTNetworkModelR120(boost, c[0])
        frozen[name] = dict(VAE=vae, DIT=dit)
        pilot = []
        for k, parts in boost.items():
            t, e = values(parts, k[7])
            record = dict(key=k, ms=t, energy_j=e * k[7])
            if k[4] == "DIT":
                record["pooled_ms"] = dit.global_pair(k, dit.coef)[0]
                record["components_ms"] = {
                    a: b for a, b in parts["steady"].items() if a.endswith("_ms")
                }
            pilot.append(record)
        audit[name] = dict(
            boost=pilot,
            vae=vae.audit,
            dit=dit.audit,
            timing_coef=dit.coef[0].tolist(),
            no_launch_loo_ms_pct=dit.ablate([0]),
            no_collective_loo_ms_pct=dit.ablate([4, 5]),
        )
    # No validation record is opened until all models and gates are frozen.
    source = json.loads((old.ROOT / "comparison.json").read_bytes())["[C]"]
    rows, groups = [], {}
    for name, c in CELLS.items():
        cell = source["heldout"][name]
        design = old.a.anchor_design(old.stage_for(c, False), c[-1])
        groups[name] = {}
        for op in ("DIT", "VAE"):
            knots = []
            for row in cell["ops"][op]["knots"]:
                k = tuple(row["key"])
                if (
                    k in sparse[name]
                    or k[6] not in design["held_frames"]
                    or k[7] != design["primary_sp"]
                    or k[:2] != c[1:]
                    or k[4] != op
                    or k[-1] != old.r37.GRIDS[c[0]][0]
                    or any(k[6] == a[6] for a in sparse[name])
                ):
                    raise ValueError("wrong split")
                pred = frozen[name][op].predict(k)
                knot = dict(
                    cell=name,
                    key=k,
                    measured=row["measured"],
                    R103=row["forecast"]["R103"],
                    R120=pred,
                )
                knots.append(knot)
                rows.append(knot)
            groups[name][op] = compare(knots)
            for knot in knots:
                knot["errors_pct"] = compare([knot])
        groups[name]["missing"] = cell["missing"]
    totals = {}
    for op, count in (("VAE", 24), ("DIT", 23)):
        subset = [r for r in rows if r["key"][4] == op]
        if (
            len(subset) != count
            or len({(r["cell"], tuple(r["key"])) for r in subset}) != count
        ):
            raise ValueError("incomplete benchmark")
        totals[op] = {"both": compare(subset)}
        for world in (8, 16):
            totals[op][str(world)] = compare(
                [r for r in subset if CELLS[r["cell"]][0] == world]
            )
    return (
        dict(knots=rows, cells=groups, aggregate=totals, audit=audit),
        sparse,
        source["actions"],
    )


def network(sparse, actions):
    results = {}
    for p in sorted(LIVE.glob("*/*/*/result_r102.json")):
        doc, plans, traces = read_receipt(p)
        name = p.parts[-4]
        if name != "rtx5090_16g__" + doc["cell_id"]:
            raise ValueError("receipt identity")
        entry = results.setdefault(
            name, dict(arms={}, workload=actions[name]["R103"]["workload"])
        )
        for label, samples in traces.items():
            actual = Counter(
                f"{b}x{f}"
                for s in doc["arms"][label]["iterations"]
                for b, f in s["clips"]
            )
            if actual != entry["workload"]["clips"]:
                raise ValueError("clip mismatch")
            if label in entry["arms"]:
                raise ValueError("duplicate arm")
            groups = defaultdict(list)
            raw = []
            for s in samples:
                for g in s["gangs"]:
                    groups[g["op"], g["sp"], g["cross_node"]].append(g)
                raw.extend(s["ranks"])
            entry["arms"][label] = dict(
                t_total_s=sum(it["time_s"] for it in doc["arms"][label]["iterations"]),
                e_total_j=sum(
                    it["energy_j"] for it in doc["arms"][label]["iterations"]
                ),
                rank_sums_s=dict(
                    zip(
                        ("comp", "comm", "wait"),
                        [sum(v[i] for v in raw) for i in (1, 2, 3)],
                    )
                ),
                strata=[
                    dict(op=op, sp=sp, cross_node=cross, **summary(rows))
                    for (op, sp, cross), rows in sorted(groups.items())
                ],
                iterations=samples,
            )
        if "L1" in traces:
            entry["replay"] = analyze(doc, plans, traces, CELLS[name], sparse[name])
    if not results:
        raise ValueError("no completed cells")
    return results


def label(name):
    w, m, res = CELLS[name]
    family = "HY" if m.startswith("hunyuan") else m[:3].title()
    return f"{'H' if w == 8 else 'R'} {family} {res}"


def pair(row):
    if not row["n"]:
        return "—"
    return " / ".join(
        f"{v['R103']:.3f}→{v['R120']:.3f} ({v['delta_pp']:+.3f})"
        + {"better": "↓", "worse": "↑", "flat": "="}[v["flag"]]
        for v in (row["ms"], row["energy_j"])
    )


def report(acc, net):
    lines = [
        """# R120 稀疏预测与双节点调度

## 留出误差 [C] 对照 [M]

H 为 8×H100，R 为 16×RTX 5090。每格按时间 / 能量给出 R103→R120 MAPE（%），括号内为变化百分点，↓ 改善、↑ 回退、= 持平。每个键等权，时间取稳态最慢 rank 的含开销毫秒，能量取整组焦耳。使用原始 SP 菜单与原始 R103 列。360p 留 F97，720p 留 F81、105，1080p 留 F45，Cog 用 SP3，其余用 SP4。R Cog 1080p 缺少匹配的卸载 DiT 记录，保留空格。

|范围|VAE|DiT|
|---|---|---|"""
    ]
    for key, title in (
        ("both", "合计 24 / 23"),
        ("8", "H 12 / 12"),
        ("16", "R 12 / 11"),
    ):
        lines.append(
            f"|{title}|"
            + "|".join(pair(acc["aggregate"][op][key]) for op in ("VAE", "DIT"))
            + "|"
        )
    for name, group in acc["cells"].items():
        lines.append(f"|{label(name)}|{pair(group['VAE'])}|{pair(group['DIT'])}|")
    flags = Counter(
        row[op][q]["flag"]
        for row in acc["cells"].values()
        for op in ("VAE", "DIT")
        if row[op]["n"]
        for q in METRICS
    )
    lines.append(
        f"\n按有数据的单元、算子和指标分别计数，{flags['better']} 项改善，{flags['flat']} 项持平，{flags['worse']} 项回退。"
    )
    lines.append("""
### 训练与诊断

所有单元均从原设计 cs 取每算子 SP 数加两个 Boost 键，共 234 个，排除低频及验证帧。只在模型冻结后读取 comparison.json 的留出真值和历史预测。已知问题驱动了这次模型设计，复用原测试集属于回顾性分析。逐键数据、训练点和折内误差见 JSON。

VAE 用卷积工作量 W（含批量和条件时间步）拟合非负的常数、W 和 W/B。单样本批量借用共同的时间斜率，避免独立拟合一条直线。混批时对每个目标逐键留一，只有留一平均绝对百分比误差优于同损失的常数加 W 回归才启用额外项。单一批量及未见批量沿用 R103。DiT 固定同批量、同 SP 的集合通信路径，在内部锚点做留一，重拟合全局非负回归并与两端割线比较。仅在局部误差更小时用相邻两点内插。时间与每卡能量独立选择。锚点只含一个可内插中点时，门控证据也仅有一折。

|对象|F|B|SP|实测 ms|R103 ms|R120 ms|
|---|---:|---:|---:|---:|---:|---:|""")
    for k in acc["knots"]:
        name = k["cell"]
        if ("hunyuan" in name and "720p" in name and k["key"][4] == "VAE") or (
            "wan" in name
            and "360p" in name
            and name.startswith("rtx")
            and k["key"][4] == "DIT"
        ):
            lines.append(
                f"|{label(name)}|{k['key'][6]}|{k['key'][5]}|{k['key'][7]}|"
                + "|".join(f"{k[m]['ms']:.6f}" for m in ("measured", "R103", "R120"))
                + "|"
            )
    wan = next(
        v
        for n, v in acc["audit"].items()
        if n.startswith("rtx") and "wan" in n and "360p" in n
    )
    loo = wan["dit"][4]["loo_pooled_vs_local_pct"][0]
    lines.append(f"""
R Wan 360p 的 DiT 训练点如下。SP4 的短、长端拟合贴近实测，中点 F65 已偏低，固定启动项难以同时修复三点。去掉中点后，全局模型与同 SP 割线的时间误差分别为 {loo[0][0]:.3f}% 和 {loo[0][1]:.3f}%。去除启动项或集合通信特征后误差分别为 {wan["no_launch_loo_ms_pct"][4][0]:.3f}% 和 {wan["no_collective_loo_ms_pct"][4][0]:.3f}%。原拟合启动项为 {wan["timing_coef"][0]:.3f} ms，固定 SP 路径的局部斜率吸收了随帧数变化的通信与计算开销。同一折的能量误差为 {loo[1][0]:.3f}% 和 {loo[1][1]:.3f}%，因此保留原能量模型。F97 达秒级。训练记录包含梯度传输和主机累加，缺少该留出点的物理链路分解。现有证据支持 SP 共享曲线有局部偏差，无法认定跨节点或单次异常为根因。

|F|SP|[M] ms|全局拟合 ms|主机累加 ms|梯度传输 ms|
|---|---|---|---|---|---|""")
    for v in wan["boost"]:
        if v["key"][4] == "DIT":
            t = v["components_ms"]
            lines.append(
                f"|{v['key'][6]}|{v['key'][7]}|{v['ms']:.3f}|{v['pooled_ms']:.3f}|{t['cpu_add_ms']:.3f}|{t['gradient_d2h_ms']:.3f}|"
            )

    lines.append("\n## 16×RTX 5090 双节点")
    lines.append(
        f"\n共 {len(net)} 个单元，{sum(len(v['arms']) for v in net.values())} 个实验臂。"
    )
    if not any("hunyuan" in n and "720p" in n for n in net):
        lines.append("统计时尚无 Hunyuan 720p 完整回执。")
    lines.append("""

[M] 读取全部完整 R102 回执。每个实验臂 10 次预热后取 50 次，按执行序号匹配计划，另存来源序号。JSON 中每个 ranks 行依次为 rank、计算秒、通信秒、等待秒、阶段名与活动毫秒。阶段参与者与计划逐一核对。0–7 和 8–15 分属两节点。SP≤8 也可以跨节点。分组按参与 rank 的活动时长求和，等待单列，活动量不等于迭代墙时。下表取 L1 的 DiT，其他臂和 VAE 见 JSON。

[C] 通信计数仅覆盖集合通信，不含潜变量传输和梯度卸载。仅 SP>1 的 DiT 参与计数分配。一个 rank 只有一段符合条件时直接归属，多段时按活动时间分摊。等待缺少阶段标签，单阶段 rank 可直接读出，多阶段记空值，完整总量保留在 rank 层。gang 数组按 ranks 顺序记录 active_ms、comp_ms、comm_ms、t_wait_s 和归属标记，split 表示分摊。σ 为计算时间占活动时间的比例，反映计算完全随频率伸缩、通信固定时的近似弹性。用本次回放的活动时长和 σ 评估可用空间，属于事后分析。回放使用同一步各阶段的 σ 和活动时长，结果属于事后估算。节点内 DiT 样本只有 SP1。SP1 的集合通信量为零，无法做同 SP 对照。

|单元|节点内 / 跨节点组数|活动 rank·s 内 / 跨|通信 rank·s 内 / 跨|跨节点活动 / 通信占比 %|σ 内 / 跨|跨节点 α ms / β ms每GB|
|---|---|---|---|---|---|---|""")
    for n, v in net.items():
        if "replay" not in v:
            lines.append(f"|{label(n)}|仅闭环，见 JSON|—|—|—|—|—|")
            continue
        r = v["replay"]
        a, b = r["intra"], r["cross"]
        p = r["params"]
        sigma = "—" if a["sigma"] is None else f"{a['sigma']:.5f}"
        lines.append(
            f"|{label(n)}|{a['n']} / {b['n']}|{a['active_rank_ms'] / 1000:.3f} / {b['active_rank_ms'] / 1000:.3f}|{a['comm_rank_ms'] / 1000:.3f} / {b['comm_rank_ms'] / 1000:.3f}|{r['cross_time_pct']:.3f} / {r['cross_comm_pct']:.3f}|{sigma} / {b['sigma']:.5f}|{p['alpha_cross_ms']:.3f} / {1e9 * p['beta_cross']:.3f}|"
        )
    lines.append("""
### L1 各宽度的 σ [C]

每格为 σ 与组数，空格代表无观测。节点内列仅含 SP1，其他列都跨节点。

|单元|SP1 内|SP2|SP3|SP4|SP6|SP8|
|---|---|---|---|---|---|---|""")
    for name, entry in net.items():
        if "L1" not in entry["arms"]:
            continue
        groups = {g["sp"]: g for g in entry["arms"]["L1"]["strata"] if g["op"] == "DIT"}
        lines.append(
            f"|{label(name)}|"
            + "|".join(
                f"{groups[w]['sigma']:.4f} ({groups[w]['n']})" if w in groups else "—"
                for w in (1, 2, 3, 4, 6, 8)
            )
            + "|"
        )
    lines.append("""
[C] 只用能直接归属的 L1 rank 样本，按单元对有效通信毫秒做非负 α+β×字节回归。字节取 R100 的 Ulysses 与 Ring 单卡载荷公式，计数器含同步影响，β 不能解释为裸链路带宽。节点内多卡观测缺失时 α、β 记空。按依赖、rank 串行和最慢参与者重建区间，以同时在途的跨节点载荷和减去最大单组载荷，再乘 β，作为争用惩罚。缺少包级时戳，惩罚只用于排序。

[C] 在 L1 原图上比较仅计算准入（σ=1）与感知通信的降频。两者都按同一 σ 评估收益，并保留可行的原方案。只考虑配对 L1+L2 全员获准的 DiT。依次试 2100、1800、1650 MHz，相对 2850 MHz 的计算伸长为 σT(2850/f−1)，留两次各 15 ms 切换，逐次重算剩余松弛。功率由稀疏同形高低频对确定幂指数，仅对计算段降功率，扣除被替代的空闲板功耗并按整板上限计切换。空闲功率取本单元空闲 rank 中位数。用实测 L1 总焦耳作分母。调度图满足模型期限，实际时钟与通信重叠仍有不确定性。

[C] 放置情景用全局 rank 置换尝试把高载荷组放入单节点，保持工作量、SP、依赖与串行关系，拒绝增加拟合墙时、活动能量或跨节点峰值的候选。节点内多卡服务时间取理想零成本，保留跨节点拟合成本。墙时降幅只表示此乐观假设下找到的空间。含争用评分另列。两项均独立于降频回放。

|单元|[M] L1 kJ/步|[C] 网络策略总节能 %|额外 kJ/步|额外 %|更深档次数|并发 GB/步 原→重排峰值均值|重排墙时降幅 %|含争用评分降幅 %|
|---|---|---|---|---|---|---|---|---|""")
    for n, v in net.items():
        if "replay" not in v:
            continue
        r = v["replay"]
        c, p = r["clock"], r["placement"]
        clock = (
            f"{c['total_pct']:.4f}|{c['incremental_kj_iter']:.6f}|{c['incremental_pct']:.4f}|{c['deeper']}"
            if c
            else "—|—|—|—"
        )
        place = (
            f"{p['peak_bytes'] / r['n'] / 1e9:.3f}→{p['packed_peak_bytes'] / r['n'] / 1e9:.3f}|{p['wall_reduction_pct']:.3f}|{p['score_reduction_pct']:.3f}"
            if p
            else "—|—|—"
        )
        lines.append(
            f"|{label(n)}|{r['energy_j'] / 1000 / r['n']:.4f}|{clock}|{place}|"
        )
    replayed = [v["replay"] for v in net.values() if v.get("replay", {}).get("clock")]
    if replayed:
        incremental = sum(
            r["clock"]["aware_j"] - r["clock"]["compute_j"] for r in replayed
        )
        energy = sum(r["energy_j"] for r in replayed)
        n = sum(r["n"] for r in replayed)
        locks = sum(r["clock"]["deeper"] for r in replayed)
        lines.append(
            f"\n[C] 合并 {n} 步，网络策略比仅计算准入额外节省 {incremental / 1000 / n:.6f} kJ/步，占 L1 实测能量的 {100 * incremental / energy:.4f}%，共 {locks} 个任务获得更低频率。"
        )
    lines.append("""
### 放置与调频联合敏感性 [C]

同价情景令节点内集合通信与跨节点相同，固定服务时间，重排仅改变争用评分。理想节点内情景按重排后路径重新计算 σ 与松弛，再选频。表中降频能量只计算该放置上的附加收益，不能与原图降频节能相加。

|单元|跨节点拟合 MAE ms|同价情景评分降幅 %|理想重排后调频 kJ/步|理想重排墙时加速比|
|---|---|---|---|---|""")
    for name, entry in net.items():
        r = entry.get("replay")
        if not r or not r["placement"]:
            continue
        p = r["placement"]
        parity = p["parity_score_reduction_pct"]
        score = "—" if parity is None else f"{parity:.3f}"
        gain = f"{p['packed_clock_j'] / 1000 / r['n']:.5f}" if r["clock"] else "—"
        lines.append(
            f"|{label(name)}|{r['params']['cross_mae_ms']:.3f}|{score}|{gain}|{p['speedup']:.4f}×|"
        )
    lines.append("""
### 回放范围

R102 使用上游拓扑遗传调度计划和任务图回放。每步原始四个片段，VAE 为 DefaultWan22VAEEncoder，无梯度推理，未剪裁或修改 SP。BF16、逐块非重入重算、SDPA、无优化器更新，Hunyuan 和 Cog 1080p 使用激活卸载。JSON 保留各臂精确 rank 和 SP 分组、各单元完整 B×F 分布与逐片段 token 统计。表中依次为层数、头数、头维度，分辨率为实际高×宽。

|单元|模型|高×宽|SP|token 最小 / 中位 / 均值 / P90 / 最大|最大最小比 / CV|
|---|---|---|---|---|---|""")
    for n, v in net.items():
        w = v["workload"]
        t = w["tokens"]
        sp = sorted(
            {
                g["sp"]
                for arm in v["arms"].values()
                for g in arm["strata"]
                if g["op"] == "DIT"
            }
        )
        lines.append(
            f"|{label(n)}|{w['layers_heads_head_dim']}|{w['hw']}|{sp}|{t['min']} / {t['median']} / {t['mean']:.2f} / {t['p90']} / {t['max']}|{t['skew']:.3f} / {t['cv']:.3f}|"
        )
    lines.append(
        "\nJSON decisions 保存逐步置换和两种策略的 MHz，0 代表默认频率。现有菜单最大 SP8。"
    )

    return "\n".join(lines) + "\n"


def main():
    acc, sparse, actions = accuracy()
    net = network(sparse, actions)
    result = {
        "accuracy": acc,
        "network": net,
        "schema": dict(
            measured="R103 steady truth, raw ranks and gang membership, L1 energy and wall",
            modeled="predictions, multi-DiT shares, fitted links, DAG replay and decisions",
            ranks=[
                "rank",
                "t_comp_s",
                "t_comm_s",
                "t_wait_s",
                "phases(name,active_ms)",
            ],
            node_size=8,
            missing="null: unidentified or unavailable",
        ),
    }
    OUT.mkdir(exist_ok=True)
    payload = json.dumps(
        result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace('},{"iter":', '},\n{"iter":')
    markdown = report(acc, net)
    if any(term in markdown for term in ("://", "/Users/", "@", "localhost")):
        raise ValueError("private reference")
    (OUT / "eval_r120.json").write_text(payload + "\n")
    (OUT / "R120_ACCURACY_AND_5090_NET_CN.md").write_text(markdown)
    print(json.dumps(acc["aggregate"], indent=2))
    print(len(net), "cells", sum(len(v["arms"]) for v in net.values()), "arms")


if __name__ == "__main__":
    main()

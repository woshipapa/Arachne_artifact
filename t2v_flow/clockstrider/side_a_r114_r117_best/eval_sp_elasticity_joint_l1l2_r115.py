"""Read fixed offline R115 inputs only. Default stdout JSON. --write creates both reports."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from unified_admission_r115 import fit_loso, positive, require, stretch_ratio

NOTES = Path(__file__).resolve().parents[3] / "icml27_clockstrider" / "notes"
OUT = NOTES / "r115_unified_best_practice"
SPEC = OUT.name + "/OPUS_55_UNIFIED_SPEC_CN.md"
HARDEN = "r103_optimal_method_hardening/"
PROFILES = {
    "8xH100": "r53_evidence/r44-h100-64k/r53-r44-sweep-8882de03cfbe/h100_atc49_flexsp_real_profile_v2.json",
    "16x5090": "r75_evidence/flexsp5090_cpu_bundle/profile.json",
}
BIG = "r107_master_bigtable_live/master_bigtable.json"
ANCHORS = {"8xH100": (1980, 1926, 1650), "16x5090": (2850, 2448, 2400)}


def four_way(b0, l0, b1, l1, distinct=True):
    """Rows are (seconds, kJ). Interaction in percentage points of Boost p0."""
    t0, e0 = b0
    t1, e1 = b1
    tl, el = l1
    for arm in (b0, l0, b1, l1):
        for v in arm:
            positive(v)
    i = t1 >= t0
    ii = el < min(l0[1], e1)
    iii = tl <= t0
    return dict(
        T0_B=t0,
        E0_B=e0,
        T1_B=t1,
        E1_B=e1,
        T0_L=l0[0],
        E0_L=l0[1],
        T1_L=tl,
        E1_L=el,
        i=i,
        ii=ii,
        iii=iii,
        distinct=distinct,
        numeric_pass=distinct and i and ii and iii,
        interaction_pp=100 * ((e0 - e1) + (e0 - l0[1]) - (e0 - el)) / e0,
    )


def flex_curve(rows):
    """Pair by identical model, global token length and SP, never requested clocks."""
    by_shape = defaultdict(dict)
    for r in rows:
        if r["oom"] or r["legacy_would_reject"]:
            continue
        group = by_shape[r["s_full"], r["sp"]]
        target = r["target_sm_mhz"]
        require(target not in group, "duplicate rung")
        group[target] = r
    samples = []
    excluded = 0
    for (_, sp), group in by_shape.items():
        if 0 not in group:
            excluded += len(group)
            continue
        boost = group[0]
        for target, r in group.items():
            if not target:
                continue
            x = positive(boost["sm_mhz"]) / positive(r["sm_mhz"]) - 1
            if x <= 0:
                excluded += 1
                continue
            y = positive(r["ms_scaled"]) / positive(boost["ms_scaled"]) - 1
            # Fixed Boost-only exposure proxy. No locked timing in the predictor.
            share = 1 - boost["comm_ms_scaled"] / boost["ms_scaled"]
            samples.append((sp, share, x, y))
    proxy = fit_loso(samples)
    # No portable conversion from MACs and link bytes to identical work units.
    strict = fit_loso((sp, None, x, y) for sp, s, x, y in samples)
    strict.update(
        reason="missing independently normalized compute/communication work",
        proxy=proxy,
        excluded=excluded,
    )
    return strict, by_shape


def profile_crosses(groups, world):
    """One isolated equal-length gang. No unobserved MHz, placement or padding."""
    plans = defaultdict(dict)
    for (seq, sp), group in groups.items():
        if 0 not in group:
            continue

        def cost(target, group=group, sp=sp):
            r = group[target]
            # Scaled energy is per rank; compare one SP gang, not board watts.
            return positive(r["ms_scaled"]) / 1000, positive(r["energy_j_scaled"]) * sp / 1000

        boost = cost(0)
        eligible = [freq for freq in group if cost(freq)[0] <= boost[0] and cost(freq)[1] < boost[1]]
        chosen = min(eligible, key=lambda f: cost(f)[1], default=0)
        plans[seq][sp] = (boost, cost(chosen), chosen)
    for seq, menu in sorted(plans.items()):
        p0 = min(menu, key=lambda sp: (menu[sp][0][1], menu[sp][0][0], sp))
        p1 = min(menu, key=lambda sp: (menu[sp][1][1], sp != p0, sp))
        a, b = menu[p0], menu[p1]
        yield (
            str(seq),
            dict(
                four_way(*a[:2], *b[:2], p0 != p1),
                p0=p0,
                p1=p1,
                r0=a[2],
                r1=b[2],
                world=world,
                menu=sorted(menu),
            ),
        )


def elastic_video(measured, actions):
    """R103 reports a locked clock, but no shape-matched unlocked SM reading."""
    pools = defaultdict(list)
    for cell in actions:
        platform = "8xH100" if cell.startswith("h100") else "16x5090"
        model = cell.split("__")[1]
        for op in ("DIT", "VAE"):
            pools[platform, model, op]
        arm = (measured.get(cell) or {}).get("4arm")
        if not arm:
            continue
        for name, c in arm["joint"]["curves"].items():
            op = name.split("/")[0]
            require(len(c["rows"]) == c["n"], "curve count")
            for row in c["rows"]:
                stretch = positive(row["lock_ms"]) / positive(row["boost_ms"]) - 1
                require(abs(stretch * 100 - row["stretch_pct"]) < 1e-6, "stretch check")
                pools[platform, model, op].append((row["sp"], row["delivered_mhz"], stretch))
    for (platform, model, op), rows in sorted(pools.items()):
        ref = ANCHORS[platform][1]
        diagnostic = fit_loso(
            (sp, 1 / sp, ref / positive(mhz) - 1, y) for sp, mhz, y in rows if mhz and mhz < ref
        )
        yield (
            f"{platform}/Arachne/{model}/{op}",
            dict(
                fit_loso([]),
                historical_pairs=len(rows),
                widths=sorted({sp for sp, _, _ in rows}),
                proxy=diagnostic,
                reason="no paired delivered Boost or analytic shares"
                if rows
                else "no paired historical locks",
            ),
        )


def h200_curves(curves):
    """D48 measured team curves, stratified by model/op. Keep scope separate."""
    groups = defaultdict(list)
    skipped = defaultdict(int)
    for c in curves:
        if c["source"] != "H200-D48" or c["provenance"] != "[M]":
            continue
        op = c["shape"]["op"]
        key = f"8xH200/D48/{c['model']}/{op}"
        points = c["points"]
        (boost,) = [p for p in points if not p["request_mhz"]]
        for r in points:
            if not r["request_mhz"]:
                continue
            if (
                not r["observed_mhz"]
                or not boost["observed_mhz"]
                or boost["observed_mhz"] <= r["observed_mhz"]
            ):
                skipped[key] += 1
                continue
            x = boost["observed_mhz"] / positive(r["observed_mhz"]) - 1
            y = positive(r["time_s"]) / positive(boost["time_s"]) - 1
            # Local encoder: zero communication. DIT and text use normalized
            # local-token and remote-token work as an analytic sensitivity test.
            sp = c["sp"]
            groups[key].append((sp, 1 if op == "vae" else 1 / sp, x, y))
    for key, samples in sorted(groups.items()):
        sensitivity = fit_loso(samples)
        strict = fit_loso((sp, None, x, y) for sp, share, x, y in samples)
        strict.update(
            proxy=sensitivity,
            excluded=skipped[key],
            reason="missing MAC/link conversion or constant local share",
        )
        yield key, strict


def evaluate():
    hashes = {}

    def load(path):
        raw = (NOTES / path).read_bytes()
        hashes[path] = hashlib.sha256(raw).hexdigest()
        return raw.decode()

    spec = load(SPEC)
    report = load(HARDEN + "REPORT.md")
    require("400/400" in report and "L2" in report, "check historical arm audit")
    ratios = {}
    for platform, (nom, opp, rung) in ANCHORS.items():
        require(all(str(v) in spec for v in (nom, opp, rung)), "check §1.8 anchors")
        ratios[platform] = dict(f_nom=nom, f_opp=opp, rung=rung, ratio=stretch_ratio(nom, opp, rung))
    comparison = json.loads(load(HARDEN + "comparison.json"))
    actions = comparison["[C]"]["actions"]
    observed = comparison["[M]"]["arachne"]
    fits = dict(elastic_video(observed, actions))
    fits.update(h200_curves(json.loads(load("r71_evidence/analysis.json"))["elasticity"]))
    crosses = {}
    for platform, path in PROFILES.items():
        profile = json.loads(load(path))
        require(not profile["drift_failures"], "profile verification")
        require(profile["world_size"] == int(platform.split("x")[0]), "platform width")
        for model, m in sorted(profile["models"].items()):
            key = f"{platform}/FlexSP/{model}"
            fits[key], groups = flex_curve(m["rows"])
            fits[key]["excluded_legacy_rows"] = sum(bool(r["legacy_would_reject"]) for r in m["rows"])
            for seq, cell in profile_crosses(groups, profile["world_size"]):
                crosses[key + "/" + seq] = cell
    # Historical Native/L1 arms are placement proxies only.
    proxies = {}
    excluded = {}
    for suite, s in json.loads(load(BIG))["suites"].items():
        if not suite.endswith("_broker") and not suite.startswith("flexsp_"):
            continue
        for name, cell in sorted(s["cells"].items()):
            key = suite + "/" + name
            arms = cell.get("metrics", {})
            if cell.get("verified") is not True or cell.get("status") != "[M]":
                excluded[key] = "unverified / pending"
            elif "L2-only" not in arms:
                excluded[key] = "missing L2-only"
            elif not arms["L2-only"]["locks"] or not arms["L1+L2-open"]["locks"]:
                excluded[key] = "inactive L2"
            else:

                def values(arm, arms=arms):
                    v = arms[arm]["per_iter"]
                    require(v["n_iters"] == 50, "iteration count")
                    return v["mean_T_s"], v["mean_E_kj"]

                proxies[key] = four_way(
                    *(values(a) for a in ("Base", "L2-only", "L1", "L1+L2-open")),
                    distinct=cell["replanned_of_50"] > 0,
                )
    # Retain the guard diagnosis separately; these forecasts do not supply p1 Boost.
    guard = {}
    for cell, a in sorted(actions.items()):
        t = a["R103"]["totals"]
        guard[cell] = dict(
            joint_minus_L1_ms=t["Joint"]["T_ms"] - t["L1"]["T_ms"],
            L2_minus_native_ms=t["L2"]["T_ms"] - t["Native"]["T_ms"],
        )
    placement_only = {
        cell: a["R103"]["totals"]["L1"]["T_ms"] - a["R103"]["totals"]["Native"]["T_ms"]
        for cell, a in actions.items()
    }

    def summary(cells):
        return dict(
            n=len(cells),
            fail_i=[k for k, v in cells.items() if not v["i"]],
            same_plan=[k for k, v in cells.items() if not v["distinct"]],
            passes=[k for k, v in cells.items() if v["numeric_pass"]],
            interaction_signs={
                str(sign): sum(
                    (v["interaction_pp"] > 0) - (v["interaction_pp"] < 0) == sign
                    for v in cells.values()
                )
                for sign in (-1, 0, 1)
            },
        )

    return dict(
        evidence={
            "historical_arms_M": "[M] verified placement proxies",
            "profile_cross_C": "[C] isolated SP gang selection from [M] rows",
            "fits_C": "[C] width held out, gate for each proxy recorded separately. Non-identifiable strict fits fall back.",
            "stretch_C": "[C] spec §1.8 anchors, not paired profile observations",
            "guard_C": "[C] forecasts under original guards; no verified joint choice",
            "placement_proxy_ms_C": "[C] L1 minus Native over the source horizon",
        },
        inputs_sha256=hashes,
        stretch_C=ratios,
        fits_C=fits,
        profile_cross_C=crosses,
        profile_summary=summary(crosses),
        historical_arms_M=proxies,
        historical_summary=summary(proxies),
        excluded=excluded,
        guard_C=guard,
        invalid_historical_L2=[
            k
            for k, v in observed.items()
            if (v or {}).get("4arm") and v["4arm"]["only"]["gates"]["locked"] == 0
        ],
        placement_proxy_ms_C=placement_only,
        verified_joint_selection=None,
    )


def markdown(d):
    def fmt(v):
        return "—" if v is None else f"{v:.4f}"

    lines = [
        "# R115 离线复算",
        "",
        "本轮只读已有汇总与稀疏曲线。[M] 为历史实测或直接算术，[C] 为模型、拟合和离线选择。缺失值以 — 表示。",
        "",
        "## [C] 第一级降档",
        "",
    ]
    total = len(d["fits_C"])
    fallback = sum(v["gate"] == "FALLBACK_CONST" for v in d["fits_C"].values())
    estimated = sum(v["sigma_bar"] is not None for v in d["fits_C"].values())
    lines[3:3] = [
        "",
        f"[C] {fallback}/{total} 格回退。{estimated} 格可拟合常数，"
        f"{total - estimated} 格缺严格配对，常数留空。未验证 SP 协同选择。",
        f"[M] R107 历史代理的条件 (i) 失败数为 {len(d['historical_summary']['fail_i'])}/{d['historical_summary']['n']}。"
        f"[C] 单组稀疏比较的同计划数为 {len(d['profile_summary']['same_plan'])}/{d['profile_summary']['n']}。",
    ]
    for platform, r in d["stretch_C"].items():
        lines.append(
            f"- {platform} 取 §1.8 锚点 ({r['f_nom']}−{r['rung']}) / ({r['f_opp']}−{r['rung']}) = {r['ratio']:.4f}×。"
        )
    lines += [
        "",
        "## [C] 逐 SP 留出",
        "",
        "正式门要求同形状双档实交频率与解析计算份额。缺少任一项，该格回退常数。"
        "代理列只检验对份额与时钟假设的敏感性。误差单位为百分点（pp）。",
        "",
        "FlexSP 以同模型、同长度、同 SP 的解锁与各非零档配对。x 为实交 Boost/低档时钟减一，y 为耗时比减一。剔除 x≤0。"
        "无同量纲解析工作量，单列以 Boost 的 1−通信时长/总时长为计算份额的代理检验。按宽度整组留出，训练折分别最小二乘，逐行绝对拉伸误差取均值。门限为改善至少 2 pp 且 MAE≤6 pp。",
        "Arachne 取 R103 [M] 旧四臂 DiT 曲线。缺同形状 Boost 交付频率，VAE 缺可配对的交付曲线。JSON 另列 §1.8 固定锚点和 1/SP 工作份额敏感性。σ̄ 缺失表示常数也待标定。所有回退格撤回协同主张。",
        "",
        "|平台/算子|[M] 对数|剔除|代理 LOSO / 常数 pp|σ̄|正式门|",
        "|---|---:|---:|---:|---:|---|",
    ]
    for k, v in sorted(d["fits_C"].items()):
        p = v.get("proxy", {})
        lines.append(
            f"|{k}|{v.get('historical_pairs', v['n'] + v.get('excluded', 0))}|{v.get('excluded', '—')}|"
            f"{fmt(p.get('loso_mae_pp'))} / {fmt(p.get('loso_mae_pp_const'))}|{fmt(v['sigma_bar'])}|{v['gate']}|"
        )
    lines += [
        "",
        "[C] R71 H200-D48 按模型和算子分组。取 [M] 同形状同宽度的解锁和非零档，按实交时钟拟合。"
        "局部 VAE 通信为零，份额恒为 1；其余以本地与远端 token 数构建 1/SP 敏感性分析。缺少 MAC 与链路工作换算。"
        "代理门结果在 JSON 的 proxy 中。FlexSP 另排除 legacy_would_reject 行，行数见 excluded_legacy_rows。",
    ]

    lines += [
        "",
        "## 四格检验",
        "",
        "三个判据依次为 T₁ᴮ≥T₀ᴮ、E₁ᴸ<min(E₀ᴸ,E₁ᴮ)、T₁ᴸ≤T₀ᴮ。同计划退出判决。交互项以 E₀ᴮ 为基数，节省为正，I=δE₁+δE₂−δE₁₂。各格秒与 kJ 见 JSON。",
        "",
        "[M] R107 仅取 verified 且两臂实际锁频的历史格。Base/L2-only 和 L1/L1+L2-open 作为两行，50 轮均值。缺频率感知选址及同池 ABBA 证据，仅作条件诊断。FlexSP 缺 L2-only。"
        "R103 REPORT §历史四臂的 L2-only 未锁，相关格另列。",
        "",
        "[C] FlexSP 仅限单个等长 SP 组，时间为档案缩放值，能耗按每卡 J 乘 SP，未计空闲余卡、切换及调度。"
        "同模型同长度，p₀ 取 Boost 最低能耗，p₁ 取逐宽度满足自身时间不增后的最低能耗，平局留原计划。宽度与频率均限档案实有点。"
        "此目标可能直接偏好较小组。表中 (i) 对历史代理也逐格列出。",
        "",
    ]
    for key, summary, title in [
        ("historical_arms_M", "historical_summary", "[M] 历史代理"),
        ("profile_cross_C", "profile_summary", "[C] 稀疏单组"),
    ]:
        a = d[summary]
        lines += [
            f"### {title}",
            "",
            f"共 {a['n']} 格，(i) 失败 {len(a['fail_i'])}，同计划 {len(a['same_plan'])}，异计划三式通过 {len(a['passes'])}。",
            "",
            "|格|p₀→p₁|i|ii|iii|I (pp)|",
            "|---|---|---|---|---|---:|",
        ]
        for k, v in d[key].items():
            plans = f"{v['p0']}→{v['p1']}" if "p0" in v else "Base→L1"
            flags = "|".join("✓" if v[x] else "失败" for x in ("i", "ii", "iii"))
            lines.append(f"|{k}|{plans}|{flags}|{v['interaction_pp']:.3f}|")
        lines.append("")
    lines += [
        "[C] R103 的 Joint 与 L1、L2 与 Native 在两组预测时间均相等的格数为 "
        + str(sum(all(x == 0 for x in v.values()) for v in d["guard_C"].values()))
        + f"/{len(d['guard_C'])}。缺独立 p₁ Boost，无法据此判定 (i)。",
        "",
        "## 输入与排除",
        "",
        "R103 [M] 历史 L2-only 零锁格为 " + "、".join(d["invalid_historical_L2"]) + "。",
        "",
        "各输入 SHA-256 与 R107 全部排除格见 JSON。",
        "",
    ]
    lines += [
        "",
        "### [C] R103 条件 (i) 的历史替代检查",
        "",
        "仅以 Native→L1 两个 Boost 预测代入 (i)，逐格给出 L1−Native 毫秒。负值为 (i) 失败，计划来源与 §1.7 有差异。",
        "",
    ]
    for cell, dt in sorted(d["placement_proxy_ms_C"].items()):
        lines.append(f"- {cell} {dt:+.3f} ms，(i) {'失败' if dt < 0 else '满足'}")
    signs = d["historical_summary"]["interaction_signs"]
    lines += [
        "",
        f"[M] R107 代理的 I 为 {signs['1']} 正、{signs['-1']} 负、{signs['0']} 零。"
        "此处使用同一基数的节省百分比，格集与历史全表不同。",
        "",
        "本轮未得到经验证的频率感知联合选址四臂证据。",
        "",
    ]
    lines.extend(["## 可复算输入", "", "相对 notes/ 的固定路径，核对时使用 JSON 内的 SHA-256。", ""])
    return "\n".join(lines + [f"- `{name}`" for name in d["inputs_sha256"]]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="create the two named outputs exclusively")
    args = parser.parse_args()
    result = evaluate()
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True)
    if args.write:
        require(
            not any(
                (OUT / filename).exists()
                for filename in ("offline_eval_r115.json", "OFFLINE_EVAL_R115_CN.md")
            ),
            "report already exists",
        )
        report = markdown(result)
        with (
            (OUT / "offline_eval_r115.json").open("x") as js,
            (OUT / "OFFLINE_EVAL_R115_CN.md").open("x") as md,
        ):
            js.write(payload + "\n")
            md.write(report)
    else:
        print(payload)


if __name__ == "__main__":
    main()

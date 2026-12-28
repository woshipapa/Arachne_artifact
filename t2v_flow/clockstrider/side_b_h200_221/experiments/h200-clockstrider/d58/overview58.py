"""Create a new immutable application index. No rewriting of existing reports."""

import sys
from plan58 import base_dir, root, check_list
from clock_segments import MODE, LATEST, enabled, latest, FLEX, flex_latest
from register import read, ARMS, filehash, VIDEO, LANG, FRAMES
from gate110 import pooled, T, E


def release_family(r, plan):
    assert plan["world"] == r["world"] and plan["kind"] == r["d31"]["kind"]
    assert plan["canonical"] and r["order"] == "balanced"
    order = plan["chronology"]
    if plan["kind"] == "video":
        if "terminal" in order:
            from terminal.dispatch import VERSION as terminal_version

            assert latest(plan) and "video_init" not in order
            assert r["terminal"] == order["terminal"]
            assert r["terminal"]["mode"] == terminal_version
            assert r["terminal"]["purpose"] == "engineering_validation"
            return terminal_version + "-validation"
        if "video_init" in order:
            from video_init58 import MODE as diagnostic_mode

            assert (
                latest(plan)
                and r["video_init"]["unique"] == order["video_init"]["total"]
            )
            return diagnostic_mode
        if latest(plan):
            assert "superseded_resets" in r["arms"]["Base"]
            return LATEST
        return MODE if enabled(plan) else "video-original"
    assert plan["kind"] == "flex" and not enabled(plan)
    if "shape_init" in order:
        assert order["shape_init"]["protocol"] == "R72"
        assert r["shape_init"]["unique"] == order["shape_init"]["total"]
        if flex_latest(plan):
            assert all(
                v["superseded_resets"] == 0 and v["resets"] == v["clock_writes"]
                for v in r["arms"].values()
            )
            if "flex_timing" in order:
                from causal58 import VERSION, enabled as timing_enabled

                assert timing_enabled(plan) and order["flex_timing"] == r["flex_timing"]
                return VERSION
            return FLEX
        return "R72"
    return "flex-original"


def render(name):
    base = base_dir()
    dest = base / "index"
    dest.mkdir(exist_ok=True)
    outputs = base / "reports"
    found = []
    for folder in sorted(outputs.iterdir()):
        if not (folder / "audit.json").is_file():
            continue
        check_list(folder)
        data = read(folder / "audit.json")
        assert data["manifest"] == filehash(base / "raw" / data["name"] / "SHA256SUMS")
        assert data["progress"] == 300 and data["measured"] == 250
        boundary = base / "window-audit" / data["name"]
        if (boundary / "summary.json").exists():
            check_list(boundary)
            cuts = read(boundary / "summary.json")
            assert cuts["manifest"] == data["manifest"]
            data["cuts"] = cuts
        if "r110" in data:
            path = root() / data["plan"]
            meta = read(base / "raw" / data["name"] / "receipt.json")
            assert meta["plan"] == data["plan"] and meta["plan_sha256"] == filehash(
                path
            )
            data["family"] = release_family(data, read(path))
        found.append(data)
    assert name in [r["name"] for r in found]
    path = dest / (name + ".md")
    with path.open("x") as out:

        def line(s=""):
            print(s, file=out)

        line("# H200 五组实测索引")
        line()
        line(
            "按运行代号区分首次、独立重跑和顺序对照。每列 Δ 以本次 Base 50 个输入的总量为分母，平均功率以总能耗除以总时间。完整方案双赢要求同时低于 Base、L1 的总时间与总能耗，三赢另要求气泡低于 Base。复核只检查计数、动作和通信记录。原始判定不消除固定顺序偏差，HOLD 不进入合格结论。Balanced 为均衡负对照，单列。通信、硬件动作、闭环与未写频点子集详见每个运行链接。"
        )
        line()
        line("|运行|卡数|单元|顺序|复核|双赢 / 三赢|完整方案 ΔT / ΔE / ΔP / ΔB|")
        line("|---|---:|---|---|---|---|---|")

        def delta(v):
            d = v["delta_pct"]
            return " / ".join(
                f"{d[k]:+.2f}%" if d[k] is not None else "—"
                for k in ("T_iter_ms", "E_iter_j", "P_avg_w", "B_gpu_s")
            )

        for r in found:
            full = r["arms"]["L2-full"]
            status = (
                "通过"
                if r["qualified"] and r.get("cuts", {}).get("boundary_pass", True)
                else "HOLD"
            )
            label = "平衡轮换" if r.get("order") == "balanced" else "固定"
            wins = (
                "负对照"
                if r.get("r110", {}).get("balanced")
                else f"{r['strict_double']} / {r['strict_triple']}"
            )
            line(
                f"|[{r['name']}](../reports/{r['name']}/README.md)|{r['world']}|{r['cell']}|{label}|{status}|{wins}|{delta(full)}|"
            )
        line()
        line("## 独立时钟边界核验")
        line()
        line(
            "核对每一条异步命令及下一次本卡读表。任何超过 5 ms 的提交排队或本卡计量终点之后的返回均单独标记 HOLD。沿用原有时间、能耗和 R110 数值。"
        )
        line()
        line(
            "|运行|附加核验|计量命令|排队超过 5 ms|服务超过 15 ms|晚返回|跨越下次读表|"
        )
        line("|---|---|---:|---:|---:|---:|---:|")
        for r in found:
            if "cuts" in r:
                v = r["cuts"]["measured"]
                label = "通过" if r["cuts"]["boundary_pass"] else "HOLD"
                line(
                    f"|[{r['name']}](../window-audit/{r['name']}/README.md)|{label}|{v['calls']}|{v['queue_gt_5ms']}|{v['service_gt_15ms']}|{v['late']}|{v['crosses_next']}|"
                )
        line()
        line("## 规范输入的独立判定")
        line()
        line(
            "首版固定顺序仅作诊断。下表只含新版正反配对实验。动作及读回、实际闭环改写和收益逐项判定。每次实测都保留。按预登记的初始化和调频实现分版，版本内同一单元如有多次复测，系统完整性不通过。"
        )
        line()
        line("|运行|版本|R110 单元收益|动作和证据|实际改写|相对 L1 时间非劣|")
        line("|---|---|---|---|---:|---|")
        for m in found:
            if "r110" in m:
                g = m["r110"]
                line(
                    f"|{m['name']}|{m['family']}|{g['performance_pass']}|{g['evidence_pass']}|{g['rewrites']}|{g['noninferior_time']}|"
                )
        line()
        line(
            "系统级 [C] 端到端盲预测对 [M] 的时间 / 能耗 MAPE。逐臂、逐单元等权，含均衡对照，L2-only 为附加诊断。未完成的系统仅列观测子集。"
        )
        line()
        for width in (8, 16):
            for kind, models, sets in (
                ("flex", LANG, ("github", "common_crawl", "wikipedia", "balanced")),
                ("video", VIDEO, FRAMES),
            ):
                expected = [f"{m}/{d}" for m in models for d in sets]
                batch = [
                    z
                    for z in found
                    if "r110" in z and z["world"] == width and z["d31"]["kind"] == kind
                ]
                current = FLEX if kind == "flex" else LATEST
                editions = sorted({z["family"] for z in batch} | {current})
                for edition in editions:
                    members = [z for z in batch if z["family"] == edition]
                    a = pooled(members, expected)
                    result = (
                        ("通过" if a["passed"] else "未通过")
                        if a["complete"]
                        else "未齐或有重复"
                    )
                    holds = [
                        z["name"]
                        for z in members
                        if not z.get("cuts", {}).get("boundary_pass", False)
                    ]
                    if holds and result == "通过":
                        result = "边界未通过"
                    line(
                        f"- {width} 卡 {kind} {edition} 共 {a['observed']}/{a['expected']}，{result}。"
                        + (
                            " 另有边界 HOLD " + "、".join(holds) + "，不能放行。"
                            if holds
                            else ""
                        )
                    )
                    for arm, metric in a["errors"].items():
                        line(f"  - {arm} 为 {metric[T]:.3f}% / {metric[E]:.3f}%。")
        line()
        line("## 逐组总量与计数")
        line()
        line(
            "|运行|组别|时间 s|能耗 kJ|P W|B GPU·s|ΔT / ΔE / ΔP / ΔB|改放|FLOP_r|目标 / 写入 / 命中|评估 / 改写 / 降档 / 回滚 / 否决 / 保持|等待 ms|0x4|缓存 / GET / 预取 / H2D|峰值 GiB|"
        )
        line("|---|---|" + "---:|" * 13)
        for r in found:
            for a in ARMS:
                v = r["arms"][a]
                fb = "/".join(
                    str(v[k])
                    for k in (
                        "feedback_evals",
                        "rewrites",
                        "step_downs",
                        "rollbacks",
                        "vetoes",
                        "holds",
                    )
                )
                tr = v["transport"]
                hit = (
                    "/".join(
                        str(tr.get(k, 0))
                        for k in (
                            "local_cache_hits",
                            "remote_get_count",
                            "prefetch_hits",
                            "parallel_h2d_count",
                        )
                    )
                    if "remote_get_count" in tr
                    else "—"
                )
                line(
                    f"|{r['name']}|{a}|{v['T_iter_ms'] / 1000:.3f}|{v['E_iter_j'] / 1000:.3f}|{v['P_avg_w']:.1f}|{v['B_gpu_s']:.3f}|{delta(v)}|{v['changed']}/50|{v['FLOP_r']:.4f}|{v['actual_locks']}/{v['clock_writes']}/{v['observed_phases']}|{fb}|{v['cw_wait_ms']:.3f}|{v['c4_frac']:.3%}|{hit}|{v['peak_gib']:.2f}|"
                )
        line()
        line("## 独立留出与原件")
        line()
        for r in found:
            line(f"### {r['name']} · {r['cell']}")
            line()
            line("留出 MAPE 对比 [C] 预测与独立 [M] 观测。依次为时间和能耗。")
            for k, z in r["pilot_errors"].items():
                line(
                    f"- {k}（n={z['n']}）为 {z['T_MAPE_pct']:.3f}% / {z['E_MAPE_pct']:.3f}%。"
                )
            line(
                f"- [代码](../../../../experiments/h200-clockstrider/d58) `{r['code']}`，计划清单 `{r['plan_bundle']}`。"
            )
            line(
                f"- [回收文件及复位记录](../raw/{r['name']})清单 `{r['manifest']}`，执行包 `{r['package']}`。"
            )
            line(
                f"- [逐轮审计](../reports/{r['name']}/audit.json) {r['progress']}/300，计量 {r['measured']}/250，异常 {len(r['alerts'])}。"
            )
            line()
    return path


if __name__ == "__main__":
    print(render(sys.argv[1]))

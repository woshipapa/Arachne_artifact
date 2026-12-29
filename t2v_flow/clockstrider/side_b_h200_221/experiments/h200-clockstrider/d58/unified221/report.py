"""Paired summaries of complete blocks. Flags never remove windows or repair readings."""

from collections import Counter
from math import fsum
import csv
import sys

from plan58 import seal, base_dir, root
from register import read, write
from unified221.feedback import counters
from unified221.trace import audit

COUNTS = (
    "changed",
    "actual_locks",
    "planned_locks",
    "clock_writes",
    "clock_resets",
    "compute_writes",
    "observed_sets",
    "observed_phases",
    "inherited_holds",
    "extended_bridges",
    "held_phases",
    "unobserved_bridges",
    "lookahead_upshifts",
    "park_sets",
    "timer_unlocks",
    "a2a_calls",
    *counters(),
)
VOLUME = (
    "dp_rank_bytes",
    "dp_rank_buckets",
    "cross_site_bytes_per_direction",
    "gradient_d2h_bytes",
    "cpu_added_bytes",
)
DELTA = ("wall_ns", "board_mj", "P_avg_w", "bubble_gpu_ns")


def delta(a, b):
    return {k: 100 * (a[k] / b[k] - 1) if b[k] else None for k in DELTA}


def summary(arm, rows, extra):
    own = [q for q in rows if q["arm"] == arm]
    assert len(own) == 50 and [q["measured_iter"] for q in own] == list(range(50))
    assert all(
        not q["warmup"] and q["FLOP_r"] == 1.0 and q["iter"] == j + 10
        for j, q in enumerate(own)
    )

    def total(k):
        return sum(q[k] for q in own)

    time = total("wall_ns")
    energy = total("board_mj")
    flags = Counter()
    activity = Counter()
    transport = Counter()
    for q in own:
        flags.update(q["anomalies"])
        activity.update(q["d49_ns"])
        transport.update({k: v for k, v in q["transport"].items() if k != "psm_count"})
    assert total("samples") == extra["count"] and time > 0
    assert total("feedback_evals") == total("step_downs") + total(
        "rollbacks_or_vetoes"
    ) + total("holds")
    assert total("clock_writes") == total("compute_writes") + total("park_sets")
    assert 0 <= total("observed_sets") <= total("clock_writes")
    if arm in ("Base", "L1", "Megatron_Boost"):
        assert not (
            total("clock_writes")
            or total("clock_resets")
            or total("feedback_evals")
            or total("actual_locks")
        )
    if arm != "L2-full":
        assert not total("feedback_evals")
    volumes = {k: total(k) for k in VOLUME if k in own[0]}
    return dict(
        arm=arm,
        iterations=len(own),
        wall_ns=time,
        board_mj=energy,
        bubble_gpu_ns=total("bubble_gpu_ns"),
        T_s=time / 1e9,
        E_kJ=energy / 1e6,
        B_gpu_s=total("bubble_gpu_ns") / 1e9,
        s_per_iter=time / 5e10,
        kJ_per_iter=energy / 5e7,
        P_avg_w=energy * 1e6 / time,
        logical_flops=total("logical_flops"),
        physical_flops=total("physical_flops"),
        padded_ratio=total("physical_flops") / total("logical_flops"),
        FLOP_r=1.0,
        **{k: total(k) for k in COUNTS},
        **volumes,
        c4_frac=extra["c4_samples"] / extra["count"] if extra["count"] else None,
        peak_gib=max(q["peak_gib"] for q in own),
        peak_W=max(q["max_w"] for q in own),
        sm_mhz=fsum(q["sm_mhz"] * q["samples"] for q in own if q["samples"])
        / extra["count"]
        if extra["count"]
        else None,
        cw_wait_ms=max(q["cw_wait_ms"] for q in own),
        cw_call_ms=max(q["cw_call_ms"] for q in own),
        flags=sum(q["anomaly_flag"] for q in own),
        fault_types=dict(flags),
        transport=dict(transport),
        d49_ns=dict(activity),
        a2a_rank_ms=fsum(q["a2a_ms_sum"] for q in own),
        **extra,
    )


def joint_result(totals, ordered, has_incident, ctrl, flavor, balanced):
    first, last = totals[ordered[0]], totals[ordered[-1]]
    five = flavor == "five"
    bound = [first, totals["L1"]] if five else [first]
    gates = dict(
        frequency_predictions=ctrl["frequency_predictions"] > 0,
        static_placement_held=last["changed"] == 0
        if not five
        else last["changed"] == ctrl["changed"],
        actual_writes=all(
            totals[k]["clock_writes"] > 0
            for k in ordered
            if k not in ("Base", "L1", "Megatron_Boost")
        ),
        observed=all(t["observed_sets"] == t["clock_writes"] for t in totals.values()),
        receipt_clean=not has_incident,
    )
    if five:
        gates.update(
            l2_only_locks=ctrl["l2_only_locks"] > 0,
            joint_locks=ctrl["joint_locks"] > 0,
            feedback=last["feedback_evals"] > 0,
            action=last["rewrites"] > 0,
            changed=ctrl["changed"] > 0,
        )
    else:
        gates["planned_locks"] = ctrl["joint_locks"] > 0
    wins = dict(
        T=last["wall_ns"] < first["wall_ns"]
        and last["wall_ns"] <= min(v["wall_ns"] for v in bound),
        E=last["board_mj"] < min(v["board_mj"] for v in bound),
        B=last["bubble_gpu_ns"] < first["bubble_gpu_ns"],
    )
    if has_incident:
        status = "HOLD"
    elif balanced:
        status = "BALANCED_CONTROL"
    elif not all(gates.values()):
        status = "NO_EFFECT_PROOF"
    elif not (wins["T"] and wins["E"]):
        status = "NO_DOUBLE_WIN"
    else:
        status = "TRIPLE_WIN" if wins["B"] else "DOUBLE_WIN"
    return dict(
        status=status,
        observed_signs=wins,
        checks=gates,
        qualified_double=all(gates.values())
        and not balanced
        and wins["T"]
        and wins["E"],
        qualified_triple=all(gates.values()) and not balanced and all(wins.values()),
    )


def fmt(x, n=3, scale=1):
    return "NA" if x is None else f"{x * scale:.{n}f}"


def headline(meta):
    t = meta["by_arm"]
    control = meta["control"]
    verdict = meta["verdict"]
    print_rows = [
        f"### {meta['name']} · {meta['model']} {meta['domain']} · {meta['identity']['card_count']}×H200 · {verdict['status']}",
        "",
        f"代码 `{meta['receipt']['code']}`，计划 `{meta['receipt']['plan_sha256']}`，实发包清单 `{meta['receipt']['package']}`，回执清单 `{meta['identity']['pin']}`。",
        "",
        f"[M] 每组 10 轮预热全部剔除，正式 50 轮全部保留。共核对 {meta['telemetry_windows']} 个逐卡窗口。D49 整数纳秒守恒，所有轮次 FLOP_r = 1.0000。相对变化为相同输入的总量比，平均功率为整板能耗除以墙钟时间。",
        "",
        "|组|s/iter|kJ/iter|T s|E kJ|P W|B GPU·s|ΔT %|ΔE %|ΔP_avg %|ΔB %|changed/50|FLOP_r|异常轮|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in meta["order"]:
        x = t[arm]
        row = (
            [arm]
            + [
                fmt(x[k], 4)
                for k in (
                    "s_per_iter",
                    "kJ_per_iter",
                    "T_s",
                    "E_kJ",
                    "P_avg_w",
                    "B_gpu_s",
                )
            ]
            + [fmt(x["vs_first"][k]) for k in DELTA]
        )
        print_rows.append(
            "|"
            + "|".join(row + [str(x["changed"]) + "/50", "1.0000", str(x["flags"])])
            + "|"
        )
    print_rows.extend(
        [
            "",
            f"[C] 训练频率修正候选 {control['frequency_predictions']}，原放置非零任务 {control['l2_only_locks']}，联合放置非零任务 {control['joint_locks']}。Base 锁频拟合点及目标均为 0。以下是 [M]，非零硬件写入与解锁分列。",
            "",
            "|组|clock_writes|解锁|读回命中|驻车/定时恢复|反馈评估/改写|降档/回滚/否决/保持|cw_wait_ms 最大|调用 ms 最大|SM MHz|0x4 %|>700 W 样本|峰值 W|GiB|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in meta["order"]:
        x = t[arm]

        def batch(*keys):
            return "/".join(str(x[k]) for k in keys)

        parts = [
            arm,
            str(x["clock_writes"]),
            str(x["clock_resets"]),
            str(x["observed_sets"]),
            batch("park_sets", "timer_unlocks"),
            batch("feedback_evals", "rewrites"),
            batch("step_downs", "rollbacks", "vetoes", "holds"),
            fmt(x["cw_wait_ms"]),
            fmt(x["cw_call_ms"]),
            fmt(x["sm_mhz"], 1),
            fmt(x["c4_frac"], 2, 100),
            str(x["over_cap_samples"]),
            fmt(x["peak_W"]),
            fmt(x["peak_gib"]),
        ]
        print_rows.append("|" + "|".join(parts) + "|")
    print_rows.extend(
        [
            "",
            "|组|A2A 次数|A2A 卡秒|本地缓存/本地 broker/远端 GET/预取命中/并行 H2D|CPU 梯度 D2H GiB|DP 桶数|硬件锁定采样下界卡秒|桥接未观测|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in meta["order"]:
        x = t[arm]
        tags = (
            "local_cache_hits",
            "local_broker_hits",
            "remote_get_count",
            "prefetch_hits",
            "parallel_h2d_count",
        )
        meters = "/".join(str(x["transport"].get(k, "NA")) for k in tags)
        fields = [
            arm,
            str(x["a2a_calls"]),
            fmt(x["a2a_rank_ms"], 3, 0.001),
            meters,
            fmt(x.get("gradient_d2h_bytes"), 2, 2**-30),
            str(x.get("dp_rank_buckets", "NA")),
            fmt(x["hit_span_ns"], 3, 1e-9),
            str(x["unobserved_bridges"]),
        ]
        print_rows.append("|" + "|".join(fields) + "|")
    print_rows.extend(
        [
            "",
            "[C] 计划封存后以 [M] 独立留出真值核验。",
            "",
            "|阶段|样本数|时间 MAPE %|能耗 MAPE %|",
            "|---|---:|---:|---:|",
        ]
    )
    for name, q in meta["scores"].items():
        print_rows.append(
            f"|{name}|{q['n']}|{fmt(q['T_MAPE_pct'])}|{fmt(q['E_MAPE_pct'])}|"
        )
    failed = [k for k, v in verdict["checks"].items() if not v]
    print_rows.extend(
        [
            "",
            f"未通过的动作或证据检查为 {', '.join(failed) if failed else '无'}。异常数据不剔除。原始读数与判定分开保存。",
            "",
            f"逐卡复位与解锁通过。驻留共享块容量 {meta['capacities']}，复用一致为 {meta['stable']}，退出无新增残留。单机的远端 GET 指进程间请求，不能据此推断跨节点通信。",
            "",
        ]
    )
    return "\n".join(print_rows)


def csvfile(p, rows):
    with p.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def report(raw, out):
    meta, rows, diag, times = audit(raw)
    spec = read(root() / meta["receipt"]["plan"])
    order = spec["arms"]
    values = {arm: summary(arm, rows, meta["totals"][arm]) for arm in order}
    assert len({v["logical_flops"] for v in values.values()}) == 1
    for v in values.values():
        v["vs_first"] = delta(v, values[order[0]])
        if "L1" in order:
            v["vs_l1"] = delta(v, values["L1"])
    problems = any(z["anomalies"] for z in diag) or not meta["stable"]
    verdict = joint_result(
        values,
        order,
        problems,
        meta["control"],
        meta["scheme"],
        meta["domain"] == "balanced",
    )
    meta.update(by_arm=values, order=order, verdict=verdict)
    out.mkdir(parents=True)
    write(out / "audit.json", meta)
    write(out / "diagnostics.json", diag)
    csvfile(out / "writes.csv", times)
    per = []
    for j, x in enumerate(rows, 1 + meta["warmup"]):
        per.append(
            dict(
                raw_line=j,
                arm=x["arm"],
                index=x["measured_iter"],
                position=x["position"],
                iter_ts=x["wall_ns"] / 1e9,
                iter_es=x["board_mj"] / 1e3,
                sm_mhz=x["sm_mhz"],
                **{"0x4": x["c4_frac"]},
                **{
                    k: x[k]
                    for k in (
                        "wall_ns",
                        "board_mj",
                        "B_gpu_s",
                        "FLOP_r",
                        "changed",
                        "clock_writes",
                        "clock_resets",
                        "cw_wait_ms",
                        "feedback_evals",
                        "step_downs",
                        "rollbacks",
                        "vetoes",
                        "rewrites",
                        "anomaly_flag",
                    )
                },
                anomalies=",".join(x["anomalies"]),
            )
        )
    csvfile(out / "measured.csv", per)
    with (out / "README.md").open("x") as f:
        f.write(headline(meta))
    seal(out)
    return meta


if __name__ == "__main__":
    name = sys.argv[1]
    result = report(base_dir() / "raw" / name, base_dir() / "unified-reports" / name)
    print(result["name"], result["verdict"])

"""Separate mechanical acceptance, the original H200 thresholds and R110.

No input to either solver comes from this module. All totals use measured indices
10..59, including anomalous samples. Never fill a missing iteration.
"""

from collections import Counter
import math
from register import ARMS

T, E, B = "T_iter_ms", "E_iter_j", "B_gpu_s"
MAIN = ("Base", "L1", "L2-open", "L2-full")
METHODS = {
    "Base": ("base", "boost"),
    "L1": ("l1", "boost"),
    "L2-only": ("base", "joint"),
    "L2-open": ("l1", "joint"),
    "L2-full": ("l1", "joint"),
}


def estimate(plan):
    rows = plan["records"][10:]
    assert [r["source"]["index"] for r in rows] == list(range(10, 60))
    return {
        name: {
            k: math.fsum(r[key][mode][v] for r in rows)
            for k, v in ((T, "T_ms"), (E, "E_j"), (B, "B_gpu_s"))
        }
        for name, (key, mode) in METHODS.items()
    }


def release(plan, measured, criteria, clean):
    pred = estimate(plan)
    ape = {
        a: {k: 100 * abs(pred[a][k] / measured[a][k] - 1) for k in (T, E)} for a in ARMS
    }
    b, first, op, cl = (measured[a] for a in MAIN)
    control = plan["domain"] == "balanced"
    perf = {}
    if control:
        for arm in MAIN[1:]:
            for k in (T, E):
                perf[arm + "." + k] = abs(measured[arm][k] / b[k] - 1) <= 0.005
    else:
        perf["L1_vs_Base"] = all(first[k] <= b[k] + 1e-9 for k in (T, E))
        for a, m in (("Open", op), ("Full", cl)):
            perf[a + "_vs_Base"] = all(m[k] < b[k] for k in (T, E, B))
            perf[a + "_energy_vs_L1"] = m[E] < first[E] - 1e-8
    action = {}
    for arm, v in measured.items():
        if arm in MAIN[:2] or control:
            action[arm] = not any(
                v.get(k, 0) for k in ("held_phases", "held_hits", "superseded_resets")
            ) and all(
                v[k] == 0
                for k in (
                    "actual_locks",
                    "planned_locks",
                    "clock_writes",
                    "resets",
                    "observed_phases",
                )
            )
        else:
            action[arm] = (
                v["planned_locks"] > 0
                and v["actual_locks"] > 0
                and v["clock_writes"] > 0
                and v["clock_writes"] + v.get("held_phases", 0) == v["observed_phases"]
                and v.get("held_phases", 0) == v.get("held_hits", 0)
                and (
                    ("held_phases" not in v and "superseded_resets" not in v)
                    or (
                        v["resets"] > 0
                        and v["clock_writes"]
                        == v["resets"] + v.get("superseded_resets", 0)
                    )
                )
                and v.get("slot_wait_ms", 0) <= 5
            )
    checks = {
        k: v
        for k, v in criteria.items()
        if k not in ("l2_only_locks", "joint_locks", "hardware_actions", "rewrites")
    }
    checks.update(action)
    checks["channels"] = clean
    result = dict(
        balanced=control,
        predicted=pred,
        ape_pct=ape,
        perf=perf,
        performance_pass=all(perf.values()),
        actions=checks,
        evidence_pass=all(checks.values()),
        rewrites=measured["L2-full"]["rewrites"],
        noninferior_time=cl[T] <= min(first[T], b[T]),
        l2_only_control=(
            not control
            or all(abs(measured["L2-only"][k] / b[k] - 1) <= 0.005 for k in (T, E))
        ),
        vs_l1={
            a: {
                k: 100 * (measured[a][k] / first[k] - 1) if first[k] else None
                for k in (T, E, B)
            }
            for a in MAIN[2:]
        },
    )
    return result


def pooled(items, expected):
    # Hashable cell labels include world and workload. Do not silently select a retry.
    assert expected
    counted = Counter(v["cell"] for v in items)
    errors = (
        {
            a: {
                k: math.fsum(v["r110"]["ape_pct"][a][k] for v in items) / len(items)
                for k in (T, E)
            }
            for a in ARMS
        }
        if items
        else {}
    )
    ok = bool(items) and all(errors[a][k] <= 8 + 1e-10 for a in MAIN for k in (T, E))
    complete = counted == Counter(expected)
    assert len({v["world"] for v in items}) <= 1
    return dict(
        observed=len(items),
        expected=len(expected),
        complete=complete,
        errors=errors,
        relevant_mape_ok=ok,
        passed=complete
        and ok
        and all(
            v["r110"]["performance_pass"] and v["r110"]["evidence_pass"] for v in items
        ),
    )


def describe(plan, receipt):
    source = [r["source"] for r in plan["records"][10:]]
    flex = plan["kind"] == "flex"
    sample = (
        [s for v in source for s in v["lengths"]]
        if flex
        else [s[1] for v in source for s in v["shapes"]]
    )
    stats = dict(
        n=len(sample),
        minimum=min(sample),
        maximum=max(sample),
        total=sum(sample),
        sum_square=sum(v * v for v in sample),
    )
    if not flex:
        stats["total_batched_frames"] = sum(
            s[0] * s[1] for v in source for s in v["shapes"]
        )
    return dict(
        code=receipt["code"],
        kind=plan["kind"],
        model=plan["model"],
        geometry=plan["geometry"],
        world=plan["world"],
        tape=plan["source_inputs"],
        distribution=stats,
        domain=plan["domain"],
        acts=plan["acts"],
        equipment="NV18 + Gloo/TCP" if plan["world"] == 16 else "NV18",
    )


def attribution(log, raw):
    assert len(raw) > 0
    for r in raw:
        assert sum(r["d49_ns"].values()) == round(log[T] * 1e6)
    parts = [r["d49_ns"] for r in raw]

    def cut(key):
        return sum(p[key] for p in parts)

    def cuda(name):
        return math.fsum(r.get("cuda_intervals_ms", {}).get(name, 0.0) for r in raw)

    return dict(
        active_ns=cut("active"),
        handoff_ns=cut("handoff"),
        tail_ns=cut("tail") + cut("sync"),
        dvfs_ns=cut("clock"),
        a2a_ms=math.fsum(r.get("a2a_ms", 0.0) for r in raw) + cuda("a2a_wait_ms"),
        dp_ms=cuda("dp_ar_wait_ms"),
        worker_ns=sum(c["call_ns"] for r in raw for c in r["writes"]),
        q_ns=sum(c["queue_ns"] for r in raw for c in r["writes"]),
    )


def aggregate(rows):
    assert len(rows) == 50
    return {
        k: (
            math.fsum(r[k] for r in rows)
            if k.endswith("_ms")
            else sum(r[k] for r in rows)
        )
        for k in rows[0]
    }


def render(data, line):
    d = data["d31"]
    stats = d["distribution"]
    gate = data["r110"]
    line("")
    line("#### 规模、输入和归因")
    line("")
    line(
        f"D31 记录 {d['world']} 卡，{d['equipment']}，模型几何 {d['geometry']}，激活策略 {d['acts']}。输入清单 `{d['tape']}`。计量样本 {stats['n']} 个，长度或帧数 {stats['minimum']}–{stats['maximum']}，总和 {stats['total']}，平方和 {stats['sum_square']}。"
    )
    if d["kind"] == "video":
        line(
            f"按批量计 {stats['total_batched_frames']} 帧。几何顺序为层数、头数、头维。"
        )
    else:
        line("几何顺序为层数、隐藏维、前馈维、注意力头数和 KV 头数。")
    line("")
    line(
        "D36 的计算与 HBM 使用 D49 活动服务段，包含稳态通信。A2A 和 DP 为各卡通信计时之和，列为活动段子项，不能重复相加。初始化、进程组建立和预检在计量外，单独的 HBM 时间未测。交接含依赖等待，空泡包含交接、同步及尾部和主机空隙内的调频。调频列仅计 D49 能独立归因的部分，另列线程实际调用。"
    )
    line("")
    line(
        "|组|计算及通信 GPU·s|A2A / DP GPU·s|交接 GPU·s|同步及尾部 GPU·s|可归因调频 GPU·s|异步调用合计 ms|单次调用峰值 ms|"
    )
    line("|---|" + "---:|" * 7)
    for a in ARMS:
        v = data["d36"][a]
        line(
            f"|{a}|{v['active_ns'] / 1e9:.4f}|{v['a2a_ms'] / 1e3:.4f} / {v['dp_ms'] / 1e3:.4f}|{v['handoff_ns'] / 1e9:.4f}|{v['tail_ns'] / 1e9:.4f}|{v['dvfs_ns'] / 1e9:.6f}|{v['worker_ns'] / 1e6:.4f}|{data['arms'][a]['cw_call_ms']:.4f}|"
        )
    line("")
    line("#### 单元判定和端到端盲预测")
    line("")
    for k, title in (("perf", "R110 单元性能"), ("actions", "动作及证据")):
        skip = [n for n, v in gate[k].items() if not v]
        line(f"- {title}" + ("未通过 " + ", ".join(skip) if skip else "通过") + "。")
    for a in MAIN[2:]:
        v = gate["vs_l1"][a]
        line(f"- {a} 对 L1 的 ΔT、ΔE 分别为 {v[T]:+.3f}%、{v[E]:+.3f}%。")
    line(
        "- 端到端 APE 按 50 条合计计算。Full 事前与 Open 共用静态预测。各臂上限为 8% 的系统均值只在完整矩阵核定。"
    )
    line("")
    line("|组|[C] T s|[C] E kJ|对 [M] 合计的 T / E 绝对百分比误差|")
    line("|---|---:|---:|---:|")
    for a in ARMS:
        z = gate["predicted"][a]
        e = gate["ape_pct"][a]
        line(f"|{a}|{z[T] / 1000:.3f}|{z[E] / 1000:.3f}|{e[T]:.3f}% / {e[E]:.3f}%|")
    line("")

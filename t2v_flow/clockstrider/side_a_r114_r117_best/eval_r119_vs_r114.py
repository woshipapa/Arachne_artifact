"""Deterministic CPU replay of paired Open and legacy CL receipts."""
import sys
sys.dont_write_bytecode = True

from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import arachne_best_r119 as new

old = new.base
NOTES = Path(__file__).resolve().parents[3] / "icml27_clockstrider/notes"
OUTPUT = NOTES / "r119_plan_vs_trace_forensics"
ROOT = NOTES / "r76_arachne_turnkey"


def timeline(dag, ranks):
    """Open lacks start stamps. Reconstruct ASAP gang starts with serial rank edges."""
    ready, ends = {}, {}
    groups = {task["name"]: [] for task in dag.ordered}
    for rank in ranks:
        for phase in rank["phases"]:
            groups[phase["phase"]].append((rank["rank"], phase))
    for task in dag.ordered:
        name = task["name"]
        start = max([ends[p] for p in dag.parents[name]] + [ready.get(r, 0.) for r in task["gpus"]])
        for rank, p in groups[name]:
            p["start_ms"] = start + p["cw_wait_ms"]
            p["end_ms"] = ready[rank] = p["start_ms"] + p["active_ms"]
        ends[name] = max(ready[r] for r in task["gpus"])
    return max(ends.values())


def tail(s, family, cfg, model, counts):
    low = 1350 if family == "h100" else 1650
    park = model["idle_w"] * max(.35, (low / model["peak"]) ** model["DIT"]["gamma"])
    planner = new.plan_tail_park if isinstance(cfg, new.BestConfig) else old.plan_tail_park
    for r in s["ranks"]:
        busy = sum(p["active_ms"] + p["cw_wait_ms"] for p in r["phases"])
        wall = s["time_s"] * 1000
        counts["tail_park_opportunities"] += wall - busy >= 300
        plan = planner(family=family, restore_lead_ms=cfg.restore_lead_ms, now_ms=busy, critical_done_ms=wall,
                       compute_done=True, publish_done=True, fences_done=True,
                       idle_w=model["idle_w"], park_w=park, switch_pair_j=.03 * model["board_w"])
        if plan:
            counts["tail_park_plans"] += 1
            counts["tail_park_j_saved_C"] += plan.predicted_net_j


def adjust(task, phase, target, model, watts, ramp):
    """Return modeled active time and incremental J relative to this Open phase."""
    peak = model["peak"]
    fit = model[task["args"]["task_type"]]
    ms = phase["active_ms"]
    start, end = phase["target_mhz"] or peak, target or peak
    if start == end:
        return ms, 0.
    freq = new.effective_avg_mhz(start, end, ms, ramp)
    ratio = (1 + fit["alpha"] * (peak / freq - 1)) / (1 + fit["alpha"] * (peak / start - 1))
    power = max(.35, (freq / peak) ** fit["gamma"]) / max(.35, (start / peak) ** fit["gamma"])
    return ms * ratio, watts * ms * (ratio * power - 1) / 1000


def replay_iteration(loop, controller, dag, s, counts, family):
    cfg, model = loop.config, loop.model
    modern = isinstance(loop, new.BestClosedLoopL2)
    ranks = deepcopy(s["ranks"])
    original = timeline(dag, ranks)
    # Freeze workload and use only the recorded planner estimates for admission.
    estimates = {}
    for r in ranks:
        for p in r["phases"]:
            shape = old.d.v4._phase_key(dag.by_name[p["phase"]])
            estimates[shape] = max(estimates.get(shape, 0.), p["phase_ms"])
    keys = {t["name"]: k for t, k in old.v2.identities(dag)}
    phases = {}
    for r in ranks:
        items = [(dag.by_name[p["phase"]], p) for p in r["phases"]]
        phases[r["rank"]] = items
        loop.apply(dag, r["rank"], items, estimates)
        for task, p in items:
            p["consumer_handoff_slack_ms"] = loop.handoffs.get(keys[task["name"]], 0.)
    bridge = new.bridge_boost_sandwiches if modern else old.bridge_boost_sandwiches
    # Diagnose clock overrides separately from the final handoff veto.
    surviving = {}
    for items in phases.values():
        for i, (task, p) in enumerate(items):
            before = items[i-1][1]["target_mhz"] if i else 0
            after = items[i+1][1]["target_mhz"] if i+1 < len(items) else 0
            gap = (not p["target_mhz"] and not p["requested_mhz"] and not p["admitted"]
                   and 0 < p["active_ms"] < 50 and after)
            surviving.setdefault(task["name"], []).append(before if gap else 0)
    counts["remaining_gang_gaps"] += sum(len(v) for v in surviving.values() if v[0] and len(set(v)) == 1)
    phases = bridge(phases, model, enabled=cfg.bridge_boost_sandwiches)
    delta_j = 0.
    for r, measured in zip(ranks, s["ranks"], strict=True):
        items = phases[r["rank"]]
        r["phases"] = [p for _, p in items]
        prev = 0
        for i, ((task, p), raw) in enumerate(zip(items, measured["phases"], strict=True)):
            target = p["target_mhz"]
            wait = raw["cw_wait_ms"]
            if p.get("inherited_hold"):
                counts["bridged"] += 1
                assert p["bridge_slowdown_ms"] <= p["consumer_handoff_slack_ms"]
            if (raw["target_mhz"] and raw["delivered_mhz"] is not None
                    and abs(raw["delivered_mhz"] - raw["target_mhz"]) > 30
                    and raw["active_ms"] < (500 if family == "h100" else 250)):
                counts["miss_dur"] += 1
                counts["miss_dur_avoided"] += not target
                counts["miss_dur_gate"] += bool(p.get("settle_filtered"))
            if p.get("settle_filtered"):
                counts["settle_filtered"] += 1
                counts["short_filtered"] += p["phase_ms"] < cfg.min_lock_phase_ms
                counts["short_misses_filtered"] += (p["phase_ms"] < cfg.min_lock_phase_ms
                    and raw["delivered_mhz"] is not None and abs(raw["delivered_mhz"] - raw["target_mhz"]) > 30)
            if target == prev:
                if target != raw["target_mhz"]:
                    wait = 0.
            elif not target and prev:
                # Ideal boundary at nominal lead if preceding DIT is long enough.
                prior = items[i-1][1]
                eligible = cfg.pre_unlock and raw["target_mhz"] == 0 and items[i-1][0]["args"]["task_type"] == "DIT"
                if eligible and prior["active_ms"] >= cfg.pre_unlock_lead_ms:
                    counts["fixed_hidden_ms"] += min(wait, cfg.pre_unlock_lead_ms)
                if eligible and controller.schedule(prev, 0, [min(prior["active_ms"], controller.lead_ms)]) == 0:
                    hidden = min(wait, controller.lead_ms)
                    counts["pre_unlock_hidden_ms"] += hidden  # [C] rank time only
                    wait -= hidden
            elif target != raw["target_mhz"]:
                wait = loop.switch
            watts = min(model["board_w"], measured["energy_j"] / measured["time_s"])
            active, delta = adjust(task, raw, target, model, watts,
                                   cfg.settle_ms if modern and cfg.settle_gate else 0.)
            delta_j += delta + watts * (wait - raw["cw_wait_ms"]) / 1000
            p.update(active_ms=active, cw_wait_ms=wait, ack_mhz=target)
            prev = target
    extra = timeline(dag, ranks) - original
    # Keep observed non-phase overhead. Charge delayed boards at idle.
    delta_j += max(0., extra) * loop.world * model["idle_w"] / 1000
    wall = s["time_s"] + extra / 1000
    # A synthetic path can exceed measured wall due to gang alignment.
    horizon = max(wall, max(p["end_ms"] for r in ranks for p in r["phases"])/1000)
    for r in ranks:
        r["time_s"] = horizon
    sample = dict(ranks=ranks, time_s=horizon)
    loop.observe(dag, sample)
    counts["step_downs"] += sample["step_downs"]
    counts["active_locks"] += sample["active_locks"]
    counts["applied_vetoes"] += sample["applied_vetoes"]
    counts["applied_step_downs"] += sample["applied_step_downs"]
    counts["vetoes"] += sample["rollbacks_or_vetoes"]
    counts["accepted_positive_extension"] += sum(
        a["action"] == "step_downs" and a["wall_stretch_ms"] > 0 for a in sample["feedback_actions"])
    counts["wall_s"] += wall
    counts["feedback_evals"] += sample["feedback_evals"]

    if modern:
        latencies = [t["request_to_ack_ms"] for r in s["ranks"] for t in r["transitions"]
                     if t["from_mhz"] and not t["target_mhz"]]
        if latencies:
            controller.observe(mean(latencies))
    counts["compute_delta_j"] += delta_j
    tail(s, family, cfg, model, counts)


def metrics(rows):
    return dict(s_iter=mean(s["time_s"] for s in rows), kj_iter=mean(s["energy_j"] for s in rows)/1000)


def evaluate(path):
    cl_path, = path.parents[2].glob("cl/*/result_r102.json")
    raw, legacy = [p.read_bytes() for p in (path, cl_path)]
    x, y = json.loads(raw), json.loads(legacy)
    world = x["world_size"]
    family = {8: "h100", 16: "5090"}[world]
    if x["cell_id"] != y["cell_id"] or world != y["world_size"]:
        raise ValueError("mismatched paired receipts")
    op = x["arms"]["L1+L2"]["iterations"]
    cl = y["arms"]["CS_L1L2_ClosedLoop"]["iterations"]
    native = x["arms"]["Native"]["iterations"]
    if any([s["iter"] for s in arm] != list(range(10, 60)) for arm in (op, cl, native)):
        raise ValueError("missing or repeated measured iteration")
    model = old.v2.profile(world, x["cell_id"])
    counts = Counter()
    results = dict(cell=path.parents[2].name, family=family, measured_M=counts,
                   sha256=[sha256(b).hexdigest() for b in (raw, legacy)])
    counts.update(old_step_downs=sum(s["applied_step_downs"] for s in cl),
                  old_evals=sum(s["feedback_evals"] for s in cl),
                  old_vetoes=sum(s["applied_vetoes"] for s in cl))
    for label, arm in (("native", native), ("open", op), ("old_cl", cl)):
        counts[label] = metrics(arm)
    loops = [(old.BestClosedLoopL2(world, model), old.PreUnlockController(20 if world == 8 else 8)),
             (new.BestClosedLoopL2(world, model), new.PreUnlockController(family))]
    for label in ("r114_C", "r119_C"):
        results[label] = Counter(bridged=0, settle_filtered=0, short_filtered=0, short_misses_filtered=0,
                                 miss_dur=0, miss_dur_avoided=0, miss_dur_gate=0,
                                 pre_unlock_hidden_ms=0., fixed_hidden_ms=0., tail_park_j_saved_C=0.,
                                 tail_park_plans=0, tail_park_opportunities=0)
    shadows = [old.BestClosedLoopL2(world, model), new.BestClosedLoopL2(world, model)]
    for s, other in zip(op, cl, strict=True):
        plan = x["receipts"]["plans"][s["iter"]]
        if not plan["source_iter"] == s["source_iter"] == other["source_iter"]:
            raise ValueError("source iteration drift")
        dag = old.d.v4._Dag(plan["arms"]["cs"]["tasks"], world)
        if len(s["ranks"]) != world or plan["iter"] != s["iter"]:
            raise ValueError("invalid plan or rank count")
        unanimous = {}
        for r in s["ranks"]:
            ps = r["phases"]
            for i, p in enumerate(ps):
                left = ps[i-1]["target_mhz"] if i else 0
                right = ps[i+1]["target_mhz"] if i+1 < len(ps) else 0
                unanimous.setdefault(p["phase"], []).append(left if right and not p["target_mhz"]
                                                             and 0 < p["active_ms"] < 50 else 0)
            counts["lock_misses"] += sum(bool(p["target_mhz"] and p["delivered_mhz"] is not None
                and abs(p["delivered_mhz"] - p["target_mhz"]) > 30) for p in ps)
            counts["unlock_wait_ms"] += sum(p["cw_wait_ms"] for p in ps if not p["target_mhz"])
            counts["short_gaps"] += sum(bool(a["target_mhz"] and not b["target_mhz"]
                and c["target_mhz"] and b["active_ms"] < 50) for a,b,c in zip(ps, ps[1:], ps[2:]))
        counts["gang_eligible"] += sum(len(v) for v in unanimous.values() if v[0] and len(set(v)) == 1)
        for label, (loop, controller), shadow in zip(("r114_C", "r119_C"), loops, shadows, strict=True):
            row = results[label]
            replay_iteration(loop, controller, dag, s, row, family)
            # Independent teacher-forced sensitivity check. CL supplies real
            # dependency timestamps missing from Open. Never add its J to Open.
            shadow.observe(dag, other)
            row["cl_shadow_steps"] += other["step_downs"]
            row["cl_shadow_positive"] += sum(a["action"] == "step_downs" and a["wall_stretch_ms"] > 0
                                             for a in other["feedback_actions"])
    counts["miss_dur"] = results["r119_C"].pop("miss_dur")
    if counts["miss_dur"] != results["r114_C"].pop("miss_dur"):
        raise ValueError("inconsistent Open lock denominator")
    for label in ("r114_C", "r119_C"):
        row = results[label]
        row["s_iter"] = row["wall_s"]/50
        row["tail_kj_iter"] = row["tail_park_j_saved_C"]/50000
        row["kj_iter"] = counts["open"]["kj_iter"] + row["compute_delta_j"]/50000 - row["tail_kj_iter"]
    return results


def replay():
    # Freeze the published cohort. Only names come from the inventory.
    inventory = json.loads((NOTES / "r119_plan_vs_trace_forensics/forensics_r119.json").read_bytes())
    cells = []
    for entry in inventory:
        name = entry["cell"]
        if Path(name).name != name or not name.startswith(("h100_8g__", "rtx5090_16g__")):
            raise ValueError("invalid cell id")
        path, = ROOT.glob(f"*_9of9_r103_broker_live/{name}/4arm/*/result_r102.json")
        cells.append(evaluate(path))
    if (len({c["cell"] for c in cells}) != 14 or
            Counter(c["family"] for c in cells) != {"h100": 7, "5090": 7}):
        raise ValueError("incomplete paired cohort")
    return cells


ARMS = ("native", "open", "old_cl", "r114_C", "r119_C")


def summarize(cells):
    n = len(cells)
    out = dict(cells=n, iterations=n * 50)
    metrics = {}
    for arm in ARMS:
        rows = [c["measured_M"][arm] if arm in ARMS[:3] else c[arm] for c in cells]
        metrics[arm] = {k: mean(r[k] for r in rows) for k in ("s_iter", "kj_iter")}
    out["metrics"] = metrics
    for label in ("measured_M", "r114_C", "r119_C"):
        rows = [c[label] for c in cells]
        totals = Counter()
        for row in rows:
            totals.update({k: v for k, v in row.items() if k not in ARMS and not k.endswith("_iter")})
        if label != "measured_M":
            totals.update(metrics[label])
            totals["tail_kj_iter"] = totals["tail_park_j_saved_C"] / (50000 * n)
        out[label] = totals
    out["r119_delta_C"] = {}
    for arm in ARMS[:-1]:
        delta = {}
        for k, value in metrics["r119_C"].items():
            ref = metrics[arm][k]
            delta[k] = value - ref
            delta[k + "_pct"] = 100 * (value / ref - 1)
        out["r119_delta_C"][arm] = delta
    return out


def document():
    cells = replay()
    for cell in cells:
        cell["iterations"] = 50
        cell["r119_delta_C"] = summarize([cell])["r119_delta_C"]
    groups = {f: summarize([c for c in cells if c["family"] == f]) for f in ("h100", "5090")}
    groups["all"] = summarize(cells)
    return dict(measured_ids=list(range(10, 60)), evidence="[M] Native, Open, Old CL. [C] r114 and r119, all savings and deltas.",
                paired_receipts=len(cells)*2, cells=cells, aggregates=groups,
                assumptions=METHODS, sha256_order=["4arm", "cl"],
                calibration_sha256=sha256(old.v2.PROFILES.read_bytes()).hexdigest())


METHODS = [
    "每单元按 source_iter 对齐两份回执，只取 10–59 轮。汇总按单元等权，百分比用均值之比。负差表示降低。",
    "两版从同一 Open 计划、准入、时长和板卡能量起步，分别更新控制器。Open 缺少起止戳，按依赖、同卡串行和组内同步重建最早启动时间，以最长路径变化修正实测墙时。每轮保留原有非阶段开销。",
    "降档按任务组计，提议需经后续同形状放置复核。另用旧闭环的真实起止戳逐轮重新判决，固定原动作历史，仅作敏感性检查，不计入节能。r108 的 wall_stretch_ms 已扣余量，v4 同时检查预测活动延长与剩余预算缺口，保留关键路径否决及回退。",
    "短间隙按 Open 卡阶段计，要求全组前档相同、后档非零。执行时还要通过控制器改写后前后档位和上次同组交接余量检查，未知余量按零。短锁以规划 phase_ms 判断，失配指有采样且交付偏离目标超过 30 MHz。",
    "解锁等待按卡累加。缺少逐层时间，假设前一 DIT 足够长时恰有提前量对应的钩子，最多隐藏 min(等待, 提前量)。固定与自适应两列互斥。自适应从 45/8 ms 起，每轮按上一轮解锁确认均值更新，权重 0.25。隐藏卡时不直接等于墙时缩短。",
    "频率变化用 r108 分阶段时长和功率拟合，按实测卡均功率计增量，延长按全组空闲功率收费。r119 使用 15 ms 线性过渡，新增锁定按 15 ms 等待估计，未单列预取收益。",
    "沿用 Open 墙时减本卡各阶段活动与控频等待之和作为尾部机会代理，可能包含通信或未完成发布。假定依赖均已完成且预测准确。停驻按 r108 空闲功率和 DIT 功率拟合下限 0.35 估算，扣两次 15 ms 切换时间及板卡功率成本，提前恢复 60/40 ms。仅净收益为正者计入，尾部收益已包含于总能耗。"
]


def render(doc):
    lines = ["# Arachne r119 离线反事实回放", "",
             "14 个单元，28 份回执，每组 700 轮。实测值标 [M]，模拟值及其差值标 [C]。", ""]
    groups = doc["aggregates"]
    views = [(k.upper(), v) for k, v in groups.items()]
    views.extend((c["family"] + " " + c["cell"].split("__", 1)[1], summarize([c]))
                 for c in doc["cells"])
    all_rows = groups["all"]
    m, b = all_rows["measured_M"], all_rows["r119_C"]
    h = groups["h100"]["r119_C"]
    lines += [f'Open [M] 的 {m["short_gaps"]} 个短间隙中，{m["gang_eligible"]} 个满足全组档位条件。'
              f'r119 [C] 更新档位后剩 {b["remaining_gang_gaps"]} 个整组候选，'
              f'其中 {b["bridged"]} 个通过交接余量检查并桥接。'
              f'尾部达到 300 ms 的 {b["tail_park_opportunities"]:,} 个卡轮中，'
              f'{b["tail_park_plans"]:,} 个预计净节能为正。', "",
              f'H100 [M] 解锁等待 {groups["h100"]["measured_M"]["unlock_wait_ms"]:.3f} ms。'
              f'固定 45 ms [C] 可覆盖 {h["fixed_hidden_ms"]:.3f} ms，'
              f'自适应 [C] 覆盖 {h["pre_unlock_hidden_ms"]:.3f} ms。', "",
              "## 每轮时间与能耗", "",
              "各列为秒 / 千焦。最后三列为 r119 相对各版本的时间差 % / 能耗差 % [C]。", "",
              "|单元|Native [M]|Open [M]|旧 CL [M]|r114 [C]|r119 [C]|比 r114|比 Open|比旧 CL|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, g in views:
        values = [f'{v["s_iter"]:.6f} / {v["kj_iter"]:.6f}' for v in g["metrics"].values()]
        for arm in ("r114_C", "open", "old_cl"):
            d = g["r119_delta_C"][arm]
            values.append(f'{d["s_iter_pct"]:+.6f} / {d["kj_iter_pct"]:+.6f}')
        lines.append("|" + "|".join([name] + values) + "|")
    lines += ["", "## 动作与机会", "",
              "桥接列依次为短间隙 [M]、全组档位一致 [M]、r114 / r119 桥接 [C]。等待列为卡毫秒。"
              "过滤列为短锁及其中失配数 [C]。尾部列为机会 / 净节能卡轮 / 每轮节省千焦。", "",
              "|单元|桥接|解锁 [M]|r114 隐藏 [C]|r119 固定 / 自适应 [C]|过滤 [C]|尾部 r119 [C]|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, g in views:
        m, a, b = g["measured_M"], g["r114_C"], g["r119_C"]
        lines.append(f'|{name}|{m["short_gaps"]}/{m["gang_eligible"]}/{a["bridged"]}/{b["bridged"]}'
                     f'|{m["unlock_wait_ms"]:.3f}|{a["pre_unlock_hidden_ms"]:.3f}'
                     f'|{b["fixed_hidden_ms"]:.3f}/{b["pre_unlock_hidden_ms"]:.3f}'
                     f'|{b["short_filtered"]}/{b["short_misses_filtered"]}'
                     f'|{b["tail_park_opportunities"]}/{b["tail_park_plans"]}/{b["tail_kj_iter"]:.6f}|')
    m, b = all_rows["measured_M"], all_rows["r119_C"]
    lines += ["", f'Open 记录中，按实际活动时长低于 500/250 ms 且时钟偏差超过 30 MHz 统计，'
              f'共有 {m["miss_dur"]} 个短阶段失配 [M]。r119 [C] 避开 {b["miss_dur_avoided"]} 个对应锁定请求，'
              f'其中稳态门直接过滤 {b["miss_dur_gate"]} 个。上表按准入时的规划时长计数。', "",
              "## 闭环判决", "",
              "旧 CL 为评估 / 执行降档 / 执行否决。Open 回放为提议 / 执行降档。"
              "旧轨迹复判为 r114 / r119 提议数及 r119 中预算缺口为正的提议数。", "",
              "|单元|旧 CL [M]|r114 [C]|r119 [C]|旧轨迹复判 [C]|",
              "|---|---:|---:|---:|---:|"]
    for name, g in views:
        m, a, b = g["measured_M"], g["r114_C"], g["r119_C"]
        lines.append(f'|{name}|{m["old_evals"]}/{m["old_step_downs"]}/{m["old_vetoes"]}'
                     f'|{a["step_downs"]}/{a["applied_step_downs"]}|{b["step_downs"]}/{b["applied_step_downs"]}'
                     f'|{a["cl_shadow_steps"]}/{b["cl_shadow_steps"]}/{b["cl_shadow_positive"]}|')
    m, b = all_rows["measured_M"], all_rows["r119_C"]
    lines += ["", f'旧 CL 实测执行 {m["old_step_downs"]} 次降档。Open 回放中 r119 [C] '
              f'提出 {b["step_downs"]} 次，执行 {b["applied_step_downs"]} 次。'
              f'旧轨迹复判中，{b["cl_shadow_positive"]} 次提议获准使用正预算缺口。', "",
              f'r119 [C] 尾部节能合计 {b["tail_park_j_saved_C"]/1000:.6f} kJ，'
              f'折合 {b["tail_kj_iter"]:.6f} kJ/轮。扣除尾部贡献后，'
              f'其余动作相对 Open 的能耗增量为 {b["compute_delta_j"]/(1000*all_rows["iterations"]):+.6f} kJ/轮。']
    return "\n".join(lines + ["", "## 计算方法与限制", ""] + ["- " + line for line in METHODS]) + "\n"


def main():
    doc = document()
    report = render(doc)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "r119_counterfactual_eval.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (OUTPUT / "R119_OPTIMIZATION_EVAL_CN.md").write_text(report, encoding="utf-8")
    print(f'{len(doc["cells"])}/14 paired cells')
    print(json.dumps(doc["aggregates"]["all"], indent=2))


if __name__ == "__main__":
    main()

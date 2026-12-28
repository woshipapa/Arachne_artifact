"""Independent five-arm audit from per-rank wall cuts, NVML telemetry and plans."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import gzip
import json
import math
import sys
from register import ARMS, read, write, filehash
from plan58 import base_dir, root, check_list, collect, seal
from package58 import EXP
from replay58 import measurements, ratios
from policy58 import action, Feedback
from fair58 import verify
from diagnose58 import framing, emit, explain
from paired58 import compare, table
from order58 import order, original, warmup_order
import controller108
import gate110


def observed(arm, rows):
    part = [v for v in rows if v["arm"] == arm and not v["warmup"]]
    assert [v["measured_iter"] for v in part] == list(range(50))

    def total(key):
        values = [x[key] for x in part]
        return math.fsum(values) if isinstance(values[0], float) else sum(values)

    def peak(key):
        return max(x[key] for x in part)

    hits = Counter()
    reasons = Counter()
    for x in part:
        assert x["FLOP_r"] == 1
        hits.update(x["transport"])
        reasons.update(x["d49_ns"])
    return dict(
        T_iter_ms=total("T_iter_ms"),
        E_iter_j=total("E_iter_j"),
        P_avg_w=1000 * total("E_iter_j") / total("T_iter_ms"),
        B_gpu_s=total("B_gpu_s"),
        changed=total("changed"),
        FLOP_r=1.0,
        clock_writes=total("clock_writes"),
        resets=total("clock_resets"),
        **(
            {k: total(k) for k in ("held_phases", "held_hits")}
            if "held_phases" in part[0]
            else {}
        ),
        **(
            dict(
                superseded_resets=total("superseded_resets"),
                slot_wait_ms=peak("slot_wait_ms"),
            )
            if "slot_wait_ms" in part[0]
            else {}
        ),
        cw_wait_ms=peak("cw_wait_ms"),
        cw_call_ms=peak("cw_call_ms"),
        peak_gib=peak("peak_gib"),
        c4_frac=math.fsum(v["c4_frac"] * v["samples"] for v in part) / total("samples"),
        peak_w=peak("max_w"),
        samples=total("samples"),
        d49_ns=reasons,
        transport=hits,
        physical_flops=total("physical_flops"),
        logical_flops=total("logical_flops"),
        **{
            key: total(key)
            for key in (
                "planned_locks",
                "actual_locks",
                "observed_phases",
                "gate_vetoes",
                "feedback_evals",
                "rewrites",
                "step_downs",
                "rollbacks",
                "vetoes",
                "rollbacks_or_vetoes",
                "holds",
            )
        },
    )


def meter_checks(raw, streams):
    for r, stream in zip(raw, streams, strict=True):
        data = json.loads(next(stream))
        assert all(r[key] == data[key] for key in ["i", "a", "b"])
        assert data["e1"] - data["e0"] == r["mj"]
        samples = [x for x in data["points"] if data["a"] <= x[0] <= data["b"]]
        assert (
            len(samples) == r["n"] and sum(bool(x[3] & 4) for x in samples) == r["c4"]
        )
        assert r["max_w"] == max((x[2] for x in samples), default=0) / 1000
        sets = [w for w in r["writes"] if w["target"]]
        assert [v["target"] for v in sets] == [
            p["target"]
            for p in r["phases"]
            if p["target"] and p.get("held_from") is None
        ]
        assert all(
            w["submitted"] <= w["start"] <= w["end"]
            and w["queue_ns"] == w["start"] - w["submitted"]
            for w in r["writes"]
        )
        for p in r["phases"]:
            actual = (
                sum(
                    abs(x[1] - p["target"]) <= 15
                    for x in samples
                    if p["start"] <= x[0] <= p["end"]
                )
                if p["target"]
                else 0
            )
            assert actual == p["observed"]
        if any("terminal" in p for p in r["phases"]):
            from terminal.evidence import attach

            attach(r, samples, verify=True)


def audit(rawdir):
    check_list(rawdir)
    receipt = read(rawdir / "receipt.json")
    assert receipt["process_pass"] and receipt["pure_candidates"] == 36
    cap = root() / receipt["plan"]
    check_list(cap.parent)
    assert receipt["plan_sha256"] == filehash(cap)
    plan = read(cap)
    cap = original(cap, plan)
    balanced_order = "chronology" in plan
    oracle = read(base_dir() / "oracle" / (plan["provenance"]["pilot"] + ".json"))
    assert oracle["plan"] == filehash(cap.parent / "SHA256SUMS")
    assert collect(plan["records"]) == plan["control"]
    eligibility = verify(cap, oracle)
    world = plan["world"]
    ranks = list(receipt["sites"])
    assert len(ranks) * 8 == world
    exp = rawdir / ranks[0] / EXP
    results = read(exp / "result.json")
    assert (
        results["world"] == world
        and results["plan"] == receipt["plan_sha256"]
        and results["code"]["code"] == receipt["code"]
    )
    log = [json.loads(line) for line in (exp / "iter_progress.jsonl").open()]
    assert len(log) == 300 and [v for v in log if not v["warmup"]] == results["rows"]
    assert [(v["iter"], v["arm"]) for v in log] == (warmup_order(plan) + order(plan))
    alert = []
    hits = {}
    matched = {}
    cumul = {k: Counter() for k in ARMS}
    pools = set()
    d36 = {a: [] for a in ARMS}
    max_shape = read(exp / "max-shape.json")
    assert not any(v["error"] for v in max_shape["records"])
    canonical = bool(plan.get("canonical"))
    video108 = canonical and plan["kind"] == "video"
    warm = {}
    if video108:
        eligibility["runtime_menu"] = controller108.validate(plan)
        fb = controller108.Controller(plan)
    elif "flex_timing" in plan.get("chronology", {}):
        from causal58 import enabled, CausalFeedback

        assert enabled(plan)
        fb = CausalFeedback(world, plan["provenance"]["idle_w"])
    else:
        fb = Feedback(world, plan["provenance"]["idle_w"], canonical)
    with ExitStack() as stack:
        streams = [
            stack.enter_context(
                gzip.open(
                    rawdir / ranks[i // 8] / EXP / f"telemetry-{i:02d}.jsonl.gz", "rt"
                )
            )
            for i in range(world)
        ]
        events = stack.enter_context(gzip.open(exp / "rank-audit.jsonl.gz", "rt"))
        for entry, raw in zip(log, events, strict=True):
            v = json.loads(raw)
            arm, i = entry["arm"], entry["iter"]
            assert (v["arm"], v["iter"], v["warmup"]) == (arm, i, entry["warmup"])
            assert entry["warmup"] == (i < 10)
            sample = plan["records"][i]
            tasks, initial = action(sample, arm)
            assert v["requested"] == initial
            active = arm == "L2-full" and i >= 10
            targets = initial.copy()
            decisions = []
            if video108:
                if active:
                    targets = fb.propose(tasks, initial, warm)
                veto = controller108.gate(tasks, targets, warm)
                assert (
                    veto == v["observed_gate_veto"]
                    and len(veto) == entry["gate_vetoes"]
                )
                if active:
                    decisions = fb.observe(tasks, initial, targets, warm, v["raw"])
                elif i < 10 and arm in ("Base", "L1"):
                    controller108.record_warmup(warm, tasks, v["raw"])
            else:
                if active:
                    targets, decisions = fb.propose(tasks, initial)
                for j in v["observed_gate_veto"]:
                    targets[j] = 0
            assert decisions == v["feedback"]
            assert sum(map(bool, initial)) == entry["planned_locks"]
            assert sum(map(bool, targets)) == entry["actual_locks"]
            assert targets == entry["targets_mhz"]
            meter_checks(v["raw"], streams)
            verified = measurements(
                plan, sample["source"], tasks, targets, v["raw"], v["feedback"], arm
            )
            # Workers run CPython 3.12 with compensated float summation.
            # Use exact partials on older CPU hosts. Still require bit-for-bit
            # equality, including the two derived weighted sample means.
            if verified["samples"]:
                for field, obs in (("power_w", "mean_w"), ("sm_mhz", "sm")):
                    verified[field] = (
                        math.fsum(row["n"] * (row[obs] or 0) for row in v["raw"])
                        / verified["samples"]
                    )
            for key, value in verified.items():
                assert entry[key] == value, (arm, i, key, entry[key], value)
            assert entry["changed"] == (
                sample["changed"] and arm not in ("Base", "L2-only")
            )
            if entry["anomaly_flag"]:
                alert.append(
                    dict(
                        arm=arm,
                        index=i,
                        warmup=i < 10,
                        flags=entry["anomalies"],
                        ms=entry["T_iter_ms"],
                        target=targets,
                        writes=[r["writes"] for r in v["raw"]],
                    )
                )
            if plan["kind"] == "video":
                assert not any(r["ring_ms"] for r in v["raw"])
                pools.add(tuple(r["transport"]["psm_count"] for r in v["raw"]))
                assert all(
                    r["transport"]["pool_stats"]["in_use"]
                    == r["transport"]["pool_stats"]["fallbacks"]
                    == 0
                    for r in v["raw"]
                )
            if i >= 10:
                hits[arm, i] = entry
                d36[arm].append(gate110.attribution(entry, v["raw"]))
                count = cumul[arm]
                for k in ("T_iter_ms", "E_iter_j", "B_gpu_s"):
                    if canonical:
                        count[k] = math.fsum(hits[arm, j][k] for j in range(10, i + 1))
                    else:
                        count[k] += entry[k]
                matched[arm, i] = dict(count)
                last = i if ("Base", i) in hits else i - 1
                assert entry["cumulative_delta_pct"] == ratios(
                    matched[arm, last], matched["Base", last]
                )
                if balanced_order:
                    assert (
                        entry["paired_through"] == last
                        and entry["position"] == (len(hits) - 1) % 5
                    )
                    if len(hits) % 5 == 0:
                        assert entry["complete_delta_pct"] == {
                            a: ratios(matched[a, i], matched["Base", i]) for a in ARMS
                        }
                        if video108:
                            continue
                        current = hits["L2-full", i]
                        ref = hits["L1", i]
                        full_tasks, static = action(sample, "L2-full")
                        fb.observe(
                            i,
                            full_tasks,
                            current["phase_ms"],
                            current["T_iter_ms"],
                            ref["T_iter_ms"],
                            current["cw_wait_ms"],
                            static,
                        )
                elif arm == "L2-full":
                    budget = matched["L1", i]["T_iter_ms"] - matched.get(
                        ("L1", i - 1), {}
                    ).get("T_iter_ms", 0)
                    fb.observe(
                        i,
                        tasks,
                        verified["phase_ms"],
                        verified["T_iter_ms"],
                        budget,
                        verified["cw_wait_ms"],
                    )
        assert all(not next(stream, None) for stream in streams)
    assert len(hits) == 250
    obs = {arm: observed(arm, log) for arm in ARMS}
    for arm, x in obs.items():
        x["delta_pct"] = ratios(x, obs["Base"])
        assert x["logical_flops"] == obs["Base"]["logical_flops"]
        assert (
            x["feedback_evals"]
            == x["step_downs"] + x["rollbacks_or_vetoes"] + x["holds"]
        )
    criteria = dict(
        complete=True,
        conserved=True,
        reset=True,
        identity=True,
        no_clock_on_boost=all(
            obs[a]["clock_writes"] == obs[a]["actual_locks"] == obs[a]["resets"] == 0
            for a in ("Base", "L1")
        ),
        no_locked_baseline_fit=plan["control"]["baseline_locked_points"] == 0,
        calibrated=plan["control"]["frequency_predictions"] > 0,
        l2_only_locks=obs["L2-only"]["actual_locks"] > 0,
        joint_locks=obs["L2-open"]["actual_locks"] > 0,
        hardware_actions=all(
            obs[a]["clock_writes"] > 0 and obs[a]["observed_phases"] > 0
            for a in ARMS[2:]
        ),
        feedback=obs["L2-full"]["feedback_evals"] > 0
        and all(obs[a]["feedback_evals"] == 0 for a in ARMS[:-1]),
        rewrites=obs["L2-full"]["rewrites"] > 0,
        no_anomalies=not alert,
        stable_pool=len(pools) <= 1,
    )
    analysis = framing(rawdir, receipt, plan, log)
    full = obs["L2-full"]
    t = full["T_iter_ms"] < min(obs[a]["T_iter_ms"] for a in ARMS[:2])
    e = full["E_iter_j"] < min(obs[a]["E_iter_j"] for a in ARMS[:2])
    b = full["B_gpu_s"] < obs["Base"]["B_gpu_s"]
    more = {}
    if canonical:
        from site58 import matched

        more["paired_devices"] = matched(rawdir, plan)
        if "terminal" in plan["chronology"]:
            more["terminal"] = plan["chronology"]["terminal"]
        if "flex_timing" in plan["chronology"]:
            assert fb.last == 59 and fb.pending is None
            more["flex_timing"] = plan["chronology"]["flex_timing"]
        if "video_init" in plan["chronology"]:
            from video_init58 import audit as video_init_audit

            more["video_init"] = video_init_audit(
                plan, [rawdir / k / EXP for k in ranks]
            )
        if "shape_init" in plan["chronology"]:
            from primes58 import audit as init_audit

            more["shape_init"] = init_audit(plan, [rawdir / k / EXP for k in ranks])
        gates = gate110.release(
            plan, obs, criteria, analysis["nccl_observed_clean"] is True
        )
        more.update(
            r110=gates,
            d31=gate110.describe(plan, receipt),
            d36={a: gate110.aggregate(z) for a, z in d36.items()},
            independent_holdouts={
                k: oracle[k] for k in ("paired_short", "extra_65536") if k in oracle
            },
        )
        for a, parts in more["d36"].items():
            assert parts["active_ns"] == obs[a]["d49_ns"]["active"]
            assert parts["handoff_ns"] + parts["tail_ns"] + parts["dvfs_ns"] == round(
                obs[a]["B_gpu_s"] * 1e9
            )
        if gates["balanced"]:
            criteria = dict(gates["actions"])
    return dict(
        **more,
        code=receipt["code"],
        plan=receipt["plan"],
        package=receipt["package"],
        plan_bundle=oracle["plan"],
        manifest=filehash(rawdir / "SHA256SUMS"),
        cell=log[0]["cell"],
        world=world,
        name=rawdir.name,
        eligibility=eligibility,
        diagnostic=analysis,
        order="balanced" if balanced_order else "fixed",
        pairs=compare(log, plan),
        admission=criteria,
        progress=len(log),
        measured=len(hits),
        pool_counts=sorted(pools),
        hardware_qualified=all(criteria.values()),
        communication_hold=analysis["nccl_observed_clean"] is not True,
        qualified=all(criteria.values()) and analysis["nccl_observed_clean"] is True,
        strict_double=t and e,
        strict_triple=t and e and b,
        alerts=alert,
        arms=obs,
        pilot_errors=oracle["errors"],
        control=plan["control"],
    )


def render(data, dest):
    dest.mkdir()
    write(dest / "audit.json", data)
    emit(data["diagnostic"], dest)
    with (dest / "README.md").open("x") as out:

        def line(x):
            print(x, file=out)

        line(f"### [M] {data['world']}×H200 {data['cell']} · {data['name']}")
        line("")
        line(
            "逐输入平衡轮换，原计划独立封存。"
            if data["order"] == "balanced"
            else "固定执行顺序，逐组 50 轮。"
        )
        line("")
        line(
            "|组别|T s|E kJ|P W|B GPU·s|ΔT / ΔE / ΔP / ΔB|changed/50|FLOP_r|非零任务 / 写入 / 实频命中|评估 / 改写 / 降档 / 回滚 / 否决 / 保持|等待峰值 ms|0x4|缓存 / GET / 预取 / 并行 H2D|峰值 GiB|"
        )
        line("|---|" + "---:|" * 13)
        for arm, v in data["arms"].items():
            d = v["delta_pct"]
            delta = " / ".join(
                f"{d[k]:+.2f}%" if d[k] is not None else "—"
                for k in ("T_iter_ms", "E_iter_j", "P_avg_w", "B_gpu_s")
            )
            fb = "/".join(
                str(v[k])
                for k in [
                    "feedback_evals",
                    "rewrites",
                    "step_downs",
                    "rollbacks",
                    "vetoes",
                    "holds",
                ]
            )
            moves = (
                "/".join(
                    str(v["transport"][k])
                    for k in (
                        "local_cache_hits",
                        "remote_get_count",
                        "prefetch_hits",
                        "parallel_h2d_count",
                    )
                )
                if "remote_get_count" in v["transport"]
                else "—"
            )
            line(
                f"|{arm}|{v['T_iter_ms'] / 1000:.3f}|{v['E_iter_j'] / 1000:.3f}|{v['P_avg_w']:.2f}|{v['B_gpu_s']:.3f}|{delta}|{v['changed']}/50|{v['FLOP_r']:.4f}|{v['actual_locks']}/{v['clock_writes']}/{v['observed_phases']}|{fb}|{v['cw_wait_ms']:.3f}|{v['c4_frac']:.3%}|{moves}|{v['peak_gib']:.2f}|"
            )
        line("")
        if "flex_timing" in data:
            line(
                "单列的已完成窗口余量对照。除 L2-full 反馈以外的四臂与原版使用相同输入、价格、放置、目标和顺序。未改动原版结果。原顺序包摘要为 "
                + data["flex_timing"]["sha256"]
                + "。"
            )
            line("")
        if "video_init" in data:
            q = data["video_init"]
            line(
                f"独立稳态对照。视频初始化三元组 {q['unique']} 个，VAE {q['vae']} 卡次，DiT 首层 {q['dit']} 卡次。单列启动最长 {q['dur_ms'] / 1000:.3f} s、整板合计 {q['total_j'] / 1000:.3f} kJ。位于预热之后、第一个正式窗口之前。独立 Gloo 广播只用于初始化，原有 broker 的池、参数版本和随机状态核验通过。"
            )
            line("")
        if "shape_init" in data:
            q = data["shape_init"]
            line(
                f"R72 唯一形状 {q['unique']} 个，逐卡首层重放 {q['calls']} 次。单列启动耗时最长 {q['longest_ms'] / 1000:.3f} s，板卡计数器合计 {q['total_j'] / 1000:.3f} kJ。计量器关闭、参数版本和随机状态不变，位于 50 个预热窗之后、250 个计量窗之前。"
            )
            line("")
        if "held_phases" in data["arms"]["Base"]:
            line(
                "同卡连续同频的每卡续持 / 命中次数为 "
                + "，".join(
                    f"{a} {v['held_phases']}/{v['held_hits']}"
                    for a, v in data["arms"].items()
                )
                + "。每次硬件设频和被续持的每个阶段均独立核对实频。续持不计作写入。"
            )
            line("")
        if "superseded_resets" in data["arms"]["Base"]:
            line(
                "逐臂实际解锁 / 单槽取消的未下发中间解锁 / 取消前等待峰值 ms 为 "
                + "，".join(
                    f"{a} {v['resets']}/{v['superseded_resets']}/{v['slot_wait_ms']:.6f}"
                    for a, v in data["arms"].items()
                )
                + "。取消不计入硬件命令，超过 5 ms 单独标记。"
            )
            line("")
        line("留出 MAPE 按 [C] 预测对 [M] 独立观测计算，依次为时间和能耗。")
        for k, z in data["pilot_errors"].items():
            line(
                f"- {k}（n={z['n']}）为 {z['T_MAPE_pct']:.3f}% / {z['E_MAPE_pct']:.3f}%。"
            )
        stats = data["eligibility"]
        line("")
        line(
            f"复查原版求解器 {stats['checked_base_winners']}/60 次，Native 的 {stats['native_keys']} 个拟合键中有 {stats['locked_native_keys']} 个锁频键，基线及 L1 的非零目标共 {stats['baseline_targets']} 个。CS 训练键 {stats['fit_keys']} 个，实际改变预测的任务频点 {stats['corrected_prices']} 个。"
        )
        if stats["pure_trial_tasks"]:
            line(
                f"两侧全部 GA 候选共 {stats['pure_trial_tasks']} 项任务均为纯 Ulysses。"
            )
        line(
            f"计划的 L2-only / joint 非零数为 {data['control']['l2_only_locks']} / {data['control']['joint_locks']}，实际动作见表。"
        )
        missed = [k for k, v in data["admission"].items() if not v]
        line("")
        line(
            f"逐轮日志 {data['progress']}/300，实测 {data['measured']}/250，纳秒、能耗计数器、反馈复算与复位通过。告警 {len(data['alerts'])} 条。"
        )
        line(
            "未过门槛为 " + ", ".join(missed) + "。"
            if missed
            else "动作与数据门槛均通过。"
        )
        if data.get("r110", {}).get("balanced"):
            line(
                "Balanced 作为负对照。无需正锁频和改放。所有臂核对零写入，L1、Open、Full 核对 ±0.5% 的时间和能耗范围。独立列出 L2-only。"
            )
        else:
            line(
                f"完整方案同时比 Base 和 L1 更快且耗能更低的判定为 {data['strict_double']}，再要求气泡较 Base 降低的判定为 {data['strict_triple']}。"
            )
        line(
            f"代码 `{data['code']}`，计划清单 `{data['plan_bundle']}`，执行包清单 `{data['package']}`，原件清单 `{data['manifest']}`。"
        )
        if data["communication_hold"]:
            line("**通信干扰 HOLD**。原始数值与机械判定完整保留，无法据此归因于优化。")
        if "r110" in data:
            d = data["paired_devices"]
            line(
                f"标定与本次五组卡序和身份 {d['card_count']}/{d['card_count']} 一致。站点 {', '.join(d['sites'])}，产品名 {', '.join(d['labels'])}，PyTorch {d['torch']}。"
            )
            gate110.render(data, line)
            for kind, sub in data["independent_holdouts"].items():
                short = "512、8192" if kind == "paired_short" else "65536 外推"
                line(f"[C] 对 [M] 的 {short} 留出 MAPE 依次为 T、E。")
                for k, z in sub.items():
                    line(
                        f"- {k}（n={z['n']}）为 {z['T_MAPE_pct']:.3f}% / {z['E_MAPE_pct']:.3f}%。"
                    )
                line("")
        explain(data["diagnostic"], line)
        table(data["pairs"], line)
    seal(dest)


if __name__ == "__main__":
    data = audit(Path(sys.argv[1]))
    print(data["admission"], data["strict_double"], data["strict_triple"])
    render(data, Path(sys.argv[2]))

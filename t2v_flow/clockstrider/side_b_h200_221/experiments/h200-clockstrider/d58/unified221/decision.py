"""Shared L2 computations. Each action is checked against the entire placement."""

from copy import deepcopy
import json
from math import fsum

from policy58 import identity, predecessors, schedule
from unified221 import clockstrider_unified_r123 as u
from unified221.arachne_best_r122_portable import (
    ArachneUnifiedConfig,
    ArachneUnifiedPolicy,
)
from unified221.megatron_uniform_l2_portable_r123 import choose_uniform_l2_rungs
from unified221.physics import predict
from unified221.registry import DEVICE


def op(t):
    return "flexsp_group" if "slots" in t else t["args"]["task_type"]


def shape(t):
    # Local and remote service are different physical regimes. No rank IDs
    # (or actor/clip number) are part of the transferable service key.
    remote = len({r // 8 for r in t["gpus"]}) > 1
    return json.dumps([t["shape"], int(remote)], separators=(",", ":"))


def key(t, f=0):
    return u.PhysicsKey(op(t), shape(t), len(t["gpus"]), f)


def placement(t):
    return tuple(t["gpus"]), tuple(t["parents"])


def quantities(tasks, hz, world, idle, guard=False):
    """DAG critical path plus active energy and all other rank-time at idle."""
    ts = []
    active = []
    busy = []
    for t, f in zip(tasks, hz, strict=True):
        p = t["phys"]
        assert p["sp"] == len(t["gpus"])
        ms, j = predict(p, f)
        active.append(j)
        busy.append(ms * p["sp"])
        if guard and f:
            ms += 2 * DEVICE.switch_ms + p["reserve"] * p["ms"]
        ts.append(ms)
    critical, slack = schedule(tasks, ts)
    idle_gpu_ms = max(0.0, critical * world - fsum(busy))
    a = fsum(active)
    return dict(
        T_ms=critical,
        E_j=a + idle * idle_gpu_ms / 1000,
        B_gpu_s=idle_gpu_ms / 1000,
        active_j=a,
    ), slack


def net_saving(p, hz, world, idle):
    """A positive value is required even if every other rank waits longer."""
    t, e = predict(p, hz)
    return p["j"] - e - idle * (world - p["sp"]) * max(0.0, t - p["ms"]) / 1000


def allowed(p, world, idle, slack):
    out = []
    for row in p["curve"]:
        f = row["mhz"]
        dur, _ = predict(p, f)
        if (
            f < p["delivered"]
            and net_saving(p, f, world, idle) > 0
            and dur - p["ms"] + 2 * DEVICE.switch_ms + p["ms"] * p["reserve"] < slack
        ):
            out.append(row)
    return out


def groups_for(tasks):
    return [
        dict(
            ranks=t["gpus"],
            sm_ms=t["phys"]["ms"] - t["phys"]["comm_ms"],
            comm_ms=t["phys"]["comm_ms"],
            shape_bucket=shape(t),
            sm_eff_mhz_boost=t["phys"]["delivered"],
        )
        for t in tasks
    ]


def static_path(tasks, world, idle, *, warmup=False, balanced=False, uniform=False):
    tasks = predecessors(deepcopy(tasks))
    policy = ArachneUnifiedPolicy(ArachneUnifiedConfig.default_for("h200", world))
    targets = [0] * len(tasks)
    boost, original = quantities(tasks, targets, world, idle)
    flex = "slots" in tasks[0]
    # The uniform reference supplies the initial cap. It may be vetoed or
    # clamped upward by the same hardware and net-energy guards.
    family = "h200" if world == 8 else "h200_n16"
    cap = {}
    if uniform:
        loads = [0.0] * len({tuple(t["gpus"]) for t in tasks})
        ordered = list(dict.fromkeys(tuple(t["gpus"]) for t in tasks))
        for t in tasks:
            loads[ordered.index(tuple(t["gpus"]))] += t["phys"]["ms"]
        cap = dict(
            zip(
                ordered,
                choose_uniform_l2_rungs(
                    loads,
                    family,
                    is_balanced=balanced,
                    sm_eff_mhz_boost=min(t["phys"]["delivered"] for t in tasks),
                ),
                strict=True,
            )
        )
    for i in sorted(range(len(tasks)), key=lambda k: -original[k]):
        t = tasks[i]
        p = t["phys"]
        _, slacks = quantities(tasks, targets, world, idle, True)
        slack = slacks[i]
        t["slack_ms"] = original[i]
        t["uniform_cap"] = cap.get(tuple(t["gpus"]))
        if balanced or warmup:
            t["decision"] = "balanced" if balanced else "warmup"
            continue
        menu = allowed(p, world, idle, slack)
        if uniform:
            start = t["uniform_cap"]
            menu = [row for row in menu if start and row["mhz"] >= start]
        kwargs = dict(
            rung_comp_stretch={r["mhz"]: r["stretch"] for r in menu},
            rung_power_w={r["mhz"]: r["power_w"] for r in menu},
            boost_power_w=p["boost_w"],
        )
        if flex:
            from unified221.flexsp_comm_barrier_r123 import plan_flexsp_group_clocks_r123

            decision = plan_flexsp_group_clocks_r123(
                family=family, groups=groups_for(tasks), **kwargs
            )
            row = decision["group_decisions"][i]
            f, reason = row["chosen_mhz"], row["guard_reason"]
        else:
            result = policy.decide_task_mhz(
                task_op=op(t),
                shape_bucket=shape(t),
                sp=p["sp"],
                sm_ms=p["ms"] - p["comm_ms"],
                comm_ms=p["comm_ms"],
                sm_eff_mhz_boost=p["delivered"],
                path_slack_ms=slack - p["ms"] * p["reserve"],
                **kwargs,
            )
            f, reason = result["mhz"], result["reason"]
        t["decision"] = reason
        if not f:
            continue
        assert f in {r["mhz"] for r in menu} and f < p["delivered"]
        proposed = targets.copy()
        proposed[i] = f
        check, _ = quantities(tasks, proposed, world, idle, True)
        reference, _ = quantities(tasks, targets, world, idle)
        alternative, _ = quantities(tasks, proposed, world, idle)
        if (
            check["T_ms"] <= boost["T_ms"] + 1e-7
            and alternative["E_j"] < reference["E_j"]
        ):
            targets = proposed
        else:
            t["decision"] = "whole_board_veto"
    joint, _ = quantities(tasks, targets, world, idle)
    guard, _ = quantities(tasks, targets, world, idle, True)
    assert guard["T_ms"] <= boost["T_ms"] + 1e-7 and joint["E_j"] <= boost["E_j"] + 1e-7
    return dict(tasks=tasks, boost=boost, targets=targets, joint=joint, guard=guard)


def pair(source, baseline, candidates, world, idle, *, balanced=False, uniform=False):
    """Native is chosen before L2. L1 may keep the original placement."""

    def plan(v):
        return static_path(
            v, world, idle, warmup=source["warmup"], balanced=balanced, uniform=uniform
        )

    base = plan(baseline)
    first = deepcopy(base)

    def score(p):
        return (p["joint"]["T_ms"] * p["joint"]["E_j"], p["boost"]["T_ms"])

    accepted = 1
    seen = set()
    for i, cand in enumerate(candidates):
        if uniform or balanced:
            raise ValueError("fixed placement must not participate in search")
        mark = tuple((tuple(t["gpus"]), t["name"]) for t in cand)
        if mark in seen:
            continue
        seen.add(mark)
        costs, _ = quantities(predecessors(cand), [0] * len(cand), world, idle)
        if any(costs[k] > base["boost"][k] + 1e-7 for k in ("T_ms", "E_j", "B_gpu_s")):
            continue
        v = plan(cand)
        accepted += 1
        if score(v) < score(first):
            first = dict(v, candidate=i)
    for group, k in [(base, "l2_sm_mhz"), (first, "joint_sm_mhz")]:
        for t, hz in zip(group["tasks"], group["targets"], strict=True):
            assert not t["args"].get("target_sm_mhz", 0)
            t["args"][k] = hz
    return dict(
        source=source,
        base=base,
        l1=first,
        changed=identity(base) != identity(first),
        order_changed=[t["name"] for t in base["tasks"]]
        != [t["name"] for t in first["tasks"]],
        eligible_plans=accepted,
    )

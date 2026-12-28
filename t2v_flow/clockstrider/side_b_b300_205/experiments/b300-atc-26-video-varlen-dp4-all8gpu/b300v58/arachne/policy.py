"""Host-only admission and closed-loop feedback. Inputs are already-gathered rows."""

from collections import Counter
from exit_guard import assess, screen
import arm_order
from pathlib import Path
import json
import math

from physics import (
    edges,
    SWITCH_FLOOR,
    TDP,
    safe_cost,
    Graph,
    IDLE,
    transition_energy,
    runs,
)
from protocol import (
    ARMS,
    WORLD,
    SP,
    MODELS,
    PINS,
    RUNGS,
    TAGS,
    digest,
    phase_key,
    require,
)


def attn_work(model, clip):
    b, f, h, w = clip
    layers, heads, d = MODELS[model]
    tokens = ((f + 3) // 4) * (h // 16) * (w // 16)
    # Four attention matmul passes incl. recomputation and two backward passes.
    return 16 * layers * b * heads * d * tokens**2


def verify(path):
    path = Path(path)
    plan_hash = digest(path)
    require(
        plan_hash == json.loads((path.parent / "seal.json").read_text())["plan_sha256"],
        "unsealed plan",
    )
    b = json.loads(path.read_text())
    model = b["model"]
    require(
        b["schema"] == "b300.ara.plan.r108.1"
        and b["release_policy"] == "per_rank_dependency_v1"
        and "exit_guard.py" in b["planner_sources"]
        and b["reference"] == PINS
        and b["modes"] == TAGS
        and b["arms"] == list(ARMS)
        and b["sps"] == list(SP[model])
        and b["geometry"] == list(MODELS[model])
        and b["use_topology"]
        and len(b["plans"]) == 60
        and set(b["rungs"]) <= set(RUNGS),
        "contract mismatch",
    )
    from canonical import inputs, provenance
    from protocol import keys, dump

    tape = inputs(model, b["res"])
    design = list(keys(model, b["res"], RUNGS))
    require(
        b["canonical"] == provenance(model, b["res"])
        and b["schedule"] == arm_order.SCHEDULE
        and b["arm_order_sha256"] == digest(Path(arm_order.__file__))
        and b["rungs"] == list(RUNGS)
        and b["native_keys"] == [list(k) for k, r in design if "native" in r]
        and b["cs_keys"] == [list(k) for k, r in design if "cs" in r]
        and b["seeds"] == [101, 211, 307, 409, 521, 631, 743, 857],
        "design drift",
    )
    arm_order.validate(ARMS)
    ctrl = b["clock"]["controller"]
    require(
        ctrl["mode"] == "video"
        and ctrl["peers"] == [[True] * 8] * 8
        and ctrl["profile_sha256"] == b["topology"]["proof"]
        and b["clock"]["tdp_w"] == TDP
        and b["clock"]["idle_w"] == IDLE,
        "controller calibration missing",
    )
    from switchbook import video_edges

    switch_code = Path(__file__).parent.parent / "switchbook.py"
    profiles = switch_code.parent / "profiles" / ("p" + str(int(ctrl["run"])))
    require(
        b["switch_code_sha256"] == digest(switch_code)
        and ctrl == video_edges(profiles / "switch.json", profiles / "ticks.json"),
        "unbound transition measurements",
    )
    for rel, pin in b["planner_sources"].items():
        require(digest(Path(__file__).with_name(rel)) == pin, "plan code drift")
    warm, counts = set(), Counter()
    for i, plan in enumerate(b["plans"]):
        require(
            plan["iter"] == i
            and plan["phase"] == ("warmup" if i < 10 else "measure")
            and len(plan["clips"]) == 4
            and plan["source_iter"] == tape[i]["source_iter"]
            and dump(plan["clips"]) == dump(tape[i]["clips"]),
            "iteration mismatch",
        )
        for label in ("native", "joint"):
            g = plan[label]
            tasks = g["tasks"]
            require(
                len(tasks) == len(g["clocks"]) == 8 and edges(tasks) == g["parents"],
                "DAG mismatch",
            )
            ends, seen = [], {}
            for j, t in enumerate(tasks):
                op, x, f, h, w, sp = key = phase_key(t)
                slot = t["args"]["slot"]
                ranks = t["gpus"]
                require(
                    sp in SP[model]
                    and MODELS[model][1] % sp == 0
                    and sorted(set(ranks)) == ranks
                    and 0 <= min(ranks) <= max(ranks) < WORLD
                    and [x, f, h, w] == plan["clips"][slot]
                    and sp == t["args"]["sp"]
                    and (op, slot) not in seen
                    and not t["args"].get("target_sm_mhz", 0),
                    "bad placement",
                )
                if op == "DIT":
                    source = t["args"]["data_source_task"]
                    require(
                        source == seen["VAE", slot] and source in t["dependencies"],
                        "missing handoff",
                    )
                seen[op, slot] = t["name"]
                target = g["clocks"][j]
                ms, joules = g["prices"][j][str(target)]
                boost, base_j = g["prices"][j]["0"]
                switch = ctrl["switch_ms"][str(sp)]
                reset = ctrl["reset_ms"][str(sp)]
                require(
                    g["switch_ms"][j] == switch
                    and g["reset_ms"][j] == reset
                    and (
                        (switch is None and reset is None)
                        or (
                            switch is not None
                            and reset is not None
                            and min(switch, reset) >= SWITCH_FLOOR
                        )
                    ),
                    "wrong transition cost",
                )
                require(
                    g["reserve"][j]
                    == max(
                        v["reserve"]
                        for k, v in b["loo"].items()
                        if k.startswith(op + "_")
                    ),
                    "residual mismatch",
                )
                if target:
                    require(
                        target in b["rungs"]
                        and key in warm
                        and switch is not None
                        and min(ms, boost) >= 10 * switch
                        and target in g["allowed_rungs"][j]
                        and target < g["boost_sm_mhz"][j]
                        and g["eligible"][j]
                        and joules
                        + math.fsum(
                            transition_energy(
                                (boost, base_j), (ms, joules), sp, switch, reset
                            )
                        )
                        < base_j,
                        "unsafe action",
                    )
                    ms = safe_cost(boost, ms, g["reserve"][j], switch, reset)
                ends.append(max((ends[p] for p in g["parents"][j]), default=0) + ms)
            model_graph = rebuild(g)
            verify_exits(g, model_graph)
            require(
                all(
                    math.isclose(q[k], v, rel_tol=1e-12)
                    for q, z in [(g["boost"], [0] * 8), (g["score"], g["clocks"])]
                    for k, v in model_graph.score(z).items()
                ),
                "inconsistent power or time model",
            )
            require(
                [list(p) for p in runs(tasks, g["clocks"])] == g["retained_runs"],
                "wrong retained spans",
            )
            require(
                len(seen) == 8
                and max(ends) <= g["boost"]["T_ms"]
                and math.isclose(max(ends), g["guarded_ms"])
                and (not any(g["clocks"]) or g["score"]["E_j"] < g["boost"]["E_j"]),
                "guard failed",
            )
            if i < 10:
                warm.update(phase_key(t) for t in tasks)
            else:
                counts[label] += sum(bool(x) for x in g["clocks"])
        require(
            all(
                plan["joint"]["boost"][k] <= plan["native"]["boost"][k]
                for k in ("T_ms", "E_j", "active_j", "B_gpu_s")
            ),
            "nonmonotone L1",
        )
    require(
        counts["native"] == b["counts"]["L2_locks"]
        and counts["joint"] == b["counts"]["L1+L2_locks"],
        "lock mismatch",
    )
    b["plan_sha256"] = plan_hash
    return b


def schedule(plan):
    return arm_order.order(ARMS, plan["iter"])


def graph(plan, arm):
    return plan["native" if arm in ("Native", "L2") else "joint"]


def ema(old, x):
    return x if old is None else old + 2 * (x - old) / 3


def critical_path(parents, durations, tasks):
    """Measured longest path on the union of handoff and per-rank edges."""
    require(
        len(durations) == len(tasks) == len(parents)
        and all(math.isfinite(t) and t > 0 for t in durations),
        "missing duration",
    )
    ends = []
    for i, ms in enumerate(durations):
        require(all(0 <= p < i for p in parents[i]), "cyclic graph")
        ends.append(max((ends[p] for p in parents[i]), default=0.0) + ms)
    deadlines = [max(ends)] * len(tasks)
    for i in reversed(range(len(tasks))):
        for p in parents[i]:
            deadlines[p] = min(deadlines[p], deadlines[i] - durations[i])
    slack = [max(0.0, d - t) for d, t in zip(deadlines, ends, strict=True)]
    ranks = {
        r
        for task, x in zip(tasks, slack, strict=True)
        if x <= 1e-6
        for r in task["gpus"]
    }
    return slack, ranks


def rebuild(g):
    model = Graph.__new__(Graph)
    model.tasks, model.parents, model.reserve = g["tasks"], g["parents"], g["reserve"]
    model.table = [{int(k): v for k, v in row.items()} for row in g["prices"]]
    model.switch = g["switch_ms"]
    model.reset = g.get("reset_ms", model.switch)
    return model


def forecast(g, i, current, candidate, peers, slack):
    prices = g["prices"][i]
    a, b = prices[str(current)], prices[str(candidate)]
    ratio = b[0] / a[0]
    active = max(p["active_ms"] for _, p in peers)
    stretch = max(0.0, active * (ratio - 1))
    reserve = max(0.02, g["reserve"][i]) * active * (1 + ratio)
    switch = g["switch_ms"][i]
    reset = g.get("reset_ms", g["switch_ms"])[i]
    budget = switch + reset + stretch + reserve
    extension = max(0.0, budget - slack)
    # Workload-specific steady/first prices supply the active energy ratio.
    # Use the observed mean watts of each participating board for the scale.
    active_j = math.fsum(
        min(TDP, 1000 * r["energy_j"] / r["time_ms"]) * p["active_ms"] / 1000
        for r, p in peers
    )
    # An alternative cap is planned for a future occurrence. Charge only
    # incremental transition energy vs the existing static cap, never a
    # second copy of already-priced active work or credit for a saved edge.
    switch_j = max(
        0.0,
        math.fsum(transition_energy(prices["0"], b, len(peers), switch, reset))
        - math.fsum(transition_energy(prices["0"], a, len(peers), switch, reset)),
    )
    # A lower clock cannot save the power of an already waiting board.
    # In particular an observed average below the idle estimate gives no
    # positive energy budget for a step, even when the ratio looks good.
    idle_floor = IDLE * math.fsum(p["active_ms"] for _, p in peers) / 1000
    available = max(0.0, active_j - idle_floor)
    change = max(-available, active_j * (b[1] / a[1] - 1))
    idle_j = WORLD * IDLE * extension / 1000
    return dict(
        predicted_stretch_ms=stretch,
        uncertainty_reserve_ms=reserve,
        budget_ms=budget,
        wall_stretch_ms=extension,
        transition_j=switch_j,
        waiting_board_j=idle_j,
        available_j=available,
        net_j=change + switch_j + idle_j,
    )


def with_exit_proof(g):
    """Apply the delivery constraint after selecting both Boost placements."""
    model = rebuild(g)
    targets, proof = screen(model, g["clocks"])
    return dict(
        g,
        release_guard=proof,
        clocks=targets,
        score=model.score(targets),
        guarded_ms=model.score(targets, True)["T_ms"],
        retained_runs=runs(g["tasks"], targets),
    )


def verify_exits(g, model):
    before = g["release_guard"][0]["targets"]
    require(
        len(before) == len(g["tasks"])
        and all(
            not f or (g["eligible"][i] and f in g["allowed_rungs"][i])
            for i, f in enumerate(before)
        ),
        "invalid input to dependency check",
    )
    caps, history = screen(model, before)
    require(
        caps == g["clocks"]
        and history == g["release_guard"]
        and not assess(model, caps)[0],
        "release evidence mismatch",
    )


def protect_live(g, offers):
    """A veto can split a retained span. Recheck the remaining physical caps."""
    targets = [p["target_mhz"] for p in offers]
    if not any(targets):
        return
    caps, _ = screen(rebuild(g), targets)
    for p, f in zip(offers, caps, strict=True):
        if f != p["target_mhz"]:
            require(not f, "release check increased cap")
            p.update(target_mhz=0, admitted=False, release_guard_veto=True)


class Controller:
    """R108 state on CPU. Never carry a decision across unrelated phase shapes."""

    def __init__(self):
        self.warm = {}
        self.states = {}
        self.veto = set()
        self.durations = {}

    def offer(self, plan, arm):
        g = graph(plan, arm)
        rows, occ, durations = [], Counter(), []
        for i, t in enumerate(g["tasks"]):
            key = phase_key(t)
            shape = (key, tuple(sorted(t["gpus"])))
            occ[shape] += 1
            request = (
                g["clocks"][i]
                if arm not in ("Native", "L1") and plan["iter"] >= 10
                else 0
            )
            identity = (*shape, occ[shape], request)
            warm = self.warm.get(key, 0.0)
            durations.append(self.durations.get(key, warm))
            switch = g["switch_ms"][i]
            admitted = bool(
                request
                and g["eligible"][i]
                and switch is not None
                and warm >= 10 * switch
            )
            veto = arm == "Closed" and identity[:-1] in self.veto
            rows.append(
                dict(
                    identity=identity,
                    requested_mhz=request,
                    warm_min_ms=warm,
                    admitted=admitted,
                    target_mhz=request if admitted and not veto else 0,
                )
            )
        if arm == "Closed":
            for j, p in enumerate(rows):
                state = self.states.get(p["identity"], {})
                if p["target_mhz"] and state.get("step"):
                    proposed = state["step"]
                    p["step_blocked"] = True
                    if min(durations) <= 0 or not self.allowed(g, rows, j, proposed):
                        continue
                    slack, critical = critical_path(g["parents"], durations, g["tasks"])
                    if (
                        critical.isdisjoint(g["tasks"][j]["gpus"])
                        and slack[j] > state["budget"]
                    ):
                        p.update(target_mhz=proposed, step_blocked=False)
                        durations[j] += state["budget"]
        if "release_guard" in g:
            protect_live(g, rows)
        return rows

    @staticmethod
    def allowed(g, rows, i, freq):
        if freq not in g["allowed_rungs"][i]:
            return False
        obj = rebuild(g)
        clocks = [p["target_mhz"] for p in rows]
        current = obj.score(clocks)
        clocks[i] = freq
        ms, j = obj.table[i][freq]
        switch = obj.switch[i]
        return (
            0 < freq < g["boost_sm_mhz"][i]
            and switch is not None
            and min(ms, obj.table[i][0][0]) >= 10 * switch
            and j
            + math.fsum(
                transition_energy(
                    obj.table[i][0],
                    (ms, j),
                    len(obj.tasks[i]["gpus"]),
                    switch,
                    obj.reset[i],
                )
            )
            < obj.table[i][0][1]
            and obj.score(clocks, True)["T_ms"] <= g["boost"]["T_ms"]
            and ("release_guard" not in g or not assess(obj, clocks)[0])
            and obj.score(clocks)["E_j"] < current["E_j"]
        )

    def decide(self, g, i, offers, peers, wall, slack, critical):
        offer = offers[i]
        key = offer["identity"]
        current = offer["target_mhz"]
        planned = offer["requested_mhz"]
        switch = g["switch_ms"][i]
        rows = [p for _, p in peers]
        max_wait = max(max(p["cw_wait_ms"], p["reset_ms"]) for p in rows)
        st = self.states.setdefault(
            key,
            dict(target=planned, slack=None, wall=None, streak=0, step=0, budget=0.0),
        )
        before = st.copy()
        if current != st["target"]:
            st.update(target=current, slack=None, streak=0, step=0)
        st["slack"] = ema(st["slack"], slack)
        over = st["wall"] is not None and wall > st["wall"] * 1.005
        if current == planned and not over:
            st["wall"] = ema(st["wall"], wall)
        reason = next(
            (
                name
                for bad, name in (
                    (max_wait > 15.0, "clock_wait"),
                    (any(p.get("late_lock", False) for p in rows), "late"),
                    (
                        bool(current)
                        and any(abs(p["sm_mhz_end"] - current) > 30 for p in rows),
                        "droop",
                    ),
                    (critical, "critical"),
                    (
                        slack
                        < max(
                            switch + g.get("reset_ms", g["switch_ms"])[i], 0.02 * wall
                        ),
                        "low_slack",
                    ),
                    (over, "overshoot"),
                    (min(p["active_ms"] for p in rows) < 10 * switch, "short"),
                    (key[:-1] in self.veto, "vetoed"),
                )
                if bad
            ),
            None,
        )
        info = dict(
            index=i,
            critical=critical,
            slack_ms=slack,
            max_wait_ms=max_wait,
            overshoot=over,
            before=before,
            action="holds",
            rollback=False,
            next_mhz=current,
            reason="floor",
        )
        if reason:
            st.update(streak=0, step=0, target=0)
            info["reason"] = reason
            # An already-vetoed rank is still an evaluated veto, never
            # evidence for a static hold or a new physical rollback.
            info.update(
                rollback=bool(current), next_mhz=0, action="rollbacks_or_vetoes"
            )
            if current:
                self.veto.add(key[:-1])
        else:
            candidates = [f for f in g["allowed_rungs"][i] if f < current]
            # Do not skip a rung that was vetoed by the physical fit.
            next_lower = max(
                (int(f) for f in g["prices"][i] if 0 < int(f) < current), default=None
            )
            if next_lower not in candidates:
                st["streak"] = 0
            else:
                cost = forecast(
                    g, i, current, next_lower, peers, min(st["slack"], slack)
                )
                info.update(cost, candidate_mhz=next_lower)
                if cost["wall_stretch_ms"] > 0 or not self.allowed(
                    g, offers, i, next_lower
                ):
                    st["streak"], info["reason"] = 0, "guard"
                elif cost["net_j"] >= 0:
                    st["streak"], info["reason"] = 0, "energy"
                else:
                    st["streak"] += 1
                    info["reason"] = "first_safe"
                    if st["streak"] >= 2:
                        st.update(
                            streak=0,
                            slack=None,
                            target=next_lower,
                            step=next_lower,
                            budget=cost["budget_ms"],
                        )
                        info.update(
                            reason="step_down", action="step_downs", next_mhz=next_lower
                        )
        return dict(**info, after=st.copy())

    def observe(self, plan, arm, offers, ranks):
        g = graph(plan, arm)
        tasks = g["tasks"]
        wall = max(r["time_ms"] for r in ranks)
        peers = [[] for _ in tasks]
        deadlines = [math.inf] * len(tasks)
        finish = {}
        for r in ranks:
            rank = r["rank"]
            require(
                [p["index"] for p in r["phases"]]
                == [i for i, t in enumerate(tasks) if rank in t["gpus"]],
                "phase order",
            )
            finish[rank] = max((p["end_ms"] for p in r["phases"]), default=0.0)
            end = r["time_ms"]
            for p in reversed(r["phases"]):
                i = p["index"]
                require(
                    p["target_mhz"] == offers[i]["target_mhz"], "rank frequency split"
                )
                peers[i].append((r, p))
                deadlines[i] = min(deadlines[i], end)
                end = p["start_ms"]
                for parent in g["parents"][i]:
                    deadlines[parent] = min(deadlines[parent], end)
        durations = []
        for i, group in enumerate(peers):
            require(
                sorted(r["rank"] for r, _ in group) == tasks[i]["gpus"],
                "incomplete phase",
            )
            durations.append(max(p["active_ms"] + p["cw_wait_ms"] for _, p in group))
            for _, p in group:
                p["handoff_slack_ms"] = max(0.0, deadlines[i] - p["end_ms"])
            key = phase_key(tasks[i])
            if plan["iter"] < 10 and arm in ("Native", "L1"):
                self.warm[key] = min(
                    self.warm.get(key, math.inf), *(p["active_ms"] for _, p in group)
                )
        if arm != "Closed" or plan["iter"] < 10:
            return []
        path, critical = critical_path(g["parents"], durations, tasks)
        last = max(finish.values())
        critical.update(r for r, x in finish.items() if last - x <= 1e-6)
        out = []
        for i, t in enumerate(tasks):
            self.durations[phase_key(t)] = durations[i]
            if not offers[i]["admitted"]:
                self.states.pop(offers[i]["identity"], None)
                continue
            slack = min(
                path[i],
                *(p["handoff_slack_ms"] for _, p in peers[i]),
                *(last - finish[r] for r in t["gpus"]),
            )
            out.append(
                self.decide(
                    g,
                    i,
                    offers,
                    peers[i],
                    wall,
                    slack,
                    not critical.isdisjoint(t["gpus"]),
                )
            )
        return out

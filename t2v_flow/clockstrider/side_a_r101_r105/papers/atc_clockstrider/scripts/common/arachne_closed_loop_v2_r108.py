"""R108 L2. CPU decisions after R102's existing end barrier and object gather.

Each worker sees the same complete sample. Never query a device, add a fence,
change placement or issue a clock RPC here. Only edit fresh D46 phase targets.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "atc47"))
import exec_arachne_upstream_flow_r102 as upstream  # noqa: E402
from arachne_closed_loop_exec_r68 import CLOSED_LOOP, Offsets, Replay, schedule  # noqa: E402
from arachne_closed_loop_l2_r68 import RUNGS, handoff_slack  # noqa: E402
from closed_loop_l2_r68 import ema  # noqa: E402

d = upstream.d
require = d.require
PROFILES = HERE / "profiles_r108.json"
POLICY = "ClosedLoopL2_v2_r108"
COUNTERS = (
    "feedback_evals",
    "step_downs",
    "rollbacks_or_vetoes",
    "holds",
    "active_locks",
    "applied_step_downs",
    "applied_vetoes",
    "gated",
)


def profile(world, cell):
    prefix = {8: "h100_8g", 16: "rtx5090_16g"}[world]
    return json.loads(PROFILES.read_bytes())[f"{prefix}__{cell}"]


def policy_id(calibration):
    return dict(
        policy=POLICY,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        calibration_sha256=d.r9.digest(calibration),
    )


def summary(rows, calibration):
    counts = {k: sum(row[k] for row in rows) for k in COUNTERS}
    return dict(
        policy_id(calibration),
        iterations=len(rows),
        **counts,
        feedback_ran=counts["feedback_evals"] > 0,
        targets_changed=counts["applied_step_downs"] + counts["applied_vetoes"] > 0,
    )


def identities(dag):
    # A changing clip ID is not a new shape. Distinguish repeated tasks in one DAG.
    seen = Counter()
    for task in dag.ordered:
        key = (d.v4._phase_key(task), tuple(sorted(task["gpus"])))
        seen[key] += 1
        yield task, (*key, seen[key])


def critical_path(dag, durations):
    """Longest paths with producer edges and serialization on every participant."""
    parents, ends, last = {}, {}, {}
    for task in dag.ordered:
        name, gang = task["name"], task["gpus"]
        parents[name] = set(dag.parents[name]) | {last[r] for r in gang if r in last}
        ends[name] = max((ends[p] for p in parents[name]), default=0.0) + durations[name]
        last.update(dict.fromkeys(gang, name))
    wall = max(ends.values())
    deadline = dict.fromkeys(ends, wall)
    for name in reversed(ends):
        for p in parents[name]:
            deadline[p] = min(deadline[p], deadline[name] - durations[name])
    slack = {n: max(0.0, deadline[n] - end) for n, end in ends.items()}
    ranks = {r for n, ms in slack.items() if ms <= 1e-6 for r in dag.by_name[n]["gpus"]}
    return slack, ranks


@dataclass
class State:
    target: int
    slack: float | None = None
    streak: int = 0
    budget: float = 0.0
    wall: float | None = None


class ClosedLoopL2_v2:
    """One instance per CL cell. One observation and decision per admitted gang."""

    def __init__(self, world, calibration, switch_ms=15.0):
        require(switch_ms == 15 and world in RUNGS, "R108 uses the calibrated 15 ms switch")
        self.world, self.model, self.switch = world, calibration, switch_ms
        self.veto = set()
        self.states = {}
        self.durations = {}

    def ladder(self, task):
        return RUNGS[self.world] if task["args"]["task_type"] == "DIT" else (0, 1650)

    def _forecast(self, task, current, candidate, peers, slack):
        model = self.model
        fit = model[task["args"]["task_type"]]
        peak, tdp = model["peak"], model["board_w"]
        a, b = current or peak, candidate or peak
        ratio = (1 + fit["alpha"] * (peak / b - 1)) / (1 + fit["alpha"] * (peak / a - 1))
        power_ratio = max(0.35, (b / peak) ** fit["gamma"]) / max(0.35, (a / peak) ** fit["gamma"])
        ms = max(p["active_ms"] for _, p in peers)
        stretch = max(0.0, ms * (ratio - 1))
        reserve = max(0.02, fit["reserve"]) * ms * (1 + ratio)
        budget = 2 * self.switch + stretch + reserve
        extension = max(0.0, budget - slack)
        # Use measured rank-average board watts as a proxy for phase watts.
        # No idle credit for consuming a bubble. Bill both transitions at TDP,
        # and the *entire* board set for any uncovered wall time.
        active_j = math.fsum(
            min(tdp, r["energy_j"] / r["time_s"]) * p["active_ms"] / 1000 for r, p in peers
        )
        switch_j = 2 * self.switch * tdp * len(peers) / 1000
        idle_j = self.world * model["idle_w"] * extension / 1000
        delta = active_j * (power_ratio * ratio - 1) + switch_j + idle_j
        return dict(
            predicted_stretch_ms=stretch,
            uncertainty_reserve_ms=reserve,
            budget_ms=budget,
            wall_stretch_ms=extension,
            transition_j=switch_j,
            waiting_board_j=idle_j,
            net_j=delta,
        )

    def _decide(self, task, key, peers, wall, slack, critical):
        rows = [p for _, p in peers]
        current = rows[0]["target_mhz"]
        plan = rows[0]["requested_mhz"]
        ladder = self.ladder(task)
        require(current in ladder and plan in ladder, "uncalibrated rung")
        max_wait = max(p["cw_wait_ms"] for p in rows)
        state = self.states.setdefault((key, plan), State(plan))
        # Only carry evidence across two observations at the same executed rung.
        if current != state.target:
            state.target, state.slack, state.streak = current, None, 0
        state.slack = ema(state.slack, slack)
        overshoot = state.wall is not None and wall > state.wall * 1.005
        info = dict(
            phase=task["name"],
            plan_mhz=plan,
            target_mhz=current,
            next_mhz=current,
            peer_slack_ms=slack,
            ema_ms=state.slack,
            critical=critical,
            max_wait_ms=max_wait,
            baseline_ms=state.wall,
            overshoot=overshoot,
            action="holds",
            reason="floor",
        )
        if current == plan and not overshoot:
            state.wall = ema(state.wall, wall)
        unsafe = next(
            (
                label
                for bad, label in (
                    (max_wait > 15.0, "clock_wait"),
                    (critical, "critical"),
                    (slack < max(2 * self.switch, 0.02 * wall), "low_slack"),
                    (overshoot, "overshoot"),
                    (min(p["active_ms"] for p in rows) < 10 * self.switch, "short"),
                )
                if bad
            ),
            None,
        )
        if unsafe or key in self.veto:
            state.streak = 0
            info["reason"] = unsafe or "vetoed"
            if current:
                self.veto.add(key)
                state.target = 0
                info.update(action="rollbacks_or_vetoes", next_mhz=0)
            return info
        pos = ladder.index(current)
        if pos + 1 == len(ladder):
            return info
        candidate = ladder[pos + 1]
        cost = self._forecast(task, current, candidate, peers, min(state.slack, slack))
        info.update(cost, candidate_mhz=candidate)
        if cost["wall_stretch_ms"] > 0 or min(slack, state.slack) <= cost["budget_ms"]:
            state.streak, info["reason"] = 0, "reserve"
        elif not cost["net_j"] < 0:
            state.streak, info["reason"] = 0, "energy"
        else:
            state.streak += 1
            info["reason"] = "first_safe"
            if state.streak >= 2:
                state.target, state.budget = candidate, cost["budget_ms"]
                state.streak, state.slack = 0, None
                info.update(action="step_downs", reason="step_down", next_mhz=candidate)
        return info

    def observe(self, dag, sample):
        ranks = sample["ranks"]
        require([r["rank"] for r in ranks] == list(range(self.world)), "incomplete ranks")
        require(
            all(math.isfinite(r[k]) and r[k] > 0 for r in ranks for k in ("time_s", "energy_j"))
            and sample["time_s"] == max(r["time_s"] for r in ranks),
            "invalid board measurements",
        )
        handoff_slack(dag, ranks)
        groups = defaultdict(list)
        finish = {}
        for r in ranks:
            require(
                [p["phase"] for p in r["phases"]]
                == [t["name"] for t in dag.ordered if r["rank"] in t["gpus"]],
                "incomplete gang or wrong phase order",
            )
            finish[r["rank"]] = max((p["end_ms"] for p in r["phases"]), default=0.0)
            for p in r["phases"]:
                require(
                    all(math.isfinite(p[k]) and p[k] >= 0 for k in ("active_ms", "cw_wait_ms"))
                    and p["ack_mhz"] == p["target_mhz"],
                    "invalid timing or clock acknowledgment",
                )
                groups[p["phase"]].append((r, p))
        wall = sample["time_s"] * 1000
        durations = {
            name: max(p["active_ms"] + p["cw_wait_ms"] for _, p in peers)
            for name, peers in groups.items()
        }
        path_slack, critical = critical_path(dag, durations)
        last = max(finish.values())
        critical.update(rank for rank, end in finish.items() if last - end <= 1e-6)
        counts = dict.fromkeys(COUNTERS, 0)
        actions = []
        for task, key in identities(dag):
            name = task["name"]
            peers = groups[name]
            rows = [p for _, p in peers]
            self.durations[key[0]] = durations[name]
            require(
                len({(p["requested_mhz"], p["admitted"], p["target_mhz"]) for p in rows}) == 1,
                "split gang clock policy",
            )
            p = rows[0]
            if not p["admitted"]:
                require(p["target_mhz"] == 0, "gated phase locked")
                self.states.pop((key, p["requested_mhz"]), None)
                counts["gated"] += 1
                continue
            slack = min(
                path_slack[name],
                *(p["handoff_slack_ms"] for p in rows),
                *(last - finish[r] for r in task["gpus"]),
            )
            action = self._decide(task, key, peers, wall, slack, not critical.isdisjoint(task["gpus"]))
            actions.append(action)
            counts["feedback_evals"] += 1
            counts[action["action"]] += 1
            counts["active_locks"] += int(bool(p["target_mhz"]))
            if p["target_mhz"] != p["requested_mhz"]:
                counts["applied_step_downs" if p["target_mhz"] else "applied_vetoes"] += 1
        sample.update(counts, feedback_actions=actions)
        return counts

    def targets(self, dag, estimates):
        # Recheck placement on the receiving iteration, including interacting
        # proposals. Never spend the same slack twice. Unknown work blocks trials.
        durations, proposals, out = {}, [], {}
        for task, key in identities(dag):
            name, shape = task["name"], key[0]
            plan = d.target(self.world, task["args"]["target_sm_mhz"])
            duration = self.durations.get(shape, estimates.get(shape, 0.0))
            durations[name] = duration
            state = self.states.get((key, plan))
            if key in self.veto:
                out[name] = 0
            elif (
                state
                and state.target != plan
                and d.v4.admit_phase(estimates.get(shape, 0.0), self.switch)
            ):
                proposals.append((task, state))
        if min(durations.values()) > 0:
            for task, state in proposals:
                name = task["name"]
                slack, critical = critical_path(dag, durations)
                if critical.isdisjoint(task["gpus"]) and slack[name] > state.budget:
                    out[name] = state.target
                    durations[name] += state.budget
        return out

    def apply(self, dag, rank, phases, estimates):
        targets = self.targets(dag, estimates)
        for task, p in phases:
            if p["admitted"]:
                p["target_mhz"] = targets.get(task["name"], p["target_mhz"])


class ReplayV2(Replay):
    def __init__(self, world, *, closed_loop):
        require(closed_loop, "R108 replay is CL only")
        super().__init__(world, arms=(CLOSED_LOOP,), order=schedule)
        self.engine.Telemetry = Offsets

    def bind(self, cell, switch_ms):
        calibration = profile(self.world, cell)
        loop = ClosedLoopL2_v2(self.world, calibration, switch_ms)
        base_result = self.api.result

        def phases(dag, rank, world, dvfs, estimates, switch_ms):
            items = d.phases(dag, rank, world, dvfs, estimates, switch_ms)
            if dvfs:
                loop.apply(dag, rank, items, estimates)
            return items

        def observation(row, ranks, world):
            sample = d.observation(row, ranks, world)
            if row["phase"] == "measure":
                loop.observe(self.dags[row["iter"]], sample)
            return sample

        def result(bundle, config, pairs, samples):
            doc = base_result(bundle, config, pairs, samples)
            doc["feedback_summary"] = summary(samples[CLOSED_LOOP], calibration)
            return doc

        self.api.phases, self.api.observation, self.api.result = phases, observation, result
        return policy_id(calibration)

#!/usr/bin/env python3
"""Standalone Arachne Best r114 policy and same-process worker.

Only stable r108/r102 project modules are imported here. No device imports or
clock operations occur on import or in preflight. Predictions are logged as
predictions; CPU checks do not constitute measured GPU savings.
"""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, field
import hashlib
import importlib.util
import inspect
import io
import json
import math
from pathlib import Path
import statistics
import sys
import tarfile
import tempfile
import threading
import time
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "side_a_r101_r105/papers/atc_clockstrider/scripts"
sys.path[:0] = [str(SCRIPTS / name) for name in ("common", "atc47", "atc48")
                if (SCRIPTS / name).is_dir()]
sys.path[:0] = [str(HERE), str(HERE.parent / "atc47")]
import arachne_closed_loop_v2_r108 as v2  # noqa: E402
import exec_arachne_upstream_flow_r102 as upstream  # noqa: E402

d, require = upstream.d, upstream.d.require
BEST, OPEN = "CS_Best", "L1+L2-Open"
POLICY = "Arachne Best (r114)"
RESULT = "result_best_r114.json"
WARMUP_IDS, MEASURED_IDS = tuple(range(10)), tuple(range(10, 60))


@dataclass(frozen=True)
class BestConfig:
    closed_loop_v3: bool = True
    warmup_reserve: bool = True
    bridge_boost_sandwiches: bool = True
    pre_unlock: bool = True
    nonblocking_boost: bool = True
    tail_park: bool = True
    concurrent_prefetch: bool = True
    cooldown: int = 3
    max_strikes: int = 2
    severe_wait_ms: float = 60.0
    overshoot_ratio: float = 1.005
    pre_unlock_lead_ms: float = 20.0
    restore_lead_ms: float = 40.0

    def __post_init__(self):
        require(type(self.cooldown) is int and type(self.max_strikes) is int
                and self.cooldown >= 3 and self.max_strikes >= 2, "invalid rollback guards")
        require(all(math.isfinite(x) and x > 0 for x in
                    (self.severe_wait_ms, self.pre_unlock_lead_ms, self.restore_lead_ms)),
                "invalid timing guards")
        require(self.restore_lead_ms >= 40 and math.isfinite(self.overshoot_ratio)
                and self.overshoot_ratio > 1, "invalid safety margin")

    @classmethod
    def profile(cls, family, name="best", **overrides):
        require(family in ("h100", "5090") and name in ("best", "open"), "unknown profile")
        values = dict(pre_unlock_lead_ms=20.0 if family == "h100" else 8.0)
        if name == "open":
            values.update({key: False for key in FLAG_NAMES})
        values.update(overrides)
        return cls(**values)


FLAG_NAMES = ("closed_loop_v3", "warmup_reserve", "bridge_boost_sandwiches", "pre_unlock",
              "nonblocking_boost", "tail_park", "concurrent_prefetch")


@dataclass
class BestState:
    target: int
    budget: float = 0.0
    slack: float | None = None
    safe: int = 0
    overshoots: int = 0
    severe: int = 0
    cooldown_left: int = 0
    strikes: int = 0
    reentry: bool = False
    dwell: int = 0
    executed: int | None = None
    wall_by_rung: dict = field(default_factory=dict)


class BestClosedLoopL2(v2.ClosedLoopL2_v2):
    """Post-gather CPU controller; never issues clock writes or adds fences."""

    def __init__(self, world, calibration, switch_ms=15.0, config=None):
        super().__init__(world, deepcopy(calibration), switch_ms)
        self.config = config or BestConfig.profile({8: "h100", 16: "5090"}[world])
        self.history = defaultdict(lambda: deque(maxlen=10))
        self.handoffs = {}

    def _forecast(self, task, current, candidate, peers, slack):
        # Tighten only from earlier *completed* observations at this same rung
        # and shape. This iteration is appended only after all its decisions.
        fit = self.model[task["args"]["task_type"]]
        old = fit["reserve"]
        values = self.history[(d.v4._phase_key(task), current)]
        if self.config.warmup_reserve and len(values) >= 3:
            cv = statistics.pstdev(values) / statistics.mean(values)
            fit["reserve"] = min(old, max(0.02, 2 * cv))
        try:
            cost = super()._forecast(task, current, candidate, peers, slack)
            cost["reserve_prior_count"] = len(values)
            cost["reserve_fraction"] = max(0.02, fit["reserve"])
            return cost
        finally:
            fit["reserve"] = old

    def _decide(self, task, key, peers, wall, slack, critical):
        current, plan = (peers[0][1][k] for k in ("target_mhz", "requested_mhz"))
        ladder = self.ladder(task)
        require(current in ladder and plan in ladder, "uncalibrated rung")
        state = self.states.setdefault((key, plan), BestState(plan))
        if state.executed != current:
            state.executed, state.overshoots, state.severe = current, 0, 0
            state.safe, state.slack, state.dwell = 0, None, 0
        state.slack = v2.ema(state.slack, slack)
        baseline = state.wall_by_rung.get(current)
        overshoot = baseline is not None and wall > baseline * self.config.overshoot_ratio
        state.overshoots = state.overshoots + 1 if overshoot else 0
        max_wait = max(p["cw_wait_ms"] for _, p in peers)
        state.severe = state.severe + 1 if max_wait > self.config.severe_wait_ms else 0
        if not overshoot:
            state.wall_by_rung[current] = v2.ema(baseline, wall)
        info = dict(phase=task["name"], plan_mhz=plan, target_mhz=current, next_mhz=current,
                    peer_slack_ms=slack, ema_ms=state.slack, critical=critical,
                    max_wait_ms=max_wait, baseline_ms=baseline, overshoot=overshoot,
                    overshoot_streak=state.overshoots, action="holds", reason="floor")
        # durations already include cw_wait_ms. Do not subtract that wait again.
        wait_bad = max_wait > self.switch and slack < 2 * self.switch
        unsafe = next((reason for bad, reason in (
            (critical, "critical"),
            (wait_bad or state.severe >= 2, "clock_wait_slack"),
            (slack < max(2 * self.switch, .02 * wall), "low_slack"),
            (state.overshoots >= 2, "overshoot"),
            (min(p["active_ms"] for _, p in peers) < 10 * self.switch, "short"),
        ) if bad), None)
        if state.cooldown_left:
            state.cooldown_left -= 1
            state.safe = 0
            info.update(next_mhz=0, reason="cooldown", cooldown_left=state.cooldown_left)
            return info
        if unsafe:
            state.safe = 0
            info["reason"] = unsafe
            if current:
                state.target, state.budget = 0, 0.0
                state.strikes = min(self.config.max_strikes, state.strikes + 1)
                state.cooldown_left, state.reentry = self.config.cooldown, True
                state.overshoots = state.severe = 0
                info.update(action="rollbacks_or_vetoes", next_mhz=0, strikes=state.strikes)
            return info
        # One overshoot is neither a rollback nor evidence supporting a step.
        if overshoot:
            state.safe = 0
            info["reason"] = "single_overshoot"
            return info
        if state.reentry:
            state.safe += 1
            info["reason"] = "readmission_guard"
            if state.safe >= 2 * max(1, state.strikes):
                state.reentry, state.safe = False, 0
                state.target = plan
                state.wall_by_rung.clear()  # clean, matching-rung re-admission trial
                info.update(next_mhz=plan, reason="readmission_trial")
            return info
        state.dwell += 1
        if current and state.dwell < self.config.cooldown:
            info["reason"] = "rung_dwell"
            return info
        if state.dwell >= self.config.cooldown:
            state.strikes = 0
        pos = ladder.index(current)
        if pos + 1 == len(ladder):
            return info
        candidate = ladder[pos + 1]
        cost = self._forecast(task, current, candidate, peers, min(state.slack, slack))
        info.update(cost, candidate_mhz=candidate)
        if cost["wall_stretch_ms"] > 0 or min(state.slack, slack) <= cost["budget_ms"]:
            state.safe, info["reason"] = 0, "reserve"
        elif cost["net_j"] >= 0:
            state.safe, info["reason"] = 0, "energy"
        else:
            state.safe += 1
            info["reason"] = "first_safe"
            if state.safe >= 2:
                state.target, state.budget = candidate, cost["budget_ms"]
                state.safe, state.slack = 0, None
                info.update(action="step_downs", reason="step_down", next_mhz=candidate)
        return info

    def observe(self, dag, sample, *, warmup=False):
        ranks = sample["ranks"]
        require([r["rank"] for r in ranks] == list(range(self.world)), "incomplete ranks")
        require(all(math.isfinite(r[k]) and r[k] > 0 for r in ranks for k in ("time_s", "energy_j"))
                and sample["time_s"] == max(r["time_s"] for r in ranks), "invalid measurements")
        v2.handoff_slack(dag, ranks)
        groups = defaultdict(list)
        for rank in ranks:
            require([p["phase"] for p in rank["phases"]] ==
                    [t["name"] for t in dag.ordered if rank["rank"] in t["gpus"]],
                    "incomplete gang or wrong phase order")
            for p in rank["phases"]:
                require(all(math.isfinite(p[k]) and p[k] >= 0 for k in ("active_ms", "cw_wait_ms")),
                        "invalid phase timing")
                require(p["ack_mhz"] is None or type(p["ack_mhz"]) is int, "invalid acknowledgment")
                require(not p["target_mhz"] or p["ack_mhz"] == p["target_mhz"], "lock not fenced")
                groups[p["phase"]].append((rank, p))
        durations = {n: max(p["active_ms"] + p["cw_wait_ms"] for _, p in ps)
                     for n, ps in groups.items()}
        path_slack, _ = v2.critical_path(dag, durations)
        counts, actions, pending = dict.fromkeys(v2.COUNTERS, 0), [], []
        for task, key in v2.identities(dag):
            name, shape = task["name"], key[0]
            peers = groups[name]
            p = peers[0][1]
            require(len({(p["requested_mhz"], p["admitted"], p["target_mhz"])
                         for _, p in peers}) == 1, "split gang clock policy")
            slack = min(path_slack[name], *(p["handoff_slack_ms"] for _, p in peers))
            self.handoffs[key] = slack
            self.durations[shape] = durations[name]
            pending.append(((shape, p["target_mhz"]), max(p["active_ms"] for _, p in peers)))
            if not p["admitted"] or warmup:
                require(p["target_mhz"] == 0 or p.get("inherited_hold"), "gated phase locked")
                counts["gated"] += 1
                if not warmup:
                    self.states.pop((key, p["requested_mhz"]), None)
                continue
            action = self._decide(task, key, peers, sample["time_s"] * 1000,
                                  slack, path_slack[name] <= 1e-6)
            actions.append(action)
            counts["feedback_evals"] += 1
            counts[action["action"]] += 1
            counts["active_locks"] += bool(p["target_mhz"])
            if p["target_mhz"] != p["requested_mhz"]:
                counts["applied_step_downs" if p["target_mhz"] else "applied_vetoes"] += 1
        for key, ms in pending:
            self.history[key].append(ms)
        sample.update(counts, feedback_actions=actions)
        return counts

    def targets(self, dag, estimates):
        durations, proposals, out = {}, [], {}
        for task, key in v2.identities(dag):
            plan = d.target(self.world, task["args"]["target_sm_mhz"])
            durations[task["name"]] = self.durations.get(key[0], estimates.get(key[0], 0.0))
            state = self.states.get((key, plan))
            if state is None:
                continue
            if state.cooldown_left or state.reentry or state.target == 0:
                out[task["name"]] = 0 if state.reentry or state.cooldown_left else state.target
            elif state.target != plan and d.v4.admit_phase(estimates.get(key[0], 0), self.switch):
                proposals.append((task, state))
        if durations and min(durations.values()) > 0:
            for task, state in proposals:
                slack, _ = v2.critical_path(dag, durations)
                name = task["name"]
                if slack[name] > max(state.budget, 1e-6):
                    out[name] = state.target
                    durations[name] += state.budget
                else:
                    out[name] = 0  # stale placement cannot spend an old budget
        return out


def bridge_boost_sandwiches(phases_by_rank, calibration, switch_ms=15.0, *, enabled=True):
    """Return fresh phase lists. Require an identical inherited rung on the whole VAE gang."""
    out = deepcopy(phases_by_rank)
    if not enabled:
        return out
    candidates, members = defaultdict(dict), {}
    for rank, phases in out.items():
        for i in range(1, len(phases) - 1):
            task, p = phases[i]
            prev_task, prev = phases[i - 1]
            next_task, nxt = phases[i + 1]
            if (task["args"]["task_type"] != "VAE" or p["admitted"] or p["requested_mhz"] != 0
                    or not 0 < p["phase_ms"] < 2 * switch_ms
                    or any(t["args"]["task_type"] != "DIT" for t in (prev_task, next_task))
                    or not prev["target_mhz"] or not nxt["target_mhz"]):
                continue
            mhz = prev["target_mhz"]
            extra = p["phase_ms"] * calibration["VAE"]["alpha"] * (calibration["peak"] / mhz - 1)
            slack = p.get("consumer_handoff_slack_ms", 0.0)
            if math.isfinite(slack) and 0 <= extra <= slack:
                candidates[task["name"]][rank] = (p, mhz, extra)
                members[task["name"]] = set(task["gpus"])
    for name, gang in candidates.items():
        if set(gang) == members[name] and len({mhz for _, mhz, _ in gang.values()}) == 1:
            for p, mhz, extra in gang.values():
                p.update(target_mhz=mhz, inherited_hold=True, fresh_lock=False,
                         bridge_slowdown_ms=extra)
    return out


class BestClockWriter(upstream.worker.ClockWriter):
    """Serialized writes; Boost launch never waits for its reset acknowledgment."""

    def enter(self, target, phase, *, nonblocking_boost=True, baseline=False):
        start = time.perf_counter()
        if baseline:
            require(target == self.applied == self.target == 0 and self.pending is None,
                    "baseline requires a completed external Boost restore")
        else:
            self.submit(target, phase)
            if target or not nonblocking_boost:
                self.wait()
        return dict(cw_wait_ms=(time.perf_counter() - start) * 1000,
                    ack_mhz=self.applied, target_mhz=target)

    def restore(self):
        self.submit(0, "arm_restore")
        return self.wait()


class PreUnlockController:
    """Backward PRE hooks ordered by prior completed same-shape layer timings.

    Only an unlock (upshift) is permitted here. A downshift is always fenced at
    a later phase boundary after the current task and its compute synchronize.
    """

    def __init__(self, lead_ms):
        require(math.isfinite(lead_ms) and lead_ms > 0, "invalid pre-unlock lead")
        self.lead_ms = lead_ms
        self.events = []

    def schedule(self, locked_mhz, next_mhz, remaining_ms):
        if not locked_mhz or next_mhz != 0:
            return None
        choices = [(ms, index) for index, ms in enumerate(remaining_ms)
                   if math.isfinite(ms) and self.lead_ms <= ms <= 2 * self.lead_ms]
        return min(choices)[1] if choices else None

    @contextmanager
    def hooks(self, blocks, remaining_ms, writer, phase, event_factory, *, enabled=True):
        """Record every backward boundary; release all handles even on a failure."""
        index = self.schedule(writer.target, 0, remaining_ms) if enabled else None
        handles, stamps = [], {}
        fired = False

        def hook_at(i):
            def hook(*_):
                nonlocal fired
                event = event_factory()
                event.record()
                stamps[i] = event
                if i == index and not fired:
                    fired = True
                    writer.submit(0, phase + ":pre_unlock")
                    self.events.append(dict(phase=phase, layer=i,
                                            pre_unlock_lead_ms=remaining_ms[i],
                                            ack_mhz=writer.applied))
            return hook

        try:
            for i, block in enumerate(blocks):
                handles.append(block.register_full_backward_pre_hook(hook_at(i)))
            yield stamps
        finally:
            for handle in handles:
                handle.remove()


@dataclass(frozen=True)
class TailParkPlan:
    mhz: int
    park_at_ms: float
    restore_at_ms: float
    predicted_wait_ms: float
    dwell_s: float
    predicted_net_j: float
    switch_pair_j: float
    restore_lead_ms: float


def plan_tail_park(*, family, now_ms, critical_done_ms, compute_done, publish_done, fences_done,
                   idle_w, park_w, switch_pair_j, switch_ms=15.0, restore_lead_ms=40.0,
                   enabled=True):
    """No obligations may survive this point. All times share this rank's origin."""
    require(family in ("h100", "5090"), "unknown tail device")
    require(all(math.isfinite(x) and x >= 0 for x in
                (now_ms, critical_done_ms, idle_w, park_w, switch_pair_j, switch_ms)),
            "invalid tail forecast")
    require(restore_lead_ms >= 40 and math.isfinite(restore_lead_ms), "unsafe restore lead")
    wait = critical_done_ms - now_ms
    dwell = max(0.0, wait - restore_lead_ms - 2 * switch_ms) / 1000
    net = (idle_w - park_w) * dwell - switch_pair_j
    if not (enabled and compute_done and publish_done and fences_done and wait > 300 and net > 0):
        return None
    return TailParkPlan(1650 if family == "5090" else 1350, now_ms,
                        critical_done_ms - restore_lead_ms, wait, dwell, net,
                        switch_pair_j, restore_lead_ms)


class TailParker:
    """An independent timer restores Boost while the main thread waits at Gloo."""

    def __init__(self, writer):
        self.writer, self.timer, self.error = writer, None, None
        self.lock = threading.Lock()

    def start(self, plan, origin):
        with self.lock:
            self.writer.submit(plan.mhz, "tail_park")
            delay = max(0.0, origin + plan.restore_at_ms / 1000 - time.perf_counter())
            def restore():
                with self.lock:
                    try:
                        self.writer.submit(0, "tail_pre_restore")
                    except BaseException as exc:
                        self.error = exc
            self.timer = threading.Timer(delay, restore)
            self.timer.daemon = True
            self.timer.start()

    def close(self):
        if self.timer:
            self.timer.cancel()
            self.timer.join()
        with self.lock:
            self.writer.restore()  # early barrier release also cancels/restores
        if self.error:
            raise RuntimeError("tail pre-restore failed") from self.error


def balanced_schedule(pairs, *, include_native=False):
    """AB BA | BA AB gives ABBA/BAAB, with identical source row for each pair."""
    for index, (row, record) in enumerate(pairs):
        order = (OPEN, BEST) if index % 4 in (0, 3) else (BEST, OPEN)
        extra = ("Native", "L1") if index % 2 == 0 else ("L1", "Native")
        if include_native:
            order = extra + order if index % 2 == 0 else order + extra
        for arm in order:
            source = "native" if arm == "Native" else "cs"
            yield row, arm, record["arms"][source]["tasks"], row["phase"] == "measure" and arm in (OPEN, BEST)


@dataclass
class ArmState:
    estimates: dict = field(default_factory=dict)
    loop: object = None
    handoffs: dict = field(default_factory=dict)
    backward: dict = field(default_factory=dict)
    durations: dict = field(default_factory=dict)


def paired_report(samples):
    """All energy units are kJ/iter, never the sum over the 50-iteration block."""
    require(OPEN in samples and BEST in samples, "missing paired arms")
    ids = list(MEASURED_IDS)
    for arm, rows in samples.items():
        require([r["iter"] for r in rows] == ids and all(r["FLOP_r"] == 1 for r in rows),
                "require exactly measured IDs 10..59 with FLOP_r=1.0000")
        require(all(math.isfinite(r[k]) and r[k] > 0 for r in rows for k in ("time_s", "energy_j")),
                "invalid per-iteration measurement")
    base = {r["iter"]: r for r in samples[OPEN]}
    native = {r["iter"]: r for r in samples.get("Native", [])}
    rows = []
    for arm, records in samples.items():
        for record in records:
            i = record["iter"]
            require(record.get("source_iter") == base[i].get("source_iter"), "unpaired source plan")
            rows.append(dict(arm=arm, iter=i, source_iter=record.get("source_iter"),
                             s_per_iter=record["time_s"], kj_per_iter=record["energy_j"] / 1000,
                             s_saved_vs_base=base[i]["time_s"] - record["time_s"],
                             kj_saved_vs_base=(base[i]["energy_j"] - record["energy_j"]) / 1000,
                             s_saved_vs_native=native[i]["time_s"] - record["time_s"] if native else None,
                             kj_saved_vs_native=(native[i]["energy_j"] - record["energy_j"]) / 1000
                             if native else None, FLOP_r="1.0000"))
    delta_t = [b["time_s"] - a["time_s"] for a, b in zip(samples[OPEN], samples[BEST], strict=True)]
    delta_e = [(b["energy_j"] - a["energy_j"]) / 1000
               for a, b in zip(samples[OPEN], samples[BEST], strict=True)]
    for a, b in zip(samples[OPEN], samples[BEST], strict=True):
        for key in ("cs_plan_sha256", "input_seed"):
            if key in a or key in b:
                require(a.get(key) == b.get(key), f"paired {key} mismatch")
    return dict(per_iteration=rows, paired_summary=dict(
        n_pairs=50, delta_t_s_per_iter=statistics.mean(delta_t),
        delta_e_kj_per_iter=statistics.mean(delta_e),
        kj_saved_per_iter=-statistics.mean(delta_e),
        delta_t_stdev_s=statistics.stdev(delta_t), delta_e_stdev_kj=statistics.stdev(delta_e),
        convention="CS_Best minus L1+L2-Open; negative means improvement",
        warmup_excluded=list(WARMUP_IDS), measured_ids=ids, FLOP_r="1.0000"))


def execute_interleaved(pairs, execute_one, *, include_native=False, states=None):
    """CPU-testable real in-process driver, also used by the device replay below."""
    require([r["iter"] for r, _ in pairs] == list(range(60)), "require 10+50 pinned plans")
    require(all(r["phase"] == ("warmup" if r["iter"] < 10 else "measure") for r, _ in pairs),
            "invalid warmup boundary")
    arms = (OPEN, BEST, "Native", "L1") if include_native else (OPEN, BEST)
    states = states if states is not None else {arm: ArmState() for arm in arms}
    require(set(states) == set(arms) and len({id(s) for s in states.values()}) == len(arms),
            "arm state must be independent")
    samples = {arm: [] for arm in arms}
    for row, arm, tasks, dvfs in balanced_schedule(pairs, include_native=include_native):
        sample = execute_one(row, arm, tasks, dvfs, states[arm])
        require(sample["iter"] == row["iter"] and sample["FLOP_r"] == 1, "work or iteration drift")
        if row["phase"] == "measure":
            samples[arm].append(sample)
    return samples


def private_module(module):
    spec = importlib.util.spec_from_file_location("_best114_" + module.__name__, module.__file__)
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    return copy


def stable_flow(world, model):
    """Private r102/r75 globals, including the immutable W16 Wan contract."""
    flow = private_module(upstream)
    flow.r75 = private_module(upstream.r75)
    flow.d = flow.r75.d = private_module(upstream.d)
    if (world, model) == (16, "wan21_1_3b"):
        r9 = flow.d.r9 = private_module(flow.d.r9)
        original = r9.contract_for
        def contract(name, size, sps):
            if (size, name) != (16, "wan21_1_3b"):
                return original(name, size, sps)
            require(sps == flow.r75.r37.WIDTHS[name] and r9.MODELS[name] == (30, 12, 128),
                    "unexpected W16 Wan contract")
            result = original(name, 8, sps)
            result["ga"]["total_gpus"] = 16
            result["space"]["vae_model"] = "DefaultWan22VAEEncoder"
            return result
        r9.contract_for = contract
    return flow


class ReplayBest(v2.Replay):
    def __init__(self, world, *, config, calibration, include_native=False):
        arms = (OPEN, BEST, "Native", "L1") if include_native else (OPEN, BEST)
        order = lambda pairs: balanced_schedule(pairs, include_native=include_native)
        super().__init__(world, arms=arms, order=order)
        self.config, self.calibration, self.include_native = config, calibration, include_native
        self.states = {arm: ArmState() for arm in arms}
        self.states[BEST].loop = BestClosedLoopL2(world, calibration, config=config)
        self.engine.Telemetry = v2.Offsets
        original_result = self.api.result
        def result(bundle, config, pairs, samples):
            output = original_result(bundle, config, pairs, samples)
            output.update(policy=POLICY, config=asdict(self.config),
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                calibration_sha256=d.r9.digest(self.calibration),
                execution_order=[dict(iter=row["iter"], arm=arm) for row, arm, _, _ in
                                 balanced_schedule(pairs, include_native=self.include_native)],
                **paired_report(samples))
            return output
        self.api.result = result


def _blocks(mod, model):
    return [block for group in mod for block in group] if model == "hunyuan_60l" else list(mod)


def run_phases(phases, deps, writer, compute, synchronize, *, baseline=False,
               nonblocking_boost=True):
    """No downshift until the previous task, publish and ordering fence complete."""
    for task, p in phases:
        deps.before(task)
        audit_start = len(writer.audit)
        p.update(writer.enter(p["target_mhz"], p["phase"], baseline=baseline,
                              nonblocking_boost=nonblocking_boost))
        p["clock_requests"] = len(writer.audit) - audit_start
        p["boost_only"] = p["target_mhz"] == 0 and not p.get("inherited_hold", False)
        if p["target_mhz"]:
            require(p["ack_mhz"] == p["target_mhz"], "downshift not acknowledged")
        start = time.perf_counter()
        compute(task)
        synchronize()
        end = time.perf_counter()
        p.update(active_ms=(end - start) * 1000, start_s=start, end_s=end,
                 ack_end_mhz=writer.applied)
        deps.complete(task)
    deps.drain()


def execute_replay(args, replay, config, pairs, logger, torch, dist, gloo, nv, handle, writer, dev):
    """One model, one rank process, distinct arm state/runtime and pinned inputs.

    This preserves r102's model construction, tensor routing, exact attention
    work, gradient policy, end barrier, rank gather and measured telemetry.
    """
    from arachne_d46_models import build
    from arachne_runtime_broker_r102 import MultiBrokerRuntime

    rank, world = dist.get_rank(), args.world_size
    model = config["arms"]["native"]["space"]["model"]
    geometry = d.r9.MODELS[model]
    heads, dim = geometry[1:]
    groups = upstream._groups(pairs, heads, dev, rank, torch, dist, gloo)
    vae, mod, stock_dit, shape = build(model, world, dev, groups, args.save_on_cpu)
    require(shape == geometry, "builder geometry drift")
    helpers = inspect.getclosurevars(stock_dit).nonlocals
    context, comm = helpers["_sp_ctx"], helpers["_CommStats"]
    generator = torch.Generator(device=dev).manual_seed(2027)
    projection = torch.randn((heads * dim, 48), device=dev, dtype=torch.bfloat16,
                             generator=generator) / math.sqrt(48)
    blocks = _blocks(mod, model)
    cfg, calibration = replay.config, replay.calibration
    with ExitStack() as cleanup:
        if world == 16:
            sys.path.insert(0, str(HERE.parent / "atc48"))
            with upstream._legacy_imports(nv):
                from rtx5090_n16_atc48_exec_ga_dags import _CpuGradAccumulator
            grads = _CpuGradAccumulator(mod.parameters(), use_hooks=True)
            cleanup.callback(grads.close)
            reset, flush = grads.reset, grads.flush
        else:
            grads = d.v4._MicroGradBuffer(mod.parameters(), torch)
            reset, flush = grads.begin_iter, grads.flush_micro_grads
        runtimes = {}
        for arm in replay.api.ARMS:
            options = dict(args.transport)
            options["max_inflight"] = 2 if arm == BEST and cfg.concurrent_prefetch else 1
            runtimes[arm] = MultiBrokerRuntime(dev, groups=groups, **options)
            cleanup.callback(runtimes[arm].close)
        # Initial reset is session setup, outside every arm and its audit range.
        writer.submit(0, "session_setup")
        writer.wait()

        def execute_one(row, arm, tasks, dvfs, state):
            enhanced, baseline = arm == BEST, arm in ("Native", "L1")
            logger.set_context(cell=config["stage"], arm=arm, iter=row["iter"])
            # Regenerate identical CS tensors independent of predecessor/order.
            torch.manual_seed(2027 + row["iter"])
            dag = d.v4._Dag(tasks, world)
            all_phases = {r: d.phases(dag, r, world, dvfs, state.estimates, args.switch_ms)
                          for r in range(world)}
            keys = {t["name"]: key for t, key in v2.identities(dag)}
            if enhanced and dvfs:
                for r, items in all_phases.items():
                    if cfg.closed_loop_v3:
                        state.loop.apply(dag, r, items, state.estimates)
                    for t, p in items:
                        p["consumer_handoff_slack_ms"] = state.handoffs.get(keys[t["name"]], 0.0)
                all_phases = bridge_boost_sandwiches(all_phases, calibration,
                    args.switch_ms, enabled=cfg.bridge_boost_sandwiches)
            phases = all_phases[rank]
            runtime = runtimes[arm]
            runtime.begin_iteration(dag.ordered)
            deps = upstream._Dependencies(dag, phases, runtime, groups, torch, dist, gloo)
            work, backward_pending = 0.0, {}
            comm.reset()
            audit_start = len(writer.audit)
            require(writer.applied == writer.target == 0 and writer.pending is None,
                    "arm inherited a predecessor clock")
            torch.cuda.synchronize(dev)
            dist.barrier(group=gloo)
            meter = v2.Offsets(nv, handle)
            unlock = PreUnlockController(cfg.pre_unlock_lead_ms)
            phase_index = {t["name"]: i for i, (t, _) in enumerate(phases)}

            def compute(task):
                nonlocal work
                if task["args"]["task_type"] == "VAE":
                    b, frames, h, w = upstream._layout(task)
                    with torch.no_grad():
                        x = torch.randn((b, 12, math.ceil(frames / len(task["gpus"])), h // 8, w // 8),
                                        dtype=torch.bfloat16, device=dev) * .02
                        deps.shard = vae(x)
                    return
                tokens = upstream.latent_tokens(deps.latents, task, rank, projection)
                i, shape_key = phase_index[task["name"]], d.v4._phase_key(task)
                p = phases[i][1]
                next_mhz = phases[i + 1][1]["target_mhz"] if i + 1 < len(phases) else 0
                prior = state.backward.get((shape_key, p["target_mhz"]))
                if prior is None:
                    prior = state.backward.get((shape_key, 0), [])
                    ratio = 1 + calibration["DIT"]["alpha"] * (
                        calibration["peak"] / (p["target_mhz"] or calibration["peak"]) - 1)
                    prior = [ms * ratio for ms in prior]
                if enhanced and cfg.pre_unlock:
                    with unlock.hooks(blocks, prior, writer, task["name"],
                            lambda: torch.cuda.Event(enable_timing=True),
                            enabled=dvfs and cfg.pre_unlock and next_mhz == 0) as stamps:
                        upstream._dit(model, mod, tokens, context(task["gpus"], heads, rank), args.save_on_cpu)
                        flush()
                        finish = torch.cuda.Event(enable_timing=True)
                        finish.record()
                    backward_pending[task["name"]] = (shape_key, p["target_mhz"], stamps, finish)
                else:
                    upstream._dit(model, mod, tokens, context(task["gpus"], heads, rank), args.save_on_cpu)
                    flush()
                work += d.v4._rank_flops(task, *shape)

            def sync():
                torch.cuda.current_stream(dev).synchronize()
                meter.sample()

            parker, park_plan = TailParker(writer), None
            try:
                with meter.measure():
                    reset()
                    mod.zero_grad(set_to_none=True)
                    run_phases(phases, deps, writer, compute, sync, baseline=baseline,
                               nonblocking_boost=enhanced and cfg.nonblocking_boost)
                    mod.zero_grad(set_to_none=True)
                    transport = runtime.end_iteration()  # includes broker/publish/H2D drain
                    transport["vae_gather_ms"] = deps.gather_ms
                    now_ms = (time.perf_counter() - meter.origin) * 1000
                    predicted = {t["name"]: state.durations.get(d.v4._phase_key(t), 0.0)
                                 for t in dag.ordered}
                    # Unknown work grants no idle credit. Power is explicitly a
                    # prediction from the calibrated r108 power fit, not a new
                    # GPU measurement or the quoted 16x5090 ROI observation.
                    if enhanced and dvfs and cfg.tail_park and predicted and min(predicted.values()) > 0:
                        critical_ms = predicted_wall(dag, predicted)
                        minimum = 1350 if world == 8 else 1650
                        idle_w = calibration["idle_w"]
                        park_w = args.park_w if args.park_w is not None else idle_w * max(
                            .35, (minimum / calibration["peak"]) ** calibration["DIT"]["gamma"])
                        park_plan = plan_tail_park(family=args.device_family, now_ms=now_ms,
                            critical_done_ms=critical_ms, compute_done=True, publish_done=True,
                            fences_done=True, idle_w=idle_w, park_w=park_w,
                            switch_pair_j=2 * args.switch_ms * calibration["board_w"] / 1000,
                            switch_ms=args.switch_ms, restore_lead_ms=cfg.restore_lead_ms)
                        if park_plan:
                            parker.start(park_plan, meter.origin)
                    dist.barrier(group=gloo)
                    if not baseline:
                        parker.close()
                    writer.wait()  # errors/remaining Boost ack included in time/energy
            finally:
                if not baseline:
                    parker.close()
            rows = [p for _, p in phases]
            transitions = deepcopy(writer.audit[audit_start:])
            if baseline:
                require(not transitions and not any(p["target_mhz"] for p in rows),
                        "Native/L1 must perform zero clock writes")
            for name, (shape_key, mhz, stamps, finish) in backward_pending.items():
                if len(stamps) == len(blocks):
                    state.backward[(shape_key, mhz)] = [stamps[i].elapsed_time(finish) for i in range(len(blocks))]
                phases[phase_index[name]][1]["pre_unlock_lead_ms"] = next(
                    (event["pre_unlock_lead_ms"] for event in unlock.events if event["phase"] == name), None)
            active = sum(p["active_ms"] for p in rows) / 1000
            comm_s = (comm.a2a_ms + comm.ring_ms) / 1000
            record = dict(rank=rank, local_rank=dev.index, attn_flops=work, transport=transport,
                t_comm_s=comm_s, t_comp_s=max(0, active - comm_s), t_wait_s=max(0, meter.duration - active),
                phases=rows, transitions=transitions, setup_wait_ms=0.0,
                low_clock_calibration_rows=0, clock_writes=len(transitions),
                pre_unlock=unlock.events, tail_park=asdict(park_plan) if park_plan else None,
                tail_power_source="explicit_park_w" if args.park_w is not None else "r108_calibrated_fit_prediction",
                **meter.summary(rows))
            gathered = [None] * world
            dist.all_gather_object(gathered, record, group=gloo)
            sample = replay.api.observation(row, gathered, world)
            sample["code_path"] = "arachne_best_r114.execute_replay"
            sample["input_seed"] = 2027 + row["iter"]
            sample["cs_plan_sha256"] = d.r9.digest(tasks) if arm != "Native" else None
            sample["clock_accounting"] = dict(
                inherited_hold_phases=sum(bool(p.get("inherited_hold")) for r in gathered for p in r["phases"]),
                boost_phases=sum(p["boost_only"] for r in gathered for p in r["phases"]),
                fresh_lock_requests=sum(p["clock_requests"] for r in gathered for p in r["phases"]
                                        if p["target_mhz"] and not p.get("inherited_hold")),
                low_clock_calibration_rows=0,
                clock_writes=sum(bool(t.get("ack")) for r in gathered for t in r["transitions"]))
            if enhanced and cfg.closed_loop_v3:
                state.loop.observe(dag, sample, warmup=row["phase"] == "warmup")
                state.handoffs.update(state.loop.handoffs)
            else:
                v2.handoff_slack(dag, gathered)
            for t, key in v2.identities(dag):
                peers = [p for r in gathered for p in r["phases"] if p["phase"] == t["name"]]
                state.durations[key[0]] = max(p["active_ms"] + p["cw_wait_ms"] for p in peers)
                if row["phase"] == "warmup":
                    state.estimates[key[0]] = min(state.estimates.get(key[0], math.inf),
                                                 max(p["active_ms"] for p in peers))
                state.handoffs[key] = min(p["handoff_slack_ms"] for p in peers)
            if rank == 0:
                logger.record(cell=config["stage"], arm=arm, iter=row["iter"],
                              **upstream.r75.observed_metrics(sample))
            return sample

        return execute_interleaved(pairs, execute_one, include_native=replay.include_native,
                                   states=replay.states)


def predicted_wall(dag, durations):
    ends, last = {}, {}
    for task in dag.ordered:
        name = task["name"]
        parents = set(dag.parents[name]) | {last[r] for r in task["gpus"] if r in last}
        ends[name] = max((ends[p] for p in parents), default=0) + durations[name]
        last.update(dict.fromkeys(task["gpus"], name))
    return max(ends.values(), default=0)


def worker_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--world-size", type=int, choices=(8, 16), required=True)
    parser.add_argument("--device-family", choices=("h100", "5090"), required=True)
    parser.add_argument("--sha256")
    parser.add_argument("--profile", choices=("best", "open"), default="best")
    parser.add_argument("--same-process-pair", action="store_true")
    parser.add_argument("--include-native", action="store_true")
    parser.add_argument("--save-on-cpu", action="store_true")
    parser.add_argument("--switch-ms", type=float, default=15.0)
    parser.add_argument("--park-w", type=float)
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--meas-iters", type=int, default=50)
    parser.add_argument("--stage-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--out-dir", type=Path)
    for name in FLAG_NAMES:
        parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=None)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", "--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true", help="explicit provisioned torchrun only")
    return parser


def prepare(args):
    require((args.warmup_iters, args.meas_iters) == (10, 50) and args.switch_ms == 15,
            "require calibrated 15ms switch and 10+50 iterations")
    require((args.world_size, args.device_family) in ((8, "h100"), (16, "5090")), "wrong site")
    require(args.park_w is None or math.isfinite(args.park_w) and args.park_w >= 0,
            "park watts must be a finite nonnegative calibrated value")
    raw = args.plans.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(not args.sha256 or args.sha256 == digest, "plan digest mismatch")
    bundle = json.loads(raw)
    require(bundle.get("status") == "READY", "require a READY sealed plan bundle")
    model, stage = bundle["stage"]["stage"].split("__")
    expected_offload = args.world_size == 16 and (model == "hunyuan_60l" or
                          (model == "cogvideox_5b" and stage == "Stage3_1080p_F57"))
    require(args.save_on_cpu == expected_offload, "activation offload mismatch")
    flow = stable_flow(args.world_size, model)
    require(flow.r75.check_fingerprint() == upstream.PIN, "upstream fingerprint drift")
    config, pairs = flow.d.preflight(bundle, args.world_size)
    heads = d.r9.MODELS[model][1]
    for _, record in pairs:
        for arm in record["arms"].values():
            for task in arm["tasks"]:
                upstream.assert_pure_ulysses(heads, len(task["gpus"]))
    cfg = BestConfig.profile(args.device_family, args.profile, **{
        name: getattr(args, name) for name in FLAG_NAMES if getattr(args, name) is not None})
    calibration = v2.profile(args.world_size, config["stage"])
    replay = ReplayBest(args.world_size, config=cfg, calibration=calibration,
                        include_native=args.include_native)
    proof = replay.dry_run(config, pairs)
    args.transport = dict(multi_broker=True, parallel_h2d=True, prefetch=True, lookahead=2,
        max_inflight=2 if cfg.concurrent_prefetch else 1, timeout=120., prefetch_timeout=120.,
        min_parallel_bytes=4 << 20, pool_bytes=16 << 30, pool_enabled=True)
    args.closed_loop_l2, args.allow_ring_fallback = False, False
    proof.update(check="PASS", policy=POLICY, config=asdict(cfg), plans_sha256=digest,
                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 calibration_sha256=d.r9.digest(calibration),
                 fingerprint=upstream.PIN, device_family=args.device_family,
                 save_on_cpu=args.save_on_cpu, transport=args.transport, transport_calls=0,
                 warmup_ids=list(WARMUP_IDS), measured_ids=list(MEASURED_IDS),
                 baseline=dict(low_clock_calibration_rows=0, nonzero_locks=0, clock_writes=0),
                 same_process_pair=True, rotation="ABBA/BAAB", allow_ring_fallback=False)
    require(proof["FLOP_r"] == "1.0000", "work ratio drift")
    return flow, bundle, config, pairs, replay, proof


def build_package(args, flow, proof):
    """Self-contained immutable dependency closure; no r111 files are staged."""
    files, _, _, digest = flow.r75.package(args.plans, args.world_size,
        save_on_cpu=args.save_on_cpu)
    require(digest == proof["plans_sha256"], "plan changed during staging")
    prefix = upstream.r75.PREFIX
    for path in (Path(__file__), Path(v2.__file__), v2.PROFILES,
                 HERE / "arachne_runtime_broker_r102.py", Path(upstream.__file__)):
        files[prefix + path.parent.name + "/" + path.name] = path.read_bytes()
    argv = [prefix + "common/" + Path(__file__).name, "--plans", "bundle.json",
            "--world-size", str(args.world_size), "--device-family", args.device_family,
            "--sha256", digest, "--same-process-pair", "--profile", args.profile,
            "--execute", "--out", RESULT]
    if args.include_native:
        argv.append("--include-native")
    if args.save_on_cpu:
        argv.append("--save-on-cpu")
    if args.park_w is not None:
        argv.extend(("--park-w", str(args.park_w)))
    replay_config = BestConfig(**proof["config"])
    for name in FLAG_NAMES:
        flag = name.replace("_", "-")
        argv.append("--" + ("" if getattr(replay_config, name) else "no-") + flag)
    files["argv.json"] = (json.dumps(argv) + "\n").encode()
    files.pop("SHA256SUMS", None)
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(raw).hexdigest()}  {name}\n"
                                  for name, raw in sorted(files.items())).encode()
    require(not any("r111" in name for name in files), "mutable dependency in package")
    return files, argv


def stage_package(directory, files):
    """Create both the extracted worker and its transport tarball in a fresh directory."""
    directory = Path(directory)
    upstream.r75.stage(directory, files)
    with tarfile.open(directory / "worker_best_r114.tar.gz", "w:gz") as archive:
        for name, raw in sorted(files.items()):
            require(not Path(name).is_absolute() and ".." not in Path(name).parts, "unsafe package path")
            item = tarfile.TarInfo(name)
            item.size, item.mtime, item.mode = len(raw), 0, 0o644
            archive.addfile(item, io.BytesIO(raw))


def main(argv=None):
    args = worker_parser().parse_args(argv)
    flow, bundle, config, pairs, replay, proof = prepare(args)
    if args.execute:
        args.out = args.out or (args.out_dir / RESULT if args.out_dir else None)
        require(args.out and not args.out.exists(), "provide fresh --out or --out-dir")
        # Bind private globals only. Other jobs' imported modules are untouched.
        flow.worker = SimpleNamespace(ClockWriter=BestClockWriter,
                                      clock_device=upstream.worker.clock_device)
        flow._replay = execute_replay
        with upstream.IterProgressLogger(args.out.parent / "iter_progress_best_r114.jsonl",
                rank=int(__import__("os").environ["RANK"]), suite="arachne_best_r114",
                world_size=args.world_size, warmup_iters=10, measured_iters=50) as logger:
            flow._execute(args, bundle, config, pairs, replay, proof, logger)
        if int(__import__("os").environ["RANK"]) == 0:
            report = json.loads(args.out.read_bytes())
            for row in report["per_iteration"]:
                print(json.dumps(row, allow_nan=False))
            print(json.dumps(report["paired_summary"], allow_nan=False))
        return 0
    if args.stage_dir:
        require(args.stage_dir.resolve().is_relative_to(Path(tempfile.gettempdir()).resolve()),
                "CPU --check staging must stay inside the system temporary directory")
        files, _ = build_package(args, flow, proof)
        stage_package(args.stage_dir, files)
    print(json.dumps(dict(proof, staged=bool(args.stage_dir)), allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CPU policy extension points for r114. All energy and latency forecasts are [C]."""
from dataclasses import dataclass
import math
from copy import deepcopy
from collections import defaultdict

import arachne_best_r114 as base

require = base.require
FLAG_NAMES = base.FLAG_NAMES + ("adaptive_pre_unlock", "extended_bridge", "closed_loop_v4", "settle_gate")


@dataclass(frozen=True)
class BestConfigR119(base.BestConfig):
    adaptive_pre_unlock: bool = True
    extended_bridge: bool = True
    closed_loop_v4: bool = True
    settle_gate: bool = True
    pre_unlock_lead_ms: float = 45.
    restore_lead_ms: float = 60.
    min_lock_phase_ms: float = 500.
    tail_park_min_ms: float = 300.
    settle_ms: float = 15.

    def __post_init__(self):
        super().__post_init__()
        require(all(math.isfinite(x) and x > 0 for x in
                    (self.min_lock_phase_ms, self.tail_park_min_ms, self.settle_ms)), "invalid timing")
        require(self.overshoot_ratio == 1.005 and self.severe_wait_ms == 60, "invalid rollback guard")

    @classmethod
    def profile(cls, family, name="best", **overrides):
        require(family in ("5090", "h100") and name in ("open", "best"), "unknown profile")
        values = {} if family == "h100" else dict(pre_unlock_lead_ms=8., restore_lead_ms=40.,
                                                 min_lock_phase_ms=250.)
        if name == "open":
            values.update(dict.fromkeys(FLAG_NAMES, False))
        return cls(**(values | overrides))



class PreUnlockControllerR119(base.PreUnlockController):
    def __init__(self, family=None, config=None, *, lead_ms=None):
        # r114 accepted a single positional lead. New callers can specify
        # the family explicitly to disambiguate overlapping latency ranges.
        if isinstance(family, (int, float)):
            require(lead_ms is None, "duplicate unlock lead")
            lead_ms, family = family, None
        if family is None:
            family = "5090" if lead_ms is not None and lead_ms < 20 else "h100"
        require(family in ("h100", "5090"), "unknown family")
        cfg = config or BestConfigR119.profile(family)
        super().__init__(cfg.pre_unlock_lead_ms if lead_ms is None else lead_ms)
        self.bounds = (20., 80.) if family == "h100" else (6., 25.)
        self.enabled = cfg.pre_unlock
        self.adaptive = cfg.adaptive_pre_unlock
        if self.adaptive:
            self.lead_ms = min(self.bounds[1], max(self.bounds[0], self.lead_ms))

    def observe(self, latency_ms, alpha=.25):
        require(math.isfinite(latency_ms) and latency_ms >= 0 and 0 < alpha <= 1, "invalid latency")
        if self.enabled and self.adaptive:
            low, high = self.bounds
            self.lead_ms = min(high, max(low, self.lead_ms + alpha * (latency_ms - self.lead_ms)))
        return self.lead_ms

    def schedule(self, locked_mhz, next_mhz, remaining_ms):
        if not self.adaptive and self.enabled:
            return super().schedule(locked_mhz, next_mhz, remaining_ms)
        if not self.enabled or not locked_mhz or next_mhz != 0:
            return None
        choices = [(ms, i) for i, ms in enumerate(remaining_ms)
                   if self.lead_ms <= ms <= 2.5 * self.lead_ms]
        return min(choices)[1] if choices else None


def bridge_boost_sandwiches_r119(phases_by_rank, calibration, switch_ms=15., *, enabled=True,
                                  config=None):
    """Inherit the preceding lock unanimously. The next lock may use another rung."""
    if config is not None:
        enabled = enabled and config.bridge_boost_sandwiches
        if not getattr(config, "extended_bridge", False):
            return base.bridge_boost_sandwiches(phases_by_rank, calibration, switch_ms, enabled=enabled)
    out = deepcopy(phases_by_rank)
    if not enabled:
        return out

    candidates = defaultdict(dict)  # phase name -> rank -> candidate
    for rank, phases in out.items():
        for (_, prev), (task, p), (_, nxt) in zip(phases, phases[1:], phases[2:]):
            mhz = prev["target_mhz"]
            ms = p.get("active_ms", p.get("phase_ms"))
            if (not mhz or not nxt["target_mhz"] or p["target_mhz"] or p.get("admitted")
                    or p.get("requested_mhz", 0) or not 0 < ms < 50):
                continue
            alpha = calibration[task["args"]["task_type"]]["alpha"]
            extra = ms * alpha * (calibration["peak"] / mhz - 1)
            slack = p.get("consumer_handoff_slack_ms", p.get("slack_ms", 0.))
            if math.isfinite(slack) and 0 <= extra <= slack:
                candidates[task["name"]][rank] = (p, mhz, extra, set(task["gpus"]))
    for gang in candidates.values():
        if all(members == set(gang) for _, _, _, members in gang.values()) and len(
                {mhz for _, mhz, _, _ in gang.values()}) == 1:
            for p, mhz, extra, _ in gang.values():
                p.update(target_mhz=mhz, inherited_hold=True, fresh_lock=False, bridge_slowdown_ms=extra)
    return out


def effective_avg_mhz(f_start, f_target, phase_ms, settle_ms):
    """Integral of a clipped linear ramp divided by phase length."""
    require(all(math.isfinite(x) and x > 0 for x in (f_start, f_target, phase_ms))
            and math.isfinite(settle_ms) and settle_ms >= 0, "invalid ramp")
    if not settle_ms:
        return f_target
    fraction = (phase_ms / (2 * settle_ms) if phase_ms < settle_ms
                else 1 - settle_ms / (2 * phase_ms))
    return f_start + (f_target - f_start) * fraction


def admit_lock(config, phase_ms, f_start, f_target, net_j, *, inherited_hold=False):
    """net_j(effective_mhz) includes transition costs. Holds issue no new lock."""
    if inherited_hold or not config.settle_gate:
        return True
    return phase_ms >= config.min_lock_phase_ms and net_j(
        effective_avg_mhz(f_start, f_target, phase_ms, config.settle_ms)) < 0


class BestClosedLoopL2R119(base.BestClosedLoopL2):
    """Reuse r114's rollback, dwell, reentry and next-placement checks."""
    def __init__(self, world, calibration, switch_ms=15., config=None):
        super().__init__(world, calibration, switch_ms,
                         config or BestConfigR119.profile({8: "h100", 16: "5090"}[world]))

    def _decide(self, task, key, peers, wall, slack, critical):
        if not self.config.closed_loop_v3:
            current = peers[0][1]["target_mhz"]
            return dict(phase=task["name"], action="holds", reason="disabled", next_mhz=current)
        current, plan = (peers[0][1][k] for k in ("target_mhz", "requested_mhz"))
        state = self.states.get((key, plan))
        streak = state.safe if state and state.executed == current else 0
        info = super()._decide(task, key, peers, wall, slack, critical)
        if not self.config.closed_loop_v4 or "candidate_mhz" not in info:
            return info

        # Only a forecast reached this point. r108 reports uncovered budget
        # (including uncertainty), so check the active slowdown as well.
        state = self.states[key, plan]
        room = min(slack, info["ema_ms"])
        guard = max(2 * self.switch, .02 * wall)
        stretch = max(info["wall_stretch_ms"], info["predicted_stretch_ms"])
        info["placement_budget_ms"] = stretch + guard
        state.safe = 0
        info.update(next_mhz=current, action="holds")
        if stretch > room - guard or not info["net_j"] < 0:
            # Undo any tentative v3 acceptance, including its slack reset.
            state.target, state.slack = current, info["ema_ms"]
            info["reason"] = "energy" if info["net_j"] >= 0 else "reserve"
        elif not streak:
            state.safe = 1
            info["reason"] = "first_safe"
        else:
            state.target, state.budget = info["candidate_mhz"], stretch + guard
            state.slack = None
            info.update(action="step_downs", next_mhz=state.target, reason="step_down")
        return info

    def apply(self, dag, rank, phases, estimates):
        if self.config.closed_loop_v3:
            super().apply(dag, rank, phases, estimates)
        for task, p in phases:
            if not p["target_mhz"] or p.get("inherited_hold"):
                continue
            ms = p["phase_ms"]
            if not admit_lock(self.config, ms, self.model["peak"], p["target_mhz"],
                              lambda f: self.lock_net_j(task, ms, f)):
                p.update(target_mhz=0, admitted=False, settle_filtered=True)

    def lock_net_j(self, task, ms, effective):
        fit = self.model[task["args"]["task_type"]]
        ratio = effective / self.model["peak"]
        energy = (1 + fit["alpha"] * (1 / ratio - 1)) * max(.35, ratio ** fit["gamma"])
        return self.model["board_w"] * (ms * (energy - 1) + 2 * self.switch) / 1000


def plan_tail_park_r119(*, family, config=None, **kwargs):
    require(family in ("5090", "h100"), "unknown family")
    cfg = config or BestConfigR119.profile(family)
    wait = kwargs["critical_done_ms"] - kwargs["now_ms"]
    lead = kwargs.get("restore_lead_ms", cfg.restore_lead_ms)
    switch = kwargs.get("switch_ms", 15.)
    require(math.isfinite(lead) and lead >= 40 and all(math.isfinite(kwargs[k]) and kwargs[k] >= 0
            for k in ("critical_done_ms", "now_ms", "idle_w", "park_w", "switch_pair_j"))
            and math.isfinite(switch) and switch >= 0, "invalid tail inputs")
    dwell = max(0., wait - lead - 2 * switch) / 1000
    net = (kwargs["idle_w"] - kwargs["park_w"]) * dwell - kwargs["switch_pair_j"]
    if (cfg.tail_park and kwargs.get("enabled", True) and kwargs["compute_done"]
            and kwargs["publish_done"] and kwargs["fences_done"] and wait >= cfg.tail_park_min_ms
            and net > 0):
        return base.TailParkPlan({"5090": 1650, "h100": 1350}[family], kwargs["now_ms"],
                                 kwargs["critical_done_ms"] - lead, wait, dwell, net,
                                 kwargs["switch_pair_j"], lead)
    return None


BestConfig = BestConfigR119

BestClosedLoopL2 = BestClosedLoopL2R119
PreUnlockController = PreUnlockControllerR119
bridge_boost_sandwiches = bridge_boost_sandwiches_r119
plan_tail_park = plan_tail_park_r119

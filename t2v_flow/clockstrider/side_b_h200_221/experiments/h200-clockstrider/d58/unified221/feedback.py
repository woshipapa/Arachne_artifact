"""Causal per-phase control. A window may only teach its own subsequent windows."""

from dataclasses import asdict
from math import fsum

from policy58 import schedule
from unified221 import clockstrider_unified_r123 as core
from unified221.arachne_best_r122_portable import (
    ArachneUnifiedConfig,
    ArachneUnifiedPolicy,
)
from unified221.decision import allowed, key, placement, quantities
from unified221.physics import predict
from unified221.registry import DEVICE


def proposal(p, f, observed_ms, comm_share):
    """Adjust the existing response to a measured Boost duration and SM share."""
    if observed_ms is None:
        return predict(p, f)
    return predict(
        dict(
            p,
            ms=observed_ms,
            j=observed_ms * p["sp"] * p["boost_w"] / 1000,
            comm_ms=observed_ms * comm_share,
        ),
        f,
    )


def counters():
    return dict(
        feedback_evals=0,
        step_downs=0,
        rollbacks=0,
        vetoes=0,
        rollbacks_or_vetoes=0,
        holds=0,
        rewrites=0,
        boost_updates=0,
        phase_vetoes=0,
        placement_vetoes=0,
    )


def phase_rows(tasks, rows):
    phases = [[] for _ in tasks]
    for r in rows:
        for q in r["phases"]:
            phases[q["i"]].append((r, q))
    assert all(
        [r["rank"] for r, p in lane] == t["gpus"]
        for t, lane in zip(tasks, phases, strict=True)
    )
    return phases


class Feedback:
    @classmethod
    def for_plan(cls, plan):
        from dataclasses import replace
        from unified221.edge import trial_timing

        controller = cls(plan["world"], plan["provenance"]["idle_w"])
        timing = trial_timing(plan)
        if timing:
            controller.policy.dev = replace(
                controller.policy.dev, restore_lead_ms=timing["restore_lead_ms"]
            )
            controller.min_park = timing["min_lock_phase_ms"]
        return controller

    def __init__(self, world, idle_w):
        self.min_park = 0.0
        self.world = world
        self.idle = idle_w
        self.policy = ArachneUnifiedPolicy(
            ArachneUnifiedConfig.default_for("h200", world)
        )
        self.loop = core.PhaseAttributedClosedLoop(
            overshoot_ratio=1.005, ema_alpha=2 / 3, cooldown_steps=2
        )
        self.policy.closed_loop = self.loop
        self.history = {}
        self.unsafe = {}
        self.observed = {}
        self.last = None

    def estimate(self, t):
        pk = key(t)
        stat = self.loop._stats.get(pk)
        if stat is None:
            return None
        return stat.boost_ms_ema, 1.0 - stat.sigma_ema

    def lower(self, t):
        p = t["phys"]
        observed = self.estimate(t)
        known = observed[0] if observed is not None else p.get("anchor_ms", 0.0)
        return max(0.0, known * (1 - min(p["reserve"], 1.0)))

    def choose(self, tasks, static, index, *, balanced=False):
        if index < 10 or self.last is not None and index != self.last + 1:
            raise ValueError("control must see measured inputs in order")
        targets = list(static)
        counts = counters()
        log = []
        baseline = [t["phys"]["ms"] for t in tasks]
        estimates = [self.estimate(t) for t in tasks]
        service = [
            estimate[0] if estimate is not None else d
            for d, estimate in zip(baseline, estimates, strict=True)
        ]
        horizon, slack = schedule(tasks, service)
        seen = set()
        for i, t in enumerate(tasks):
            p = t["phys"]
            f = static[i]
            pk = key(t)
            if not p["curve"] or p["ms"] < DEVICE.min_settle_ms or balanced:
                assert not f
                continue
            counts["feedback_evals"] += 1
            action = "hold"
            prev = self.history.get(pk)
            guard = self.unsafe.get((pk, placement(t)), -1)
            estimate = estimates[i]
            measured = p
            if estimate:
                ms, share = estimate
                measured = dict(
                    p, ms=ms, j=ms * p["boost_w"] * p["sp"] / 1000, comm_ms=ms * share
                )
            effective = self.observed.get(pk, p["delivered"])
            measured = dict(measured, delivered=min(p["delivered"], effective))
            prior_ratio = None if prev is None else prev["slack"]
            causes = []
            if guard >= index:
                causes.append("placement")
            if slack[i] <= max(2 * DEVICE.switch_ms, 0.01 * horizon):
                causes.append("critical")
            if prev and (prev["latest"] < 0.01 or prior_ratio < 0.01):
                causes.append("low_slack")
            if f and self.loop.is_in_cooldown(key(t, f)):
                causes.append("phase")
            permitted = allowed(measured, self.world, self.idle, slack[i])
            if f and f not in {x["mhz"] for x in permitted}:
                causes.append("net_or_deadline")
            if causes:
                targets[i] = 0
                if "placement" in causes:
                    counts["placement_vetoes"] += 1
                action = "rollback" if f else "veto"
            elif (
                prev and prev["n"] >= 2 and prior_ratio > 0.03 and prev["latest"] > 0.03
            ):
                # A single rung, including the move from Boost. Never skip a
                # drooped/unsafe intermediate step to reach a lower clock.
                ladder = [0] + [
                    z["mhz"]
                    for z in measured["curve"]
                    if z["mhz"] < measured["delivered"]
                ]
                k = ladder.index(f) + 1
                lower = ladder[k] if k < len(ladder) else None
                if lower is not None and self.loop.is_in_cooldown(key(t, lower)):
                    action = "veto"
                    causes.append("cooldown")
                elif lower is not None and lower in {x["mhz"] for x in permitted}:
                    old_ms, old_j = predict(measured, f)
                    new_ms, new_j = predict(measured, lower)
                    net = (new_j - old_j) + (self.world - p["sp"]) * self.idle * max(
                        0.0, new_ms - old_ms
                    ) / 1000
                    trial = list(targets)
                    trial[i] = lower
                    before, _ = quantities(tasks, targets, self.world, self.idle)
                    after, _ = quantities(tasks, trial, self.world, self.idle)
                    protected, _ = quantities(tasks, trial, self.world, self.idle, True)
                    # Also replay new measured durations with all simultaneous
                    # commands. An earlier descent may have consumed this slack.
                    projected = []
                    for g, h, est in zip(tasks, trial, estimates, strict=True):
                        pp = g["phys"]
                        d = predict(pp, h)[0] if not est else proposal(pp, h, *est)[0]
                        projected.append(
                            d + (2 * DEVICE.switch_ms + pp["reserve"] * d if h else 0)
                        )
                    observed_deadline = schedule(tasks, service)[0]
                    if (
                        net < 0
                        and after["E_j"] < before["E_j"]
                        and protected["T_ms"] <= schedule(tasks, baseline)[0] + 1e-7
                        and schedule(tasks, projected)[0] <= observed_deadline + 1e-7
                    ):
                        targets = trial
                        action = "step_down"
                    else:
                        causes.append("board_veto")
                        action = "veto"
            counts[
                dict(
                    hold="holds",
                    rollback="rollbacks",
                    veto="vetoes",
                    step_down="step_downs",
                )[action]
            ] += 1
            counts["rewrites"] += int(targets[i] != f)
            log.append(
                dict(
                    i=i,
                    physics=asdict(pk),
                    placement=placement(t),
                    history=prev,
                    static=f,
                    mhz=targets[i],
                    action=action,
                    causes=causes,
                    slack_ms=slack[i],
                    prior_boost=estimate,
                    delivered=effective,
                )
            )
            seen.update(key(t, option["mhz"]) for option in p["curve"])
        counts["rollbacks_or_vetoes"] = counts["rollbacks"] + counts["vetoes"]
        assert (
            counts["feedback_evals"]
            == counts["holds"] + counts["step_downs"] + counts["rollbacks_or_vetoes"]
        )
        # Age an actual denied opportunity once. The upstream counter otherwise
        # never ages if the affected phase is vetoed and always runs at Boost.
        for k in seen:
            if self.loop.is_in_cooldown(k):
                self.loop._stats[k].cooldown_steps -= 1
        return targets, counts, log

    def observe(self, tasks, targets, rows, index, counts):
        lanes = phase_rows(tasks, rows)
        durations = [
            max(p["end"] - p["start"] for r, p in lane) / 1e6 for lane in lanes
        ]
        wall, slacks = schedule(tasks, durations)
        recorded = []
        observations = {}
        # Freeze pre-window forecasts. Two clips with the same physics key
        # in this window cannot teach or veto each other.
        estimates = [self.estimate(t) for t in tasks]
        for i, (lane, t, f, ms, slack, est) in enumerate(
            zip(lanes, tasks, targets, durations, slacks, estimates, strict=True)
        ):
            p = t["phys"]
            local_slack = min((r["b"] - x["end"]) / 1e6 for r, x in lane)
            margin = max(0.0, min(slack, local_slack)) / wall
            pk = key(t)
            observations[pk] = min(observations.get(pk, 1.0), margin)
            if any(x.get("bridge_action") for r, x in lane):
                recorded.append(dict(i=i, action="mixed_bridge_skip"))
                continue
            comm = min(ms, max(x.get("a2a_ms", 0.0) for r, x in lane))
            pred = predict(p, f)[0] if est is None else proposal(p, f, *est)[0]
            problem = any(r.get("clock_anomalies") for r, x in lane)
            result = self.loop.observe_phase(
                physics_key=key(t, f),
                placement_key=placement(t),
                phase_ms=ms,
                predicted_ms=pred,
                sm_ms=ms - comm,
                comm_ms=comm,
            )
            if f == 0:
                counts["boost_updates"] += 1
                clocks = [x["mean_sm_mhz"] for r, x in lane if x.get("mean_sm_mhz")]
                if clocks:
                    self.observed[pk] = fsum(clocks) / len(clocks)
            if result["action"] == "phase_veto":
                counts["phase_vetoes"] += 1
            if problem or (f and margin < 0.01):
                self.unsafe[pk, placement(t)] = index + 2
            recorded.append(
                dict(
                    i=i,
                    physics=asdict(key(t, f)),
                    placement=placement(t),
                    predicted_ms=pred,
                    actual_ms=ms,
                    comm_ms=comm,
                    slack=margin,
                    writer_fault=problem,
                    **result,
                )
            )
        for pk, now in observations.items():
            prev = self.history.get(pk)
            self.history[pk] = dict(
                n=1 if prev is None else prev["n"] + 1,
                latest=now,
                slack=now if prev is None else (prev["slack"] + 2 * now) / 3,
            )
        self.last = index
        return recorded

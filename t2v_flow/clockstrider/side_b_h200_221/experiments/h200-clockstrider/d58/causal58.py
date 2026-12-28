"""FlexSP L2 with measured time estimates from already completed full-arm windows."""

from math import isfinite

from policy58 import Graph, Feedback, MIN_MS, schedule
from register import CLOCKS
from clock_segments import flex_latest

VERSION = "R72-feedback-v2"
REGISTRATION = "FLEX-FEEDBACK-2.md"


def enabled(plan):
    c = plan.get("chronology", {})
    if "flex_timing" not in c:
        return False
    assert flex_latest(plan)
    assert c["flex_timing"]["version"] == VERSION
    return True


def signature(tasks, initial):
    return tuple(
        (t["name"], tuple(t["gpus"]), f, tuple(map(tuple, t["prices"])))
        for t, f in zip(tasks, initial, strict=True)
    )


def duration_slack(graph, targets):
    return schedule(
        graph.tasks,
        [graph.cost(t, f)[0] for t, f in zip(graph.tasks, targets, strict=True)],
    )[1]


def trial(original, live, targets, i, f, points):
    """Evaluate one adjacent eligible rung. Never turn a failed gate into a lock."""
    task = live.tasks[i]
    before = targets[i]
    new = targets.copy()
    new[i] = f
    old = live.score(targets)
    value = live.score(new)
    guard = live.score(new, True)
    required = live.cost(task, f, True)[0] - live.cost(task, before)[0]
    gap = min(p["gap_ms"] for p in points)
    s0 = duration_slack(original, targets)[i]
    s1 = duration_slack(live, targets)[i]
    min_ms = min(
        g.tasks[i]["prices"][CLOCKS.index(level)][0]
        for g in (original, live)
        for level in (0, f)
    )
    audit = dict(
        available_ms=gap,
        required_ms=required,
        static_slack_ms=s0,
        online_slack_ms=s1,
        min_ms=min_ms,
        guard_ms=guard["T_ms"],
        boost_ms=live.boost["T_ms"],
        delta_active_j=value["active_j"] - old["active_j"],
        delta_board_j=value["E_j"] - old["E_j"],
        delta_ms=value["T_ms"] - old["T_ms"],
    )
    if min(s0, s1) <= 1e-10:
        return "current_critical", audit
    if not task["eligible"] or min_ms < MIN_MS:
        return "short_or_ineligible", audit
    if live.cost(task, f)[1] >= live.cost(task, 0)[1]:
        return "active_vs_boost", audit
    if guard["T_ms"] > live.boost["T_ms"] + 1e-8:
        return "guard", audit
    if audit["delta_active_j"] >= 0 or audit["delta_board_j"] >= 0:
        return "net", audit
    if gap <= required:
        return "observed_gap", audit
    confirmation = live.accept(targets, i, f)
    assert confirmation is not None and confirmation == (new, value)
    return "net_saving", audit


class CausalFeedback(Feedback):
    def __init__(self, n, idle):
        super().__init__(n, idle, True)
        self.ratios = {}
        self.pending = None
        self.last = None

    def observe(self, iteration, tasks, times, elapsed, reference, queue_ms, initial):
        assert self.pending is not None
        assert iteration == (10 if self.last is None else self.last + 1)
        sig, actual = self.pending
        assert signature(tasks, initial) == sig
        # D49 stores integer ns. Reconstruct both exactly before deciding the
        # strict 0.5% boundary. At equality float multiplication can round down.
        elapsed_ns = round(elapsed * 1_000_000)
        ref_ns = round(reference * 1_000_000)
        assert elapsed == elapsed_ns / 1_000_000 and elapsed > 0
        assert reference == ref_ns / 1_000_000 and reference > 0
        overrun = 200 * elapsed_ns > 201 * ref_ns
        if 200 * elapsed_ns == 201 * ref_ns:
            elapsed = reference
        super().observe(iteration, tasks, times, elapsed, reference, queue_ms, initial)
        assert self.veto_all == (
            "wait" if queue_ms > 5 else "overrun" if overrun else None
        )
        recent = {}
        for task, f, real, seen in zip(tasks, initial, actual, times, strict=True):
            estimate = task["prices"][CLOCKS.index(real)][0]
            assert min(seen, estimate) > 0 and isfinite(seen + estimate)
            ratio = seen / estimate
            for r in task["gpus"]:
                key = self.key(task, f, r)
                assert key not in recent and key in self.previous
                prev = self.ratios.get(key)
                scale = (2 * ratio + prev) / 3 if prev is not None else ratio
                self.previous[key].update(
                    rank=r,
                    source_iter=iteration,
                    real_mhz=real,
                    unscaled_ms=estimate,
                    measured_ratio=ratio,
                    time_ema=scale,
                )
                recent[key] = scale
        assert set(recent) == set(self.previous)
        self.ratios = recent
        self.pending = None
        self.last = iteration

    def propose(self, tasks, initial):
        assert self.pending is None
        assert all(
            not t["parents"] and t["args"]["task_type"] == "decoder" for t in tasks
        )
        assert sorted(r for t in tasks for r in t["gpus"]) == list(range(self.n))
        original = Graph(tasks, self.n, self.idle)
        groups = []
        prices = []
        scales = []
        for t, f in zip(tasks, initial, strict=True):
            valid = t["allowed_mhz"]
            assert (
                valid == [a for a in CLOCKS if a in valid]
                and valid[0] == 0
                and f in valid
            )
            keys = [self.key(t, f, r) for r in t["gpus"]]
            points = [self.previous[k] for k in keys if k in self.previous]
            assert all(p["source_iter"] == self.last for p in points)
            scale = (
                max(p["time_ema"] for p in points) if len(points) == len(keys) else 1.0
            )
            prices.append(dict(t, prices=[[ms * scale, j] for ms, j in t["prices"]]))
            scales.append(scale)
            groups.append(points)
        live = Graph(prices, self.n, self.idle)
        targets = initial.copy()
        audit = []
        for i, (t, points, scale) in enumerate(zip(tasks, groups, scales, strict=True)):
            before = targets[i]
            reason = self.veto_all
            candidate = None
            details = None
            if not reason and any(p["slack"] <= 1e-10 for p in points):
                reason = "critical"
            if not reason and any(min(p["slack"], p["ema"]) < 0.01 for p in points):
                reason = "tight"
            if reason:
                targets[i] = 0
                result = "rollbacks" if before else "vetoes"
            elif len(points) != len(t["gpus"]) or min(p["streak"] for p in points) < 2:
                result, reason = "holds", "observe"
            elif before == t["allowed_mhz"][-1]:
                result, reason = "holds", "floor"
            else:
                rung = t["allowed_mhz"].index(before)
                candidate = t["allowed_mhz"][rung + 1]
                reason, details = trial(original, live, targets, i, candidate, points)
                if reason == "net_saving":
                    result = "step_downs"
                    targets[i] = candidate
                else:
                    result = "vetoes"
            audit.append(
                dict(
                    task=t["name"],
                    before=before,
                    after=targets[i],
                    proposal=candidate,
                    result=result,
                    reason=reason,
                    points=points,
                    scale=scale,
                    check=details,
                    previous_iter=self.last,
                )
            )
        gate = live if any(x["result"] == "step_downs" for x in audit) else original
        assert gate.score(targets, True)["T_ms"] <= gate.boost["T_ms"] + 1e-8
        self.pending = (signature(tasks, initial), targets.copy())
        return targets, audit

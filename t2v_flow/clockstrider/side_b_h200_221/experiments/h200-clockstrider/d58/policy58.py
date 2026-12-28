"""Shared two-layer selector. Only the L2-full arm owns feedback state."""

import math
from collections import Counter
from register import CLOCKS, ARMS

SWITCH_MS = 15.0
MIN_MS = 10 * SWITCH_MS
BOARD_W = 700.0


def predecessors(tasks):
    names = {}
    previous = {}
    for i, t in enumerate(tasks):
        assert (
            t["name"] not in names and t["gpus"] == sorted(set(t["gpus"])) and t["gpus"]
        )
        deps = set(t.get("dependencies", []))
        if t["args"]["task_type"] == "DIT":
            deps.add(t["args"]["data_source_task"])
        t["parents"] = sorted(
            {names[d] for d in deps} | {previous[r] for r in t["gpus"] if r in previous}
        )
        previous.update(dict.fromkeys(t["gpus"], i))
        names[t["name"]] = i
    return tasks


def schedule(tasks, durations):
    ends = []
    for t, d in zip(tasks, durations, strict=True):
        assert d > 0 and math.isfinite(d)
        ends.append(max((ends[k] for k in t["parents"]), default=0.0) + d)
    tmax = max(ends)
    finish = [tmax] * len(ends)
    for i in reversed(range(len(tasks))):
        for k in tasks[i]["parents"]:
            finish[k] = min(finish[k], finish[i] - durations[i])
    return tmax, [max(0.0, a - b) for a, b in zip(finish, ends)]


class Graph:
    def __init__(self, tasks, n, idle):
        self.tasks, self.n, self.idle = tasks, n, idle
        assert idle > 0 and all(0 <= r < n for t in tasks for r in t["gpus"])
        self.zero = [0] * len(tasks)
        self.boost = self.score(self.zero)

    @staticmethod
    def cost(t, f, guard=False):
        ms, j = t["prices"][CLOCKS.index(f)]
        assert min(ms, j) > 0 and math.isfinite(ms + j)
        if f:
            base = t["prices"][0][0]
            ms = (
                max(base, ms)
                + 2 * SWITCH_MS
                + (t["reserve"] * (base + ms) if guard else 0.0)
            )
            j += len(t["gpus"]) * BOARD_W * 2 * SWITCH_MS / 1000
        return ms, j

    def score(self, targets, guard=False):
        rows = [
            self.cost(t, f, guard) for t, f in zip(self.tasks, targets, strict=True)
        ]
        tmax, _ = schedule(self.tasks, [ms for ms, j in rows])
        active = math.fsum(d * len(t["gpus"]) for (d, j), t in zip(rows, self.tasks))
        joules = math.fsum(j for d, j in rows)
        bubble = max(0.0, (self.n * tmax - active) / 1000)
        return dict(
            T_ms=tmax, active_j=joules, E_j=joules + self.idle * bubble, B_gpu_s=bubble
        )

    def accept(self, targets, i, f):
        # The full inflation covers subsets of locks that later get vetoed.
        t = self.tasks[i]
        if f not in t.get("allowed_mhz", CLOCKS):
            return None
        if not f or not t["eligible"] or f == targets[i]:
            return None
        k = CLOCKS.index(f)
        if min(t["prices"][0][0], t["prices"][k][0]) < MIN_MS:
            return None
        new = targets.copy()
        new[i] = f
        if self.cost(t, f)[1] >= self.cost(t, 0)[1]:
            return None
        if self.score(new, True)["T_ms"] > self.boost["T_ms"] + 1e-8:
            return None
        score = self.score(new)
        before = self.score(targets)
        # Require negative total board energy even after idling other ranks.
        if score["E_j"] >= before["E_j"] or score["active_j"] >= before["active_j"]:
            return None
        return new, score

    def choose(self):
        targets = self.zero.copy()
        while True:
            candidates = []
            for i, t in enumerate(self.tasks):
                for f in t.get("allowed_mhz", CLOCKS)[1:]:
                    picked = self.accept(targets, i, f)
                    if picked:
                        new, score = picked
                        candidates.append(
                            (score["E_j"], self.cost(t, f, True)[0], i, -f, new)
                        )
            if not candidates:
                break
            targets = min(candidates)[-1]
        return targets

    def plan(self):
        targets = self.choose()
        return dict(
            tasks=self.tasks,
            targets=targets,
            boost=self.boost,
            joint=self.score(targets),
            guard=self.score(targets, True),
        )


def identity(path):
    # Rank changes, including equal-width swaps, count. Execution order is separate.
    return sorted(
        (t["args"]["task_type"], i, tuple(t["gpus"]))
        for t in path["tasks"]
        for i in (t["slots"] if "slots" in t else [t["slot"]])
    )


def pair(source, base, first):
    assert all(
        first["boost"][k] <= base["boost"][k] + 1e-8
        for k in ("T_ms", "E_j", "active_j", "B_gpu_s")
    )
    for p in (base, first):
        assert p["guard"]["T_ms"] <= p["boost"]["T_ms"] + 1e-8
        assert p["joint"]["E_j"] <= p["boost"]["E_j"] + 1e-8
        for t in p["tasks"]:
            assert t["args"].get("target_sm_mhz", 0) == 0
    return dict(
        source=source,
        base=base,
        l1=first,
        changed=identity(base) != identity(first),
        order_changed=[t["name"] for t in base["tasks"]]
        != [t["name"] for t in first["tasks"]],
    )


def action(pair, arm):
    assert arm in ARMS
    path = pair["base" if arm in ("Base", "L2-only") else "l1"]
    return path["tasks"], (
        [0] * len(path["tasks"]) if arm in ("Base", "L1") else path["targets"].copy()
    )


class Feedback:
    """Span-2 EMA. All input comes from the last completed measurements."""

    def __init__(self, n, idle, scoped=False):
        self.scoped = scoped
        self.n, self.idle = n, idle
        self.previous = {}
        self.state = {}
        self.veto_all = None

    def key(self, t, static, rank):
        if self.scoped:
            return (t["args"]["task_type"], len(t["gpus"]), static, rank)
        return t["args"]["task_type"], rank

    def observe(
        self, iteration, tasks, times, elapsed, reference, queue_ms, initial=None
    ):
        # Fallback to Boost after an overrun. Use only a completed matched pair.
        span, slack = schedule(tasks, times)
        self.veto_all = (
            "wait"
            if queue_ms > 5
            else "overrun"
            if elapsed > reference * 1.005
            else None
        )
        current = {}
        assert not self.scoped or initial is not None
        for i, (t, d, gap) in enumerate(zip(tasks, times, slack, strict=True)):
            for r in t["gpus"]:
                key = self.key(t, initial[i] if initial else 0, r)
                rel = gap / span
                if key not in current or rel < current[key][0]:
                    current[key] = (rel, d, gap)
        self.previous = {}
        for key, (rel, d, gap) in current.items():
            prev = self.state.get(key)
            if prev and prev[0] == iteration - 1:
                ema = (2 * rel + prev[1]) / 3
                streak = prev[2] + 1 if ema > 0.03 and rel > 0.03 else 0
            else:
                ema = rel
                streak = int(rel > 0.03)
            if self.scoped and (self.veto_all or d < MIN_MS):
                streak = 0
            self.state[key] = (iteration, ema, streak)
            self.previous[key] = dict(
                slack=rel, ema=ema, streak=streak, gap_ms=gap, active_ms=d
            )

    def propose(self, tasks, initial):
        targets = initial.copy()
        graph = Graph(tasks, self.n, self.idle)
        audit = []
        for i, t in enumerate(tasks):
            points = [self.previous.get(self.key(t, initial[i], r)) for r in t["gpus"]]
            samples = [p for p in points if p is not None]
            before = targets[i]
            reason = self.veto_all
            candidate = None
            if not reason and any(p["slack"] <= 1e-10 for p in samples):
                reason = "critical"
            if not reason and any(min(p["slack"], p["ema"]) < 0.01 for p in samples):
                reason = "tight"
            if reason:
                targets[i] = 0
                result = "rollbacks" if before else "vetoes"
            elif (
                len(samples) == len(points)
                and min(p["streak"] for p in samples) >= 2
                and before != CLOCKS[-1]
            ):
                candidate = CLOCKS[CLOCKS.index(before) + 1]
                need = graph.cost(t, candidate, True)[0] - graph.cost(t, before)[0]
                offer = graph.accept(targets, i, candidate)
                if offer and min(p["gap_ms"] for p in samples) > need:
                    targets = offer[0]
                    result, reason = "step_downs", "net_saving"
                else:
                    result, reason = "vetoes", "insufficient_slack_or_net_saving"
            else:
                result, reason = "holds", "observe"
            audit.append(
                dict(
                    task=t["name"],
                    before=before,
                    after=targets[i],
                    proposal=candidate,
                    result=result,
                    reason=reason,
                    points=samples,
                )
            )
        assert graph.score(targets, True)["T_ms"] <= graph.boost["T_ms"] + 1e-8
        return targets, audit


def feedback_counts(audit):
    c = Counter(x["result"] for x in audit)
    assert len(audit) == sum(
        c[k] for k in ("step_downs", "rollbacks", "vetoes", "holds")
    )
    return dict(
        feedback_evals=len(audit),
        step_downs=c["step_downs"],
        rollbacks=c["rollbacks"],
        vetoes=c["vetoes"],
        rollbacks_or_vetoes=c["rollbacks"] + c["vetoes"],
        holds=c["holds"],
        rewrites=sum(t["before"] != t["after"] for t in audit),
    )

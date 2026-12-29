"""Compile and instrument rank-local clock intent without adding GPU work."""

from time import monotonic_ns as ns

from unified221 import clockstrider_unified_r123 as core
from unified221.registry import DEVICE
from unified221.physics import predict


class Program:
    def __init__(
        self, tasks, targets, rank, feedback, wait_w, enabled, *, bridge=True, tail=True
    ):
        self.enabled = enabled
        self.policy = feedback.policy
        self.wait_w = wait_w
        self.min_park = getattr(feedback, "min_park", 0.0)
        self.rank = rank
        self.tail_enabled = tail
        self.local = [i for i, t in enumerate(tasks) if rank in t["gpus"]]
        self.targets = list(targets)
        self.actions = {}
        self.lookahead = 0
        self.lower = []
        self.graph = []
        self.parents = [tuple(t["parents"]) for t in tasks]
        for t in tasks:
            self.lower.append(feedback.lower(t))
            self.graph.append(
                dict(
                    name=t["name"],
                    shape_key=t["name"],
                    dependencies=[tasks[q]["name"] for q in t["parents"]],
                )
            )
        if not enabled:
            assert not any(targets)
            return
        if not bridge:
            return
        phases = [
            dict(mhz=targets[i], duration_ms=tasks[i]["phys"]["ms"]) for i in self.local
        ]
        result = self.policy.bridge_phases(phases)
        for i, phase in zip(self.local, result, strict=True):
            if "bridge_action" not in phase:
                continue
            t = tasks[i]
            p = t["phys"]
            f = phase["mhz"]
            # There must be slack even in the unlocked execution. A bridge
            # cannot override the critical-path or delivery-frequency guard.
            if f >= p["delivered"] or f not in {x["mhz"] for x in p["curve"]}:
                continue
            dt, j = predict(p, f)
            if t["slack_ms"] <= 2 * DEVICE.switch_ms + dt + p["reserve"] * p["ms"]:
                continue
            if j >= p["j"] + DEVICE.switch_j_per_gpu * p["sp"]:
                continue
            self.targets[i] = f
            self.actions[i] = phase["bridge_action"]

    def ancestors(self, indices):
        waiting = list(indices)
        visited = set()
        while waiting:
            i = waiting.pop()
            if i not in visited:
                visited.add(i)
                waiting.extend(self.parents[i])
        return visited

    def tail_bound(self, elapsed_ms, before=None):
        """Estimate only unresolved work from this rank's perspective.

        Returning from a local task establishes the completion of its
        predecessors. Remove that whole subgraph before computing latest
        safe unlock. The current fence can only wait for its own ancestors.
        No observations are requested from the other ranks.
        """
        complete = self.ancestors(i for i in self.local if before is None or i < before)
        pending = (
            set(range(len(self.graph)))
            if before is None
            else self.ancestors(self.parents[before])
        ) - complete
        finish = []
        costs = {}
        for i, g in enumerate(self.graph):
            start = max((finish[j] for j in self.parents[i]), default=0.0)
            duration = self.lower[i] if i in pending else 0.0
            finish.append(start + duration)
            costs[g["name"]] = max(0.0, duration - max(0.0, elapsed_ms - start))
        return core.conservative_remaining_lower_bound_ms(self.graph, costs), costs

    def park(self, clock, label, start_ns, *, before=None, flex=False):
        if not self.enabled or (before is None and not self.tail_enabled):
            return False
        dt = (ns() - start_ns) / 1e6
        if before is not None:
            duration, _ = self.tail_bound(dt, before)
            forecast = self.policy.plan_fence_park(
                predicted_wait_ms=duration,
                wait_power_w=self.wait_w,
                n_gpus=1,
                next_mhz=self.targets[before],
                queue_quiescent=clock.quiescent(),
            )
        else:
            duration, costs = self.tail_bound(dt)
            if flex:
                forecast = core.noncritical_barrier_park_plan(
                    profile=self.policy.dev,
                    predicted_wait_ms=duration,
                    wait_power_w=self.wait_w,
                    n_gpus=1,
                    next_mhz=0,
                    queue_quiescent=clock.quiescent(),
                )
            else:
                forecast = self.policy.plan_tail_park(
                    remaining_tasks=self.graph,
                    predicted_ms_by_shape=costs,
                    wait_power_w=self.wait_w,
                    n_gpus=1,
                )
        if self.min_park:
            forecast.update(
                restore_lead_ms=self.policy.dev.restore_lead_ms,
                min_lock_phase_ms=self.min_park,
            )
            if forecast["park"] and forecast["effective_park_ms"] < self.min_park:
                forecast.update(park=False, reason="remaining_below_settle")
        if forecast["park"] and forecast["net_saved_j"] <= forecast["switch_j"]:
            forecast.update(park=False, reason="incremental_margin")
        forecast.update(predicted_wait_ms=duration, wait_w=self.wait_w, elapsed_ms=dt)
        return clock.park(forecast, label)

    def after(self, clock, i, next_i):
        current = self.targets[i]
        following = 0 if next_i is None else self.targets[next_i]
        if self.policy.should_lookahead_upshift(current, following):
            assert current > 0 and following == 0
            if clock.submit(0, "upshift-" + str(i)):
                self.lookahead += 1

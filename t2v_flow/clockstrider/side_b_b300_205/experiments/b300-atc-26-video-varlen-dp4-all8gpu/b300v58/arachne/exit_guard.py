"""Predict whether a required return to Boost has a place to overlap.

The reference remains the original all-Boost wall. A non-terminal release
additionally needs an independent parent of each next local task. An early
finish on the parent and a late finish on the releasing gang are opposite
risks. Both use only training-fold residuals and measured directional costs.
This is a model check. Actual waits and spill are separate hardware gates.
"""

import math

from physics import runs, safe_cost
from protocol import require


def assess(graph, targets):
    tasks, parents = graph.tasks, graph.parents
    names = {t["name"]: i for i, t in enumerate(tasks)}
    require(
        len(tasks) == len(names) == len(targets) == len(parents),
        "incomplete release graph",
    )
    spans = runs(tasks, targets)
    ancestors = []
    earliest = []
    latest = []
    guarded = []
    nominal = []
    for i, (t, f) in enumerate(zip(tasks, targets, strict=True)):
        deps = parents[i]
        require(all(p < i for p in deps), "unresolved parent")
        ancestors.append(set(deps).union(*(ancestors[p] for p in deps)))
        boost = graph.table[i][0][0]
        clocked = graph.table[i][f][0]
        u = graph.reserve[i]
        require(
            min(boost, clocked) > 0 and u >= 0 and math.isfinite(u),
            "invalid timing model",
        )
        # A guard cannot borrow time from a cap which a feedback veto may
        # remove. The relative training residual uses true time as divisor.
        fast = min(boost, clocked) / (1 + u)
        late = (
            safe_cost(boost, clocked, u, graph.switch[i], graph.reset[i])
            if f
            else boost
        )
        nominal.append(max((nominal[p] for p in deps), default=0.0) + boost)
        earliest.append(max((earliest[p] for p in deps), default=0.0) + fast)
        guarded.append(max((guarded[p] for p in deps), default=0.0) + late)
        latest.append(
            max((latest[p] for p in deps), default=0.0)
            + (late if f else boost * (1 + u))
        )
    horizon = max(nominal)
    witnesses = []
    bad = set()
    for i, (first, last) in enumerate(spans):
        if not targets[i] or last != i:
            continue
        # Entry and release vote for the whole gang. It must be safe for
        # every member. The replay enforces the same local ordering.
        for rank in tasks[i]["gpus"]:
            nxt = next(
                (j for j in range(i + 1, len(tasks)) if rank in tasks[j]["gpus"]), None
            )
            if nxt is None:
                witness = None
                finish = guarded[i]
                deadline = horizon
            else:
                # Only explicit dependency messages and real handoff edges
                # are observed by Fences.before() or GET before drain_reset.
                # An implicit GPU serial edge supplies no independent cover.
                direct = {names[name] for name in tasks[nxt]["dependencies"]}
                require(direct.issubset(parents[nxt]), "missing explicit dependency")
                legal = [
                    p
                    for p in direct
                    if p != i and i not in ancestors[p] and rank not in tasks[p]["gpus"]
                ]
                witness = max(legal, key=lambda p: (earliest[p], -p), default=None)
                finish = latest[i]
                deadline = 0.0 if witness is None else earliest[witness]
            passed = deadline >= finish
            if not passed:
                bad.add(i)
            witnesses.append(
                dict(
                    first=first,
                    last=i,
                    rank=rank,
                    next_task=nxt,
                    witness=witness,
                    finish_ms=finish,
                    deadline_ms=deadline,
                    margin_ms=deadline - finish,
                    accepted=passed,
                )
            )
    return sorted(bad), witnesses


def screen(graph, targets):
    """Remove only exposed exits, reconsidering any newly split retained spans."""
    active = list(targets)
    steps = []
    for _ in range(len(active) + 1):
        bad, evidence = assess(graph, active)
        steps.append(dict(targets=active.copy(), rejected=bad, evidence=evidence))
        if not bad:
            base = graph.score([0] * len(active))
            cost = graph.score(active)
            if any(active) and (
                cost["E_j"] >= base["E_j"]
                or cost["active_j"] + cost["transition_j"] > base["active_j"]
                or graph.score(active, True)["T_ms"] > base["T_ms"]
            ):
                steps[-1]["whole_dag_reject"] = True
                active = [0] * len(active)
            return active, steps
        for i in bad:
            require(active[i] > 0, "suppressed an unrequested cap")
            active[i] = 0
    raise ValueError("non-convergent release mask")

"""Read-only necessary timing conditions on the two frozen video placements.

The point estimates are the planner's own costs. These are not lower bounds
on actual hardware latency. This calculation cannot certify a placement,
enable a clock, or change any plan or execution policy.
"""

import argparse
from collections import Counter
import math
from pathlib import Path
import sys

from audit205_b300 import check
from audit205_cell import write
from paired205_prices import B, read


def earliest_possible_ms(entry, release):
    check(min(entry, release) >= 15, "unpriced transition")
    # min(t_Boost,t_cap) >= 10 * entry. max(t_Boost,t_cap) is at
    # least as long. Drop the nonnegative training-only residual, any
    # predecessors, successors, slack vetoes and all energy constraints.
    return math.fsum([10 * entry, entry, release])


def contiguous(tasks):
    """Every contiguous subchain on all members, including singleton tasks."""
    for i, task in enumerate(tasks):
        ranks = set(task["gpus"])
        check(ranks and len(ranks) == len(task["gpus"]), "participant set")
        ids = []
        for k in range(i, len(tasks)):
            members = set(tasks[k]["gpus"])
            if not ranks.intersection(members):
                continue
            if members != ranks:
                break
            ids.append(k)
            yield tuple(ids)


def paths(graph):
    costs = [prices["0"][0] for prices in graph["prices"]]
    edges = graph["parents"]
    check(len(costs) == len(edges) == len(graph["tasks"]), "incomplete graph")
    before = []
    after = [0.0] * len(costs)
    for j, parents in enumerate(edges):
        check(all(0 <= p < j for p in parents), "cycle")
        before.append(max((before[p] + costs[p] for p in parents), default=0.0))
    for j in reversed(range(len(costs))):
        for p in edges[j]:
            after[p] = max(after[p], after[j] + costs[j])
    end = max(v + dt for v, dt in zip(before, costs))
    check(math.isclose(end, graph["boost"]["T_ms"], rel_tol=1e-12), "Boost DAG")
    return costs, before, after, end


def inspect(tag):
    book, proof = read(tag)
    check("res" in book, "video only")
    sys.path[:0] = [str(B / "arachne"), str(B)]
    from policy import verify

    verify(B / "plans" / tag / "plan.json")
    selected = book["plans"][10:]
    check([x["iter"] for x in selected] == list(range(10, 60)), "measured scope")
    p = book["clock"]["controller"]
    bounds = {}
    for width in book["sps"]:
        entry, release = (p[k][str(width)] for k in ("switch_ms", "reset_ms"))
        check((entry is None) == (release is None), "partial service evidence")
        if entry is not None:
            bounds[str(width)] = dict(
                entry_ms=entry,
                release_ms=release,
                fastest_guarded_ms=earliest_possible_ms(entry, release),
            )
    minimum = min(z["fastest_guarded_ms"] for z in bounds.values())
    arms = {}
    for name in ("native", "joint"):
        counts = Counter()
        rows = []
        for row in selected:
            g = row[name]
            costs, prefix, suffix, end = paths(g)
            check(min(g["reserve"]) >= 0, "negative reserve")
            possible = []
            segments = list(contiguous(g["tasks"]))
            for chain in segments:
                k, j = chain[0], chain[-1]
                width = str(len(g["tasks"][k]["gpus"]))
                counts["single" if k == j else "multi"] += 1
                if width not in bounds:
                    counts["unpriced"] += 1
                    continue
                b = bounds[width]
                # Relax all constraints except active-time coverage and the
                # fixed Boost deadline. A common cap needs active computation,
                # so gaps between these phases cannot extend credited coverage.
                active = math.fsum(costs[i] for i in chain)
                if active < 10 * b["entry_ms"]:
                    counts["too_short"] += 1
                elif (
                    prefix[k] + active + b["entry_ms"] + b["release_ms"] + suffix[j]
                    > end + 1e-8
                ):
                    counts["deadline"] += 1
                else:
                    counts["not_ruled_out"] += 1
                    possible.append(chain)
            if any(g["clocks"]):
                check(end + 1e-8 >= minimum, "issued below necessary wall")
            rows.append(
                dict(
                    index=row["iter"],
                    boost_ms=end,
                    intervals=len(segments),
                    not_ruled_out=possible,
                )
            )
        peak = max(rows, key=lambda x: x["boost_ms"])
        arms[name] = dict(
            max_boost_ms=peak["boost_ms"],
            peak_index=peak["index"],
            shortfall_ms=minimum - peak["boost_ms"],
            all_below_floor=peak["boost_ms"] + 1e-8 < minimum,
            counts=dict(counts),
            rows=rows,
        )
    return dict(
        schema="b300.video.timing-bound.1",
        tag=tag,
        plan_sha256=proof["plan_sha256"],
        model=book["model"],
        resolution=book["res"],
        controller_sha256=p["cycle_sha256"],
        scope="[C] Both frozen placements, measured input indices only, fixed pricing. No carry across visits. All tasks, even without warm coverage. No measured execution outcomes used.",
        criterion="Minimum admission time = 11 * entry + release under the signed task gate. Shorter DAGs cannot admit even one action, independent of energy and slack. Chains also test one edge pair for an optimistic combined interval.",
        limitation="No claim for another schedule, service profile, session or hardware lower bound. An interval that is not ruled out need not be feasible. A merged interval is not an authorization.",
        by_width=bounds,
        minimum_ms=minimum,
        arms=arms,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = inspect(args.tag)
    write(args.out, result)
    print(
        result["tag"],
        result["minimum_ms"],
        [(k, v["max_boost_ms"], v["counts"]) for k, v in result["arms"].items()],
    )

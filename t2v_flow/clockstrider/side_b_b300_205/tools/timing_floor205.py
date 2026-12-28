"""[C] Necessary per-task conditions under the minimum admissible switching cost.

This audit never generates a schedule. The signed method applies the coverage,
training reserve, duration and energy gates to every task, including tasks in
a retained span, so that a veto may split the span anywhere. The floor relaxes
both transition prices and considers just one nonzero target at a time. A
larger price or another guarded task cannot make a failing rank feasible. A
survivor is not an authorization to issue a lock.
"""

import argparse
from pathlib import Path
import math
from collections import Counter
import sys

from bound205_video import paths
from paired205_prices import B, read
from audit205_b300 import check
from audit205_cell import write


def inspect(tag):
    doc, proof = read(tag)
    check("res" in doc and len(doc["plans"]) == 60, "full video plan required")
    sys.path[:0] = [str(B / "arachne"), str(B)]
    from policy import verify
    from physics import SWITCH_FLOOR, safe_cost, transition_energy
    from protocol import phase_key

    verify(B / "plans" / tag / "plan.json")
    floor = SWITCH_FLOOR
    check(floor == 15, "unknown switching rule")
    labels = ("native", "joint")
    warm = {
        phase_key(t)
        for row in doc["plans"][:10]
        for label in labels
        for t in row[label]["tasks"]
    }
    output = dict(
        schema="b300.video.floor.1",
        tag=tag,
        model=doc["model"],
        res=doc["res"],
        plan_sha256=proof["plan_sha256"],
        minimum_each_way_ms=floor,
        note="[C] Necessary conditions. Frozen placements, calibrated prices, same ten warmup rows and training-only uncertainty. Counterfactual 15 ms per edge even on unpriced widths. No new inputs or measurement. Excludes stronger release and simultaneous constraints.",
        arms={},
    )
    for label in labels:
        counts = Counter()
        candidates = []
        by_input = []
        for r in doc["plans"][10:]:
            counts_row = Counter()
            g = r[label]
            _, prior, after, end = paths(g)
            for i, t in enumerate(g["tasks"]):
                key = phase_key(t)
                sp = key[-1]
                train_low = 1650 if key[0] == "VAE" else 1350
                b = g["prices"][i]["0"]
                check(g["reserve"][i] >= 0, "negative reserve")
                for f in doc["rungs"][1:]:
                    a = g["prices"][i][str(f)]
                    duration = safe_cost(b[0], a[0], g["reserve"][i], floor, floor)
                    cost = math.fsum(transition_energy(b, a, sp, floor, floor))
                    available = end - prior[i] - after[i]
                    if not train_low <= f < g["boost_sm_mhz"][i]:
                        why = "band"
                    elif min(a[0], b[0]) < 10 * floor:
                        why = "duration"
                    elif duration > available + 1e-8:
                        why = "guard"
                    elif a[1] + cost >= b[1]:
                        why = "energy"
                    else:
                        why = "candidate" if key in warm else "no_warm_coverage"
                        candidates.append(
                            dict(
                                iter=r["iter"],
                                source_iter=r["source_iter"],
                                task=i,
                                key=list(key),
                                ranks=t["gpus"],
                                mhz=f,
                                headroom_ms=available - duration,
                                surplus_j=b[1] - a[1] - cost,
                                warm=key in warm,
                            )
                        )
                    counts_row[why] += 1
                    if f == g["clocks"][i]:
                        check(
                            why == "candidate",
                            "observed planned target contradicted the relaxed bound",
                        )
            check(counts_row.total() == 8 * (len(doc["rungs"]) - 1), "missing tests")
            counts.update(counts_row)
            by_input.append(dict(iter=r["iter"], counts=dict(counts_row)))
        check(len(by_input) == 50 and counts.total() == 1600, "incorrect panel size")
        output["arms"][label] = dict(
            tests=counts.total(),
            counts=dict(counts),
            survivors=counts["candidate"],
            before_warm_check=candidates,
            by_input=by_input,
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    result = inspect(a.plan)
    write(a.out, result)
    print(a.plan, {k: v["counts"] for k, v in result["arms"].items()})

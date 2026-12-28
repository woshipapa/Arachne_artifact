"""CPU-only comparison between two sealed video plans on identical training data."""

import argparse
from pathlib import Path
import sys

from audit205_b300 import check, load
from audit205_cell import write
from paired205_prices import B, read


def compare(a, b):
    old, before = read(a)
    new, after = read(b)
    sys.path[:0] = [str(B / "arachne"), str(B)]
    from policy import verify

    verify(B / "plans" / b / "plan.json")
    for field in (
        "model",
        "res",
        "geometry",
        "sps",
        "native_keys",
        "cs_keys",
        "loo",
        "reference",
        "calibration_sha256",
        "clock",
        "seeds",
        "canonical",
        "upstream",
        "topology",
        "native_vae_zero_outputs",
    ):
        check(old[field] == new[field], field + " drift")
    check(
        before["cells"][old["res"]]["heldout"] == after["cells"][old["res"]]["heldout"],
        "heldout drift",
    )
    for path in ("heldout.json",):
        p, q = [load(B / "plans" / tag / path) for tag in (a, b)]
        p.pop("plan_sha256")
        q.pop("plan_sha256")
        check(p == q, "validation row drift")
    record = {}
    for name in ("native", "joint"):
        original, kept, excluded = [], [], []
        for i, (p, q) in enumerate(zip(old["plans"], new["plans"], strict=True)):
            check(
                p["iter"] == q["iter"] == i
                and p["clips"] == q["clips"]
                and p["fallback"] == q["fallback"]
                and p["source_iter"] == q["source_iter"],
                "inputs or replans differ",
            )
            x, y = p[name], q[name]
            for field in (
                "tasks",
                "prices",
                "parents",
                "boost",
                "placement",
                "eligible",
                "switch_ms",
                "reset_ms",
                "allowed_rungs",
                "boost_sm_mhz",
                "reserve",
                "seed",
            ):
                check(x[field] == y[field], f"changed {name} {i} {field}")
            proof = y["release_guard"]
            check(proof[0]["targets"] == x["clocks"], "new frequency search")
            for t, (u, v) in enumerate(zip(x["clocks"], y["clocks"], strict=True)):
                check(v == 0 or v == u, "unexpected new rung")
                if i < 10:
                    # Candidate scores on the original schedule may be
                    # nonzero. Controller.offer forces zero before row 10.
                    check(not v, "revised pre-warm proposal")
                    continue
                if u:
                    row = dict(
                        index=i, task=t, frequency=u, ranks=x["tasks"][t]["gpus"]
                    )
                    original.append(row)
                    if v:
                        kept.append(row)
                    else:
                        trace = [
                            w
                            for step in proof
                            for w in step["evidence"]
                            if w["last"] == t and not w["accepted"]
                        ]
                        check(
                            bool(trace) or proof[-1].get("whole_dag_reject"),
                            "no reason to drop",
                        )
                        excluded.append(dict(**row, rejected_edges=trace))
        check(len(original) == len(kept) + len(excluded), "mask counts")
        record[name] = dict(
            prior=len(original), proposed=len(kept), retained=kept, excluded=excluded
        )
    return dict(
        source=a,
        proposed=b,
        model=new["model"],
        resolution=new["res"],
        pins=[before["plan_sha256"], after["plan_sha256"]],
        decisions=record,
        original_seed_search_identical=old["search_sha256"] == new["search_sha256"],
        basis="All 60 canonical inputs and both placements, unchanged training, validation, duration, "
        "frequency and power models. One-way suppression of exits with no predicted overlap. "
        "Training residuals are descriptive margins. Hardware validation remains mandatory.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, compare(args.a, args.b))

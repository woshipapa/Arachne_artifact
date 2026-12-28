"""Descriptive paired time decomposition on all 50 measured text visits."""

import argparse
import math
from pathlib import Path
from statistics import median

from audit205_b300 import ROOT, EXP, check, digest, load, lines
from audit205_cell import write


def parts(step):
    devices = step["records"]
    check(len(devices) == 8, "world")
    pre = max(o["timer"]["pre_dp_ms"] for o in devices)
    local = max(o["timer"]["local_ms"] for o in devices)
    total = 1000 * step["iter_ts"]
    # Different ranks can determine each maximum. Preserve the raw difference
    # even when host and device timestamp noise gives a negative component.
    return dict(
        wall_ms=total,
        max_pre_dp_ms=pre,
        remainder_ms=total - pre,
        local_remainder_ms=local - pre,
        barrier_remainder_ms=total - local,
        min_dp_ar_wait_ms=min(o["timer"]["dp_ar_wait_ms"] for o in devices),
        max_submit_ms=max((o["dp_submit_ns"] - o["t0_ns"]) / 1e6 for o in devices),
        through_reset_ms=1000 * step["through_reset_s"],
        energy_j=step["iter_es"],
        through_reset_j=step["through_reset_j"],
    )


def summarize(pairs):
    if not pairs:
        return dict(n=0, mean=None, median=None, total=None, positive=None)
    x = {k: [r["delta"][k] for r in pairs] for k in pairs[0]["delta"]}
    total = {k: math.fsum(v) for k, v in x.items()}
    check(
        math.isclose(
            total["wall_ms"],
            total["max_pre_dp_ms"] + total["remainder_ms"],
            abs_tol=1e-7,
        )
        and math.isclose(
            total["remainder_ms"],
            total["local_remainder_ms"] + total["barrier_remainder_ms"],
            abs_tol=1e-7,
        ),
        "time identity",
    )
    return dict(
        n=len(pairs),
        mean={k: v / len(pairs) for k, v in total.items()},
        total=total,
        median={k: median(v) for k, v in x.items()},
        positive={k: sum(z > 0 for z in v) for k, v in x.items()},
    )


def analyze(n):
    root = ROOT / "results" / EXP / f"run-{n}/artifacts/outputs"
    receipt = ROOT / f"docs/research/checks/cs114/205-{n}/cell.json"
    c = load(receipt)
    check(c["framework"] == "FlexSP" and c["FLOP_r"] == 1, "workload")
    raw = root / "iter_progress.jsonl"
    rows = [r for r in lines(raw) if r["kind"] == "iteration"]
    by_id = {(r["arm"], r["index"]): r for r in rows}
    arms = list(c["arms"])
    check(len(rows) == len(by_id) == 300 and len(arms) == 5, "matched visits")
    check(all(set((a, i) for i in range(60)) <= by_id.keys() for a in arms), "coverage")
    result = {}
    for a, base in zip(arms[2:], (arms[0], arms[1], arms[1]), strict=True):
        pairs = []
        for i in range(10, 60):
            s, ref = by_id[a, i], by_id[base, i]
            check(
                not ref["clock_writes"] and s["measured"] and ref["measured"], "scope"
            )
            check(
                [q["slots"] for q in s["records"]]
                == [q["slots"] for q in ref["records"]],
                "placement drift",
            )
            obs, control = parts(s), parts(ref)
            changed = [r for r, q in enumerate(s["records"]) if q["target_mhz"]]
            check(bool(changed) == bool(s["clock_writes"]), "command count")
            pairs.append(
                dict(
                    index=i,
                    changed=changed,
                    command_count=s["clock_writes"],
                    delta={k: v - control[k] for k, v in obs.items()},
                    visit=obs,
                    reference=control,
                )
            )
        applied = [r for r in pairs if r["changed"]]
        absent = [r for r in pairs if not r["changed"]]
        all_rows = summarize(pairs)
        for key, scale, sub in [
            ("T_s", 1000, "wall_ms"),
            ("E_j", 1, "energy_j"),
            ("T_through_reset_s", 1000, "through_reset_ms"),
            ("E_through_reset_j", 1, "through_reset_j"),
        ]:
            actual = (c["arms"][a][key] - c["arms"][base][key]) * scale
            check(
                math.isclose(actual, all_rows["total"][sub], abs_tol=1e-6),
                "receipt total",
            )
        result[a] = dict(
            reference=base,
            all=all_rows,
            with_writes=summarize(applied),
            no_writes=summarize(absent),
            inputs=pairs,
        )
    return dict(
        schema="b300.flex.paired.tail.1",
        run=n,
        code_sha=c["code_sha"],
        receipt_sha256=digest(receipt.read_bytes()),
        inputs_sha256=digest(raw.read_bytes()),
        scope="Post hoc diagnostic. Whole visit minus maximum pre-SUM CUDA span. Includes launch, update, final synchronization and any exposed wait. Maxima need not be on one rank. Shortest measured DP event sum is a separate indicator. No deletion, causal claim or online controller input.",
        arms=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=int)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    write(args.out, analyze(args.run))

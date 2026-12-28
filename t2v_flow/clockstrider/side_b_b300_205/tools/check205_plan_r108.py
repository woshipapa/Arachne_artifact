"""Pre-replay W8 admission and per-iteration explanation of conservative abstention.

No CUDA, predictions only. This report has no authority to override a HOLD.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from audit205_b300 import ROOT, EXP, check, load
from gates205_r108 import d31, forecasts

B = ROOT / "experiments" / EXP / "b300v58"


def explanation(g, warm):
    from protocol import phase_key
    from physics import transition_energy
    import math

    totals = Counter()
    details = []
    for i, t in enumerate(g["tasks"]):
        key = phase_key(t)
        op, _, _, _, _, w = key
        t0, e0 = g["prices"][i]["0"]
        charge = g["switch_ms"][i]
        release = g["reset_ms"][i]
        ceiling = g["boost_sm_mhz"][i]
        menu = []
        for f, (tc, ec) in g["prices"][i].items():
            f = int(f)
            if not f:
                continue
            failed = []
            if charge is None:
                failed.append("unconfirmed_controller")
            else:
                if min(tc, t0) < 10 * charge:
                    failed.append("duration")
                if (
                    ec
                    + math.fsum(
                        transition_energy((t0, e0), (tc, ec), w, charge, release)
                    )
                    >= e0
                ):
                    failed.append("net_j")
            if op == "VAE" and f < 1650:
                failed.append("below_training_range")
            if f >= ceiling:
                failed.append("above_effective_boost_or_unidentified")
            if not failed:
                menu.append(f)
            totals.update(failed)
        check(sorted(menu) == sorted(g["allowed_rungs"][i]), "per-rung check")
        if menu:
            totals["priced_tasks"] += 1
        if menu and key not in warm:
            totals["no_identical_warm_shape"] += 1
        if g["eligible"][i] and not g["clocks"][i]:
            totals["global_dag_abstained"] += 1
        check(g["eligible"][i] == bool(menu and key in warm), "warm-shape admission")
        details.append(
            dict(
                task=i,
                op=op,
                sp=w,
                charged_ms=charge,
                release_ms=release,
                boost_ms=t0,
                measured_boost_ceiling=ceiling,
                guard=g["reserve"][i],
                trained_rungs=menu,
                warmed=key in warm,
                chosen=g["clocks"][i],
            )
        )
    return totals, details


def video(plan):
    from policy import verify, graph, ARMS
    from protocol import phase_key

    doc = verify(plan)
    warm = {
        phase_key(t)
        for q in doc["plans"][:10]
        for tag in ("native", "joint")
        for t in q[tag]["tasks"]
    }
    stat = {k: Counter() for k in ("native", "joint")}
    counts = doc["counts"]
    rows = []
    support = Counter()
    for q in doc["plans"][10:]:
        z = dict(
            index=q["iter"], source_iter=q["source_iter"], replanned=not q["fallback"]
        )
        for tag in stat:
            totals, details = explanation(q[tag], warm)
            z[tag] = details
            stat[tag].update(totals)
        occ = Counter()
        g = graph(q, "Closed")
        for t, f in zip(g["tasks"], g["clocks"], strict=True):
            key = phase_key(t), tuple(sorted(t["gpus"]))
            occ[key] += 1
            if f:
                support[key, occ[key], f] += 1
        rows.append(z)
    check(
        counts["Native_locks"] == counts["L1_locks"] == 0
        and all(not k[-1] for k in doc["native_keys"]),
        "Native contamination",
    )
    support = dict(
        total=support.total(),
        distinct=len(support),
        occurrences={str(k): n for k, n in sorted(Counter(support.values()).items())},
        at_least_two=sum(n >= 2 for n in support.values()),
        at_least_three=sum(n >= 3 for n in support.values()),
    )
    check(support["total"] == counts["Closed_locks"], "feedback support")
    model, ds = doc["model"], doc["res"]
    pin = doc["plan_sha256"]
    descriptor = d31(
        True,
        doc,
        model,
        ds,
        [p["clips"] for p in doc["plans"]],
        doc["planner_sources"],
        pin,
    )
    errors = load(plan.parent / "heldout.json")
    check(errors["plan_sha256"] == pin, "profile validation seal")
    return {
        ds: dict(
            D31=descriptor,
            replanned_of_50=counts["replanned"],
            l2_only_locks=counts["L2_locks"],
            joint_locks=counts["L1+L2_locks"],
            closed=counts["Closed_locks"],
            feedback_support=support,
            forecast=forecasts(True, doc, model, ds, ARMS),
            rejections=stat,
            unit="gang",
            rows=rows,
            heldout=errors["mape_pct"],
        )
    }


def text_model(plan):
    from replay import admit
    from layout import DATASETS, ARMS

    doc = load(plan)
    (model,) = doc["models"]
    pin = sha256(plan.read_bytes()).hexdigest()
    result = {}
    for ds in DATASETS:
        rows, counts, _ = admit(plan, pin, model, ds)
        stat = {a: Counter() for a in (ARMS[2], ARMS[3])}
        for q in rows[10:]:
            for a in stat:
                stat[a].update(q["decisions"][a].get("by_group_width_and_rung", {}))
        b, l1, o, j, c = [counts[a] for a in ARMS]
        check(not any(x["lock_rank_iters"] for x in (b, l1)), "Base contamination")
        result[ds] = dict(
            D31=d31(
                False,
                doc,
                model,
                ds,
                [q["case"]["lengths"] for q in rows],
                doc["planner"],
                pin,
            ),
            replanned_of_50=l1["replanned_of_50"],
            l2_only_locks=o["lock_rank_iters"],
            joint_locks=j["lock_rank_iters"],
            closed=c["lock_rank_iters"],
            feedback_support=doc["models"][model]["feedback_support"][ds],
            forecast=forecasts(False, doc, model, ds, ARMS),
            rejections=stat,
            unit="rank",
            rows=[
                dict(index=q["case"]["index"], paired=q["decisions"]) for q in rows[10:]
            ],
            heldout=doc["models"][model]["validation"]["mape"],
        )
    return result


def report(plan):
    sealed = load(plan)
    v = sealed["schema"] == "b300.ara.plan.r108.1"
    sys.path[:0] = [str(B), str(B / ("arachne" if v else "flex"))]
    from switchbook import read_profile, video_edges

    ctrl = sealed["clock"]["controller"] if v else sealed["transition"]
    source = B / "profiles" / ("p" + str(int(ctrl["run"]))) / "switch.json"
    check(
        (
            video_edges(source, source.with_name("ticks.json"))
            if v
            else read_profile(source, "flex")
        )
        == ctrl,
        "unverified transition table",
    )
    cells = video(plan) if v else text_model(plan)
    for ds, r in cells.items():
        active = [
            r[k] for k in ("replanned_of_50", "l2_only_locks", "joint_locks", "closed")
        ]
        r["admissible"] = (
            (not any(active)) if ds == "balanced" else all(v > 0 for v in active)
        )
        r["decision"] = (
            "eligible for registration" if r["admissible"] else "HOLD before execution"
        )
        r["clock_writes"] = None
        r["feedback_evals"] = None
    return dict(
        scope="[C] preflight. No device observations or effect sizes.",
        cells=cells,
        plan_sha256=sha256(plan.read_bytes()).hexdigest(),
        switch_profile=ctrl["profile_sha256"],
        pure_ulysses=True,
        boost_fit_locked_rows=0,
        base_target_rows=0,
        native_solver_unmodified=True,
        warmup=10,
        measured=50,
        FLOP_r=1.0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    print(json.dumps(report(parser.parse_args().plan), indent=2, allow_nan=False))

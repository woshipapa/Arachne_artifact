"""Pre-replay W8 admission and per-iteration explanation of conservative abstention.

No CUDA, predictions only. This report has no authority to override a HOLD.
"""

import argparse
import math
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


def verify_windows(doc, model, rows, arms):
    """Reprice every offered rung without calling the selection algorithm."""
    u = {(w, f): r for w, f, r in doc["models"][model]["loo_median"]}
    profile = doc["transition"]
    evidence = []
    for row in rows:
        index = row["case"]["index"]
        for a, ref in zip(arms[2:4], arms[:2], strict=True):
            action = row["actions"][a]
            active = [i for i, g in enumerate(action["groups"]) if g["target_sm_mhz"]]
            if not active:
                check("cap_window" not in action, "timer with no target")
                continue
            groups = action["groups"]
            w_total = sum(groups[i]["sp"] for i in active)
            d = action["cap_window"]
            s, r = [profile[k][str(w_total)] for k in ("switch_ms", "reset_ms")]
            hold = max(
                [s, r]
                + [profile["readback_ms"][str(w)] for w in action["confirmed_subsets"]]
            )
            entry = s
            if "control_margins" in profile:
                tail = profile["control_margins"][str(w_total)]
                entry = tail["entry_ms"]
                hold = max(hold, entry, tail["release_ms"])
                check(
                    d["entry_budget_ms"] == entry
                    and d["post_ack_ms"] == tail["post_ack_ms"],
                    "bad tail budget",
                )
            wall = row["actions"][ref]["forecast"]["T_ms"]
            peer = wall / (1 + max(u[g["sp"], 0] for g in groups))
            stop = d["release_ms"]
            check(
                s == action["switch_ms"]
                and r == action["reset_ms"]
                and w_total == action["mask_width"]
                and hold == d["settle_ms"]
                and d["min_residency_ms"] == 10 * s
                and d["peer_ms"] == peer
                and 10 * s + hold <= stop
                and stop + hold <= peer + 1e-8
                and d["policy"] == doc["release_policy"],
                "cap residency or recovery allowance",
            )
            earned = []
            for i in active:
                m = action["guards"][i]
                w, _, t0, e0 = m["base"]
                for x in m["menu"]:
                    _, f, tc, ec = x["quote"]
                    part = min((t0 - s) / t0, (stop - s) / tc)
                    extra = 15 * (
                        max(0, 1.1 * w - e0 / t0)
                        + 1.1 * w
                        - min(0.237 * w, e0 / t0, ec / tc)
                    )
                    net = part * (e0 - ec) - extra
                    reduced = min(
                        1 - entry / (t0 / (1 + u[w, 0])),
                        (stop - entry) / (tc * (1 + u[w, f])),
                    )
                    cautious = reduced * (e0 - ec) - extra
                    check(
                        math.isclose(part, x["cap_fraction"], abs_tol=1e-9)
                        and math.isclose(net, x["net_j"], abs_tol=1e-9)
                        and math.isclose(reduced, x["cautious_fraction"], abs_tol=1e-9)
                        and math.isclose(cautious, x["guarded_j"], abs_tol=1e-9)
                        and math.isclose(
                            e0 - cautious, x["cautious_cost_j"], abs_tol=1e-9
                        )
                        and 0 < cautious <= net + 1e-8
                        and math.isclose(extra, x["transition_j"], abs_tol=1e-9)
                        and math.isclose(x["mixed"][2], tc * part + t0 * (1 - part))
                        and math.isclose(x["mixed"][3], ec * part + e0 * (1 - part))
                        and min(t0, tc) >= 10 * s
                        and 0 < part < 1
                        and net > 0
                        and max(t0, tc) + s + r + u[w, 0] * t0 + u[w, f] * tc < wall,
                        "unfunded cap",
                    )
                    if f == groups[i]["target_sm_mhz"]:
                        earned.append(net)
            check(len(earned) == len(active), "missing selected quote")
            evidence.append(
                dict(
                    index=index,
                    arm=a,
                    changed=w_total,
                    release_ms=stop,
                    measured=index >= 10,
                    price_floor_ms=10 * s + hold,
                    peer_ms=peer,
                    readback_ms=hold,
                    net_j=math.fsum(earned),
                )
            )
    return evidence


def text_model(plan):
    from replay import admit
    from layout import DATASETS, ARMS

    doc = load(plan)
    (model,) = doc["models"]
    pin = sha256(plan.read_bytes()).hexdigest()
    result = {}
    for ds in DATASETS:
        rows, counts, _ = admit(plan, pin, model, ds)
        windows = (
            verify_windows(doc, model, rows, ARMS) if doc.get("release_policy") else []
        )
        stat = {a: Counter() for a in (ARMS[2], ARMS[3])}
        for q in rows[10:]:
            for a in stat:
                stat[a].update(q["decisions"][a].get("by_group_width_and_rung", {}))
        b, l1, o, j, c = [counts[a] for a in ARMS]
        check(not any(x["lock_rank_iters"] for x in (b, l1)), "Base contamination")
        if doc.get("release_policy"):
            check(
                sum(d["changed"] for d in windows if d["measured"])
                == o["lock_rank_iters"] + j["lock_rank_iters"],
                "window count drift",
            )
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
            **({"cap_windows": windows} if doc.get("release_policy") else {}),
        )
    return result


def report(plan):
    sealed = load(plan)
    v = sealed["schema"] == "b300.ara.plan.r108.1"
    sys.path[:0] = [str(B), str(B / ("arachne" if v else "flex"))]
    from switchbook import cycle_edges

    ctrl = sealed["clock"]["controller"] if v else sealed["transition"]
    if "control_margins" in ctrl:
        from control_envelope import text_edges as cycle_edges
    source = B / "profiles" / ("p" + str(int(ctrl["run"]))) / "switch.json"
    check(
        cycle_edges(source, source.with_name("ticks.json"), "video" if v else "flex")
        == ctrl,
        "unverified direction profile",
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

"""Offline cross-check of the sealed plan, per-rank journal and feedback decisions."""

import argparse
import boost_readback
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median, pstdev

from physics import runs
from policy import Controller, graph, verify
from protocol import ARMS, WORLD, digest, dump, require
from priming import validate as validate_priming
from replay import summarize, arms_for, trial_order, PAIR_SCOPE, pair_order


def rows(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        for line in f:
            yield json.loads(line)


def stats(values):
    a = sorted(values)
    if not a:
        return None
    return dict(
        n=len(a),
        sum=math.fsum(a),
        mean=mean(a),
        median=median(a),
        std=pstdev(a),
        p95=a[math.ceil(0.95 * len(a)) - 1],
        minimum=a[0],
        maximum=a[-1],
    )


def difference(t, b):
    return dict(
        **{
            f"delta_{k}_pct": 100 * (t[k] / b[k] - 1) if b[k] else None
            for k in ("T_ms", "E_j", "P_avg_w", "B_gpu_s")
        },
        delta_B_gpu_s=t["B_gpu_s"] - b["B_gpu_s"],
        delta_bubble_frac_pp=100 * (t["bubble_frac"] - b["bubble_frac"]),
    )


def audit(path, folder, *, boost_pair=False, reverse_pair=False):
    require(boost_pair or not reverse_pair, "unexpected diagnostic order")
    b = verify(path)
    arms = arms_for(path, b, boost_pair)
    result = json.loads(
        (folder / ("pair.json" if boost_pair else "result.json")).read_text()
    )
    require(set(result["totals"]) == set(arms), "wrong arm set")
    primed = validate_priming(b, result["priming"])
    if boost_pair:
        require(
            result["scope"] == PAIR_SCOPE
            and result["eligible_for_panel"] is False
            and result["arm_order"] == pair_order(reverse_pair)
            and result["missing_arms"] == list(ARMS[2:])
            and all(
                result[k] is None
                for k in [
                    "joint_locks",
                    "l2_only_locks",
                    "full_locks",
                    "feedback_evals",
                    "step_downs",
                    "holds",
                    "rollbacks_or_vetoes",
                ]
            )
            and not (folder / "result.json").exists(),
            "contaminated diagnostic",
        )
    require(
        result["plan_sha256"] == b["plan_sha256"]
        and result["raw_sha256"] == digest(folder / "ranks.jsonl")
        and result["progress_sha256"] == digest(folder / "iter_progress.jsonl"),
        "receipt drift",
    )
    raw = rows(folder / "ranks.jsonl")
    beats = rows(folder / "iter_progress.jsonl")
    ctrl = Controller()
    metrics = defaultdict(list)
    diag = defaultdict(lambda: defaultdict(list))
    transfer = defaultdict(Counter)
    routes = defaultdict(Counter)
    delivered = defaultdict(lambda: defaultdict(list))
    for p in b["plans"]:
        for arm in trial_order(p, boost_pair, reverse_pair):
            rec, beat = next(raw), next(beats)
            ranks = rec.pop("ranks")
            require(
                min(r["start_ns"] for r in ranks)
                > max(v["t1"] for v in result["priming"]),
                "priming overlap",
            )
            require(
                rec == beat and beat["iter"] == p["iter"] and beat["arm"] == arm,
                "order",
            )
            require([r["rank"] for r in ranks] == list(range(WORLD)), "missing GPU")
            offers = ctrl.offer(p, arm)
            g = graph(p, arm)
            spans = runs(g["tasks"], [a["target_mhz"] for a in offers])
            for r in ranks:
                require(
                    r["start_ns"]
                    <= r["barrier_end_ns"]
                    <= r["energy_begin_ns"]
                    <= r["meter_end_ns"],
                    "post-release envelope",
                )
                at = {z["index"]: z for z in r["phases"]}
                t = r["transport"]
                boost_readback.verify(
                    r["boost"], r["meter_end_ns"], r["confirmation_ns"]
                )
                require(
                    r["confirmed_mJ"] >= r["mJ"][-1]
                    and r["meter_end_ns"] >= r["start_ns"] + r["time_ms"] * 1e6,
                    "release timing",
                )
                require(not t["pool_stats"]["in_use"], "unconsumed IPC payload")
                require(
                    math.isclose(r["energy_j"], (r["mJ"][1] - r["mJ"][0]) / 1000),
                    "meter drift",
                )
                require(
                    math.isclose(
                        math.fsum(q["active_ms"] for q in r["phases"]), r["active_ms"]
                    ),
                    "active drift",
                )
                expected = [
                    i for i, x in enumerate(g["tasks"]) if r["rank"] in x["gpus"]
                ]
                require(
                    [q["index"] for q in r["phases"]] == expected,
                    "missing or duplicated phase",
                )
                for q in r["phases"]:
                    i = q["index"]
                    require(
                        q["phase"] == g["tasks"][i]["name"]
                        and all(
                            q[k] == offers[i][k]
                            for k in ("admitted", "target_mhz", "requested_mhz")
                        )
                        and 0 <= q["start_ms"] <= q["end_ms"] <= r["time_ms"]
                        and math.isclose(q["end_ms"] - q["start_ms"], q["active_ms"]),
                        "phase drift",
                    )
                    owner, stop = spans[i]
                    if i != owner:
                        head = at[owner]
                        entry, release = head["transitions"]
                        require(
                            q["target_mhz"] == head["target_mhz"] > 0
                            and q["retained_from"] == owner
                            and q["retained_entry_ns"]
                            == entry["end_ns"]
                            <= q["active_start_ns"]
                            and q["active_end_ns"] <= release["begin_ns"]
                            and not q["transitions"]
                            and not q["late_lock"],
                            "invalid retention",
                        )
                    else:
                        require(
                            "retained_from" not in q and "retained_entry_ns" not in q,
                            "false retention",
                        )
                    expected_ack = (
                        [q["target_mhz"], 0] if q["target_mhz"] and i == owner else []
                    )
                    require(
                        [a["targets"][r["rank"]] for a in q["transitions"]]
                        == expected_ack,
                        "clock ack",
                    )
                    if q["target_mhz"] and i == owner:
                        entry, exit = q["transitions"]
                        require(
                            q["submit_ns"]
                            <= entry["begin_ns"]
                            <= entry["end_ns"]
                            <= exit["begin_ns"]
                            <= exit["end_ns"]
                            <= q["reset_return_ns"]
                            <= r["energy_begin_ns"]
                            and at[stop]["active_end_ns"] <= exit["begin_ns"],
                            "out-of-order callback",
                        )
                        require(
                            q["late_lock"] == (entry["end_ns"] > q["active_end_ns"]),
                            "late lock count",
                        )
                        diag[arm]["delivery_ms"].append(q["delivery_ms"])
                        diag[arm]["enter_wait_ms"].append(q["cw_wait_ms"])
                        diag[arm]["reset_wait_ms"].append(at[stop]["reset_ms"])
                    if p["iter"] >= 10:
                        delivered[arm][q["target_mhz"]].append(q["sm_mhz_end"])
                        if "source" in q:
                            routes[arm][q["path"]] += 1
                            diag[arm]["latent_grad_l2"].append(q["latent_grad_l2"])
                            diag[arm]["transfer_ms"].append(q["transfer_ms"])
                        diag[arm]["a2a_ms"].append(q["a2a_ms"])
                if p["iter"] >= 10:
                    transfer[arm].update(
                        {k: v for k, v in t.items() if isinstance(v, (float, int))}
                    )
                    for k in ("barrier_ms", "wait_ms", "peak_bytes"):
                        diag[arm][k].append(r[k])
            feedback = ctrl.observe(p, arm, offers, ranks)
            checked = summarize(p, arm, b["model"], ranks, feedback)
            require(
                all(
                    rec[k] == v
                    for k, v in checked.items()
                    if k not in ("time_ns", "psm_count")
                ),
                "journal drift",
            )
            if p["iter"] >= 10:
                metrics[arm].append(rec)
                for k in (
                    "T_ms",
                    "E_j",
                    "B_gpu_s",
                    "cw_wait_ms",
                    "psm_count",
                    "reset_spill_ms",
                    "retained_rank_phases",
                ):
                    diag[arm][k].append(rec[k])
    require(
        next(raw, None) is None and next(beats, None) is None,
        "unexpected trailing records",
    )
    totals = {}
    for arm in arms:
        samples = metrics[arm]
        require(len(samples) == 50, "coverage")
        totals[arm] = total = {
            k: math.fsum(x[k] for x in samples)
            for k in (
                "T_ms",
                "E_j",
                "B_gpu_s",
                "planned_gangs",
                "lock_gangs",
                "lock_writes",
                "clock_writes",
                "late_locks",
                "reset_spill_ms",
                "retained_rank_phases",
                "observed_short",
                "outside_target",
                "gated_gangs",
                "padded_attention_flops",
                "attn_flops",
                "a2a_events",
                "rollbacks_or_vetoes",
                "feedback_evals",
                "feedback_step_downs",
                "feedback_rollbacks",
                "feedback_rewrites",
                "feedback_holds",
                "cw_wait_ms",
                "gradient_verified_handoffs",
                "gloo_bytes",
            )
        }
        total["P_avg_w"] = total["E_j"] * 1000 / total["T_ms"]
        total["bubble_frac"] = total["B_gpu_s"] * 1000 / (WORLD * total["T_ms"])
        require(
            all(math.isclose(v, result["totals"][arm][k]) for k, v in total.items()),
            "summary drift",
        )
    changed = sum(
        a["placement"] != b1["placement"]
        for a, b1 in zip(metrics["L1"], metrics["Native"], strict=True)
    )
    require(changed == b["counts"]["replanned"], "placement count")
    if boost_pair:
        require(
            changed > 0
            and all(
                t["clock_writes"]
                == t["lock_writes"]
                == t["feedback_evals"]
                == t["planned_gangs"]
                == 0
                for t in totals.values()
            ),
            "contaminated pair",
        )
        gates = {"planning": True, "boost_only": True, "eligible_for_panel": False}
    else:
        gates = {a: totals[a]["lock_writes"] > 0 for a in ("L2", "L1+L2", "Closed")}
        gates["timely_delivery"] = not any(q["late_locks"] for q in totals.values())
        gates["delivered"] = not any(
            q["outside_target"] or q["observed_short"] for q in totals.values()
        )
        gates["feedback"] = totals["Closed"]["feedback_evals"] > 0
        gates["planning"] = changed > 0
        gates["monotone_measured"] = all(
            totals["Closed"]["E_j"] < totals[arm]["E_j"]
            and totals["Closed"]["T_ms"] <= totals[arm]["T_ms"]
            for arm in ("Native", "L1")
        )
    hold = path.parent / "heldout.json"
    validation = json.loads(hold.read_text()) if hold.is_file() else None
    if validation:
        require(validation["plan_sha256"] == b["plan_sha256"], "holdout seal")
    return dict(
        model=b["model"],
        res=b["res"],
        plan_sha256=b["plan_sha256"],
        priming=primed,
        gates=gates,
        totals=totals,
        replanned_of_50=changed,
        delta={
            a + "_vs_" + base: difference(totals[a], totals[base])
            for base in (arms if boost_pair else ("Native", "L1", "L1+L2"))
            for a in arms
            if a != base
        },
        diagnostics={
            a: {k: stats(v) for k, v in group.items()} for a, group in diag.items()
        },
        transport=transfer,
        routes_rank_counts=routes,
        phase_end_mhz_by_target={
            a: {k: stats(v) for k, v in group.items()} for a, group in delivered.items()
        },
        validation=validation,
        calibration_drift_gt5pct=b["drift_gt5pct"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--boost-pair", action="store_true")
    p.add_argument("--reverse-pair", action="store_true")
    args = p.parse_args()
    print(
        dump(
            audit(
                args.plan,
                args.replay,
                boost_pair=args.boost_pair,
                reverse_pair=args.reverse_pair,
            )
        )
    )

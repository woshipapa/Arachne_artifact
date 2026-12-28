"""R108 receipt accounting. Preserve all cases, including failed controls."""

from hashlib import sha256
import json
import math


def require(ok, why):
    if not ok:
        raise ValueError(why)


def mean(xs):
    xs = list(xs)
    return math.fsum(xs) / len(xs)


def distribution(xs):
    xs = list(xs)
    avg = mean(xs)
    return dict(
        count=len(xs),
        min=min(xs),
        max=max(xs),
        mean=avg,
        cv=math.sqrt(mean((t - avg) ** 2 for t in xs)) / avg,
        sum=sum(xs),
        sum_squares=sum(x * x for x in xs),
    )


def signature(data):
    return sha256(
        json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


def d31(video, sealed, model, cell, tape, code, plan_sha):
    row = dict(
        code_sha=code,
        plan_sha256=plan_sha,
        model=model,
        cell=cell,
        world=8,
        measured_indices=[10, 59],
        warmup_indices=[0, 9],
        precision="BF16",
        tape_sha256=signature(tape),
        measured_sha256=signature(tape[10:]),
    )
    if video:
        clips = [c for j in tape[10:] for c in j]
        frames = [[c[1] for c in j] for j in tape]
        row.update(
            config=sealed["geometry"],
            sps=sealed["sps"],
            modes=sealed["modes"],
            data=sealed["canonical"],
            frames=distribution(c[1] for c in clips),
            frame_sha256=signature(frames),
            batch=distribution(c[0] for c in clips),
            clip_frames=distribution(c[0] * c[1] for c in clips),
            resolutions=sorted({(c[2], c[3]) for c in clips}),
            source_ids=[q["source_iter"] for q in sealed["plans"]],
        )
    else:
        from contract import MODELS, widths

        row.update(
            config=MODELS[model],
            sps=widths(model),
            data=sealed["documents_sha256"],
            workload=distribution(n for j in tape[10:] for n in j),
            sum_l=[sum(j) for j in tape[10:]],
            sum_l2=[sum(n * n for n in j) for j in tape[10:]],
            ids_sha256=signature(
                [r["case"] for r in sealed["models"][model]["cells"][cell]]
            ),
        )
        require(
            row["workload"]["min"] >= 512 and row["workload"]["max"] <= 32000,
            "unexpected measured length",
        )
    return row


def d36(video, current):
    """Disjoint elapsed GPU seconds. CPU/service overlap is not added twice."""
    if video:
        ranks = [r for j in current for r in j["ranks"]]
        phases = [p for r in ranks for p in r["phases"]]
        total = 8 * math.fsum(j["T_ms"] for j in current)
        active = math.fsum(r["active_ms"] for r in ranks)
        steady = math.fsum(q["a2a_ms"] for q in phases)
        compute = active - steady
        ready = math.fsum(r["ready_ms"] for r in ranks)
        transfer = math.fsum(
            q.get("transfer_ms", 0) + q.get("vae_gather_ms", 0) for q in phases
        )
        wait = math.fsum(j["cw_wait_ms"] for j in current)
        tails = total - ready
        plumbing = ready - active - transfer - wait
    else:
        ranks = [r["timer"] for j in current for r in j["records"]]
        total = 8000 * math.fsum(j["iter_ts"] for j in current)
        compute = math.fsum(r["active_ms"] for r in ranks)
        steady = math.fsum(r["a2a_wait_ms"] + r["dp_ar_wait_ms"] for r in ranks)
        plumbing = math.fsum(r["dag_handoff_ms"] for r in ranks)
        transfer = 0.0
        wait = math.fsum(r["cw_wait_ms"] for r in ranks)
        tails = total - math.fsum(r["local_ms"] for r in ranks)
    parts = dict(
        compute_hbm=compute,
        steady_comm=steady,
        plumbing_pg=plumbing,
        state_transfer=transfer,
        bubbles_tails=tails,
        dvfs_exposed_wait=wait,
    )
    require(
        min(parts.values()) >= -1e-5 and abs(math.fsum(parts.values()) - total) < 0.1,
        "D36 interval mismatch",
    )
    return {k: v / 1000 for k, v in parts.items()}


def forecasts(video, sealed, model, cell, arms):
    if not video:
        return sealed["models"][model]["e2e_forecast"][cell]
    # A static prior for Full is necessary because feedback consumes real data.
    result = {}
    for i, arm in enumerate(arms):
        graph = "native" if i in (0, 2) else "joint"
        prices = "boost" if i in (0, 1) else "score"
        result[arm] = {
            k: math.fsum(q[graph][prices][k] for q in sealed["plans"][10:])
            for k in ("T_ms", "E_j")
        }
    return result


def gates(roll, control):
    b, l1, only, op, full = roll.values()
    for q in roll.values():
        require(
            q["feedback_evals"]
            == q["rollbacks_or_vetoes"] + q["holds"] + q["step_downs"],
            "unaccounted feedback",
        )
    checks = dict(
        boost_clean=all(
            q["planned_locks"]
            == q["lock_writes"]
            == q["clock_writes"]
            == q["locked_rank_windows"]
            == 0
            for q in [b, l1]
        ),
        timely=not any(q["late"] for q in roll.values()),
    )
    if control:
        checks.update(
            no_changes=all(
                not any(
                    q[k]
                    for k in (
                        "replanned_of_50",
                        "planned_locks",
                        "locked_rank_windows",
                        "clock_writes",
                        "feedback_evals",
                    )
                )
                for q in roll.values()
            ),
            balanced_band=all(
                abs(q["vs_base"][k]) <= 0.5
                for q in roll.values()
                for k in ("T_s", "E_j")
            ),
        )
        return checks
    checks.update(
        planning=full["replanned_of_50"] > 0,
        positive_locks=all(
            min(q[k] for k in ("planned_locks", "applied_locks", "locked_rank_windows"))
            > 0
            for q in (only, op, full)
        ),
        positive_writes=all(
            q["lock_writes"] > 0 and q["clock_writes"] > 0 for q in (only, op, full)
        ),
        feedback_evaluated=full["feedback_evals"] > 0,
        locked_windows_observed=all(
            q["confirmed_windows"] == q["locked_rank_windows"] > 0
            for q in (only, op, full)
        ),
        l1_non_regression=all(l1[k] <= b[k] for k in ("T_s", "E_j")),
        win_time=full["T_s"] < b["T_s"],
        win_energy=full["E_j"] < b["E_j"],
        win_bubble=full["B_gpu_s"] < b["B_gpu_s"],
    )
    for arm, q in (("open", op), ("full", full)):
        checks[arm + "_triple"] = all(q[k] < b[k] for k in ("T_s", "E_j", "B_gpu_s"))
        checks[arm + "_saves_vs_L1"] = q["E_j"] < l1["E_j"] - 1e-8
        checks[arm + "_time_under_half_pct"] = q["vs_L1"]["T_s"] < 0.5
    return checks


def pareto(c):
    """R110 four-arm numerical checks, without the extra L2-only ablation."""
    b, l1, _, op, full = c["arms"].values()
    if c["cell"] == "balanced":
        return all(
            abs(x[k] / b[k] - 1) <= 0.005
            for x in (l1, op, full)
            for k in ("T_s", "E_j")
        )
    return (
        l1["T_s"] * 1000 <= b["T_s"] * 1000 + 1e-9
        and l1["E_j"] <= b["E_j"] + 1e-9
        and all(
            x["E_j"] < l1["E_j"] - 1e-8
            and all(x[k] < b[k] for k in ("T_s", "E_j", "B_gpu_s"))
            for x in (op, full)
        )
    )


def panel(cells, framework):
    """One unique registered block per cell. A missing/failed block cannot be averaged away."""
    is_a = framework == "Arachne"
    require(is_a or framework == "FlexSP", "unknown system")
    models = (
        ["wan21_1_3b", "cogvideox_5b", "hunyuan_60l"]
        if is_a
        else ["qwen3_8b", "llama3_8b", "qwen25_7b"]
    )
    sets = (
        ["360p", "720p", "1080p"]
        if is_a
        else ["github", "common_crawl", "wikipedia", "balanced"]
    )
    expected = {(m, ds) for m in models for ds in sets}
    rows = {}
    for c in cells:
        key = c["model"], c["cell"]
        require(
            c["framework"] == framework
            and key in expected
            and key not in rows
            and c["schema"] == "b300.w8.receipt.r108.1"
            and c["FLOP_r"] == 1.0
            and c["pure_ulysses"]
            and c["measured"] == 50
            and c["warmup"] == 10,
            "mixed or duplicate cells",
        )
        rows[key] = c
    for ds in sets:
        sub = [c["D31"] for (m, d), c in rows.items() if d == ds]
        require(
            len({s["frame_sha256" if is_a else "tape_sha256"] for s in sub}) <= 1,
            "different frame or length distributions",
        )
    missing = sorted(expected - rows.keys())
    hold = sorted(k for k, c in rows.items() if not c["all_pass"])
    complete = not missing and all(c["node_rc"] == 0 for c in cells)
    result = dict(
        framework=framework,
        missing=missing,
        hold=hold,
        complete=complete,
        pooled_effect=None,
        per_arm_mape_pct=None,
        r110_numerical=None,
        scope="R110 on Base, L1, Open and Full. L2-only is a separate ablation. No effects pooled across HOLD cells.",
        passed=False,
    )
    if not complete or any(c["status"] == "HOLD" for c in cells):
        return result
    arms = list(cells[0]["arms"])
    require(len(arms) == 5 and all(list(c["arms"]) == arms for c in cells), "arm order")
    mape = {
        a: {
            k: mean(c["arms"][a]["absolute_pct_error"][k] for c in cells)
            for k in ("T_ms", "E_j")
        }
        for a in arms
    }
    result["l2_only_mape_diagnostic"] = mape.pop(arms[2])
    result["per_arm_mape_pct"] = mape
    result["r110_numerical"] = all(pareto(c) for c in cells) and all(
        x <= 8.0 + 1e-10 for r in mape.values() for x in r.values()
    )
    if hold or not result["r110_numerical"]:
        return result
    official = [c for c in cells if c["cell"] != "balanced"]
    result.update(
        passed=True,
        pooled_effect={
            k: 100
            * (
                math.fsum(c["arms"][arms[-1]][k] for c in official)
                / math.fsum(c["arms"][arms[0]][k] for c in official)
                - 1
            )
            for k in ("T_s", "E_j", "B_gpu_s")
        },
    )
    return result


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser()
    p.add_argument("system", choices=("FlexSP", "Arachne"))
    p.add_argument("cells", type=Path, nargs="+")
    args = p.parse_args()
    print(
        json.dumps(
            panel([json.loads(f.read_bytes()) for f in args.cells], args.system),
            indent=2,
            allow_nan=False,
        )
    )

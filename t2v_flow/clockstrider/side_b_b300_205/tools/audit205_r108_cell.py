"""Join one pre-registered five-arm run to its immutable clocks and telemetry.

Use Python 3.12 (the workers' version) with the checkout of the result commit.
The meter can be in separate storage. Its SHA-256 must match the original.
"""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

from audit205_cell import (
    B,
    NAMES,
    write,
    samples,
    by_rung,
    ara_window,
    flex_window,
    delta,
)
from audit205_b300 import ROOT, EXP, main as audit_lease, digest, lines, load, check
from iter205_means import means
from gates205_r108 import gates, d31, d36, forecasts, mean, pareto


def summary(xs):
    from audit205_cell import summary as basic

    result = basic(xs)
    if xs:
        result["mean"] = mean(xs)
    return result


def contrasts(video, data, diagnostics, arms, roll, tape_rows):
    """Descriptive paired cuts of the same 50 inputs. No refit or filtering."""
    from collections import Counter

    def signature(j):
        if video:
            return j["placement"]
        from layout import structure

        return structure(tape_rows[j["index"]]["actions"][j["arm"]])

    order = {}
    shapes = {}
    main = {}
    for i, j in enumerate(data):
        index = j["iter" if video else "index"]
        t = index, j["arm"]
        check(t not in order and index == 10 + i // len(arms), "interleaving order")
        order[t] = i % len(arms)
        shapes[t] = signature(j)
    for r in diagnostics:
        key = r["index"], r["arm"]
        main[key] = r
        r["position"] = order[key]
        r["changed_vs_base"] = shapes[key] != shapes[(r["index"], arms[0])]
    results = {}
    for arm in arms[1:]:
        qs = [main[i, arm] for i in range(10, 60)]
        changed = sum(r["changed_vs_base"] for r in qs)
        check(changed == roll[arm]["replanned_of_50"], "replan count")
        check(
            Counter(q["position"] for q in qs)
            == {i: 50 // len(arms) for i in range(len(arms))},
            "starting position balance",
        )

        def stats(rows, ref):
            if not rows:
                return {"n": 0}

            def aggregate(samples):
                a = {
                    k: math.fsum(y[k] for y in samples)
                    for k in ("T_s", "E_j", "B_gpu_s")
                }
                return dict(a, P_avg_w=a["E_j"] / a["T_s"])

            reference_rows = [main[r["index"], ref] for r in rows]
            wins = Counter(
                sum(r[k] < p[k] for k in ("T_s", "E_j", "B_gpu_s"))
                for r, p in zip(rows, reference_rows, strict=True)
            )
            return dict(
                n=len(rows),
                indices=[q["index"] for q in rows],
                delta_pct=delta(aggregate(rows), aggregate(reference_rows)),
                triple_wins=wins[3],
                dual_wins=sum(
                    r["T_s"] < p["T_s"] and r["E_j"] < p["E_j"]
                    for r, p in zip(rows, reference_rows, strict=True)
                ),
            )

        ref = arms[0] if arm in arms[1:3] else arms[1]
        results[arm] = dict(
            reference=ref,
            all_vs_base=stats(qs, arms[0]),
            changed_vs_base=stats([q for q in qs if q["changed_vs_base"]], arms[0]),
            unchanged_vs_base=stats(
                [q for q in qs if not q["changed_vs_base"]], arms[0]
            ),
            earlier_than_reference=stats(
                [q for q in qs if q["position"] < order[q["index"], ref]], ref
            ),
            later_than_reference=stats(
                [q for q in qs if q["position"] > order[q["index"], ref]], ref
            ),
            same_placement_zero_writes_vs_reference=stats(
                [
                    q
                    for q in qs
                    if not q["clock_writes"]
                    and shapes[q["index"], arm] == shapes[q["index"], ref]
                ],
                ref,
            ),
            applied_lock_vs_reference=stats([q for q in qs if q["lock_writes"]], ref),
        )
    return results


def cell(n, meter, out, *, actions=False):
    lease = audit_lease(n)
    check(lease["node_rc"] == 0, "failed block cannot enter the five arm panel")
    return reconstruct(n, meter, out, lease, False, actions=actions)


def pair(n, meter, out):
    """An independent clock-free transport experiment cannot enter the R110 panel."""
    lease = audit_lease(n)
    check(lease["node_rc"] == lease["clock_writes"] == 0, "failed paired block")
    return reconstruct(n, meter, out, lease, False, boost_pair=True)


def reconstruct(n, meter, out, lease, hold, *, boost_pair=False, actions=False):
    check((lease["node_rc"] != 0) == hold, "failed run must remain HOLD")
    raw = ROOT / "results" / EXP / f"run-{n}" / "artifacts/outputs"
    details = load(raw / "details.json")
    block = details["block"]
    is_video = block["worker"] == "arachne/replay.py"
    check(
        block.get("diagnostic_pair", False) is boost_pair
        and ("--boost-pair" in block["argv"]) == boost_pair,
        "explicit diagnostic argument required",
    )
    mirror = block.get("reverse_pair", False)
    check(
        mirror is ("--reverse-pair" in block["argv"]) and (boost_pair or not mirror),
        "order not enrolled",
    )
    if boost_pair:
        check(
            is_video
            and block["arms"] == ["Native", "L1"]
            and block["excluded_from_panel"] is True,
            "wrong scope",
        )
    check(is_video or block["worker"] == "flex/replay.py", "not a five-arm run")
    plan = B / next(x for x in block["argv"] if x.endswith("/plan.json")).removeprefix(
        "@SRC@/"
    )
    check(block["plan_sha256"] == digest(plan.read_bytes()), "plan")
    check(
        block["inner_warmup"] == 10
        and block["measured"] == 50
        and block["pure_ulysses"],
        "spec",
    )
    report_dir = ROOT / "docs/research/checks/cs114" / f"205-{n}"
    meter_sha = digest(meter.read_bytes())
    manifest = (report_dir / "RAW_SHA256SUMS").read_text().splitlines()
    check(
        [s.split()[0] for s in manifest if s.endswith("/nvml.jsonl.gz")] == [meter_sha],
        "meter drift",
    )
    path = raw / "replay" if is_video else raw
    sys.path.insert(0, str(B / ("arachne" if is_video else "flex")))
    sys.path.insert(0, str(B))
    from switchbook import ENV, cycle_edges

    sealed = load(plan)
    controller = sealed["clock"]["controller"] if is_video else sealed["transition"]
    if not is_video:
        check(
            block.get("release_policy") == sealed.get("release_policy"),
            "cap expiry omitted or changed",
        )
    if "control_margins" in controller:
        from control_envelope import text_edges as cycle_edges
    source = B / "profiles" / ("p" + str(int(controller["run"]))) / "switch.json"
    check(
        block["video_nccl"] == ENV
        and block["switch_sha256"] == controller["profile_sha256"]
        and block["entry_ms"] == controller["switch_ms"]
        and block["release_ms"] == controller["reset_ms"]
        and block["cycle_sha256"] == controller["cycle_sha256"]
        and controller
        == cycle_edges(
            source, source.with_name("ticks.json"), "video" if is_video else "flex"
        ),
        "uncosted or different controller",
    )
    if is_video:
        from report import audit
        from protocol import ARMS

        if boost_pair:
            ARMS = ARMS[:2]
        detail = audit(plan, path, boost_pair=boost_pair, reverse_pair=mirror)
        totals = detail["totals"]
        data = lines(path / "ranks.jsonl")
        journal = lines(raw / "clock.jsonl")
        transitions = [
            v
            for row in data
            for r in row["ranks"]
            for q in r["phases"]
            for v in q["transitions"]
            if not block.get("group_vote") or r["rank"] == v["rank"]
        ]
        check(
            all(
                ("phase_id" in v) == bool(block.get("group_vote"))
                for v in journal
                if v["clock_writes"]
            ),
            "unexpected group vote",
        )
        check(
            sorted(transitions, key=lambda x: x["begin_ns"])
            == [v for v in journal if v["clock_writes"]],
            "unpaired phase command",
        )
        check(all(x["FLOP_r"] == 1.0 for x in data), "attention work")
        jobs = [j for j in data if j["iter"] >= 10]
        windows = [
            ara_window(
                j,
                r["rank"],
                dict(q, transitions=[dict(end_ns=q["retained_entry_ns"])])
                if "retained_from" in q
                else q,
            )
            for j in jobs
            for r in j["ranks"]
            for q in r["phases"]
        ]
        validation = detail["validation"]
        check(
            validation and validation["mape_pct"] == block["heldout"], "heldout drift"
        )
        boost = {}
        for k in ("VAE", "DIT"):
            v = [r for r in validation["rows"] if r["key"][0] == k and not r["key"][-1]]
            boost[k] = dict(
                count=len(v),
                base_proxy_energy_mape_pct=mean(
                    x["native_proxy_energy_ape"] for x in v
                ),
                base_ms_mape_pct=mean(x["native_time_ape"] for x in v),
                cs_ms_mape_pct=mean(x["cs_time_ape"] for x in v),
                cs_energy_mape_pct=mean(x["cs_energy_ape"] for x in v),
            )
        cell_id = detail["res"]
        tape = [j["clips"] for j in load(plan)["plans"]]
    else:
        from prime205_flex import prove
        from audit import audit
        from layout import ARMS

        with tempfile.TemporaryDirectory() as tmp:
            for source in (
                path / "details.json",
                path / "clock.jsonl",
                path / "iter_progress.jsonl",
                meter,
            ):
                (Path(tmp) / source.name).symlink_to(source.resolve())
            detail = audit(plan, Path(tmp) / "iter_progress.jsonl")
        totals = detail["arms"]
        data = lines(path / "iter_progress.jsonl")
        jobs = [j for j in data if j["kind"] == "iteration" and j["index"] >= 10]
        windows = [
            flex_window(j, i, r) for j in jobs for i, r in enumerate(j["records"])
        ]
        check(detail["heldout_mape"] == block["heldout"], "heldout drift")
        boost = {k: v for k, v in block["heldout"].items() if k.endswith("_Boost")}
        cell_id = detail["dataset"]
        tape = [
            j["case"]["lengths"]
            for j in load(plan)["models"][detail["model"]]["cells"][cell_id]
        ]
    check(
        len(jobs) == 50 * len(ARMS)
        and len(ARMS) == (2 if boost_pair else 5)
        and len(tape) == 60,
        "coverage",
    )
    samples(meter, windows)
    prior = forecasts(is_video, sealed, detail["model"], cell_id, ARMS)
    descriptor = d31(
        is_video,
        sealed,
        detail["model"],
        cell_id,
        tape,
        details["sha"],
        block["plan_sha256"],
    )
    import boost_readback

    roll = {}
    diagnostics = []
    for i, a in enumerate(ARMS):
        t = totals[a]
        current = sorted(
            (j for j in jobs if j["arm"] == a),
            key=lambda j: j["iter" if is_video else "index"],
        )
        check(
            [j["iter" if is_video else "index"] for j in current]
            == list(range(10, 60)),
            "measured rows",
        )
        local = [w for w in windows if w["arm"] == a]
        counters = Counter(e["reason"] for j in current for e in j["feedback"])
        locks = sum(w["mhz"] > 0 for w in local)
        if is_video:
            changed = sum(
                j["placement"] != base["placement"]
                for j, base in zip(
                    current, [q for q in jobs if q["arm"] == ARMS[0]], strict=True
                )
            )
            check(
                changed == (detail["replanned_of_50"] if i in (1, 3, 4) else 0),
                "placement drift",
            )
            planned = t["planned_gangs"]
            applied = t["lock_gangs"]
            from check205_delivery import video_channels

            video_channels(current, t, locks)
            check(t["gradient_verified_handoffs"] == 200, "DP4 gradients")
        else:
            changed = t["decisions_vs_base"]["replanned_of_50"]
            planned = block["plan_counts"][a]["lock_rank_iters"]
            applied = locks
            check(
                planned == sum(bool(x) for j in current for x in j["planned"]),
                "planned lock counts",
            )
        if i < 2:
            check(
                locks == planned == applied == t["clock_writes"] == 0,
                "boost contamination",
            )
        if i < 4:
            check(t["feedback_evals"] == 0, "unexpected closed loop")
        check(t["feedback_evals"] == sum(counters.values()), "disposition count")
        waits = []
        checks_ms = []
        late = 0
        for idx, j in enumerate(current, 10):
            if is_video:
                release = j["ranks"]
                cycle_ms = max(
                    (q["confirmation_ns"] - q["start_ns"]) / 1e6 for q in release
                )
                cycle_j = math.fsum(
                    (q["confirmed_mJ"] - q["mJ"][0]) / 1000 for q in release
                )
                checks_ms.extend(
                    boost_readback.verify(
                        q["boost"], q["meter_end_ns"], q["confirmation_ns"]
                    )
                    for q in release
                )
                ms = j["T_ms"]
                en = j["E_j"]
                bb = j["B_gpu_s"]
                ww = j["cw_wait_max_ms"]
                lk = j["lock_writes"]
                late_j = j["late_locks"]
                count = j["psm_count"]
            else:
                ms = j["iter_ts"] * 1000
                cycle_ms = j["through_reset_s"] * 1000
                cycle_j = j["through_reset_j"]
                checks_ms.extend(
                    boost_readback.verify(q["boost"], v["t1_ns"], q["end_ns"])
                    for q, v in zip(j["cycle"], j["records"], strict=True)
                )
                en = j["iter_es"]
                bb = j["d49"]["bubble_gpu_s"]
                ww = max(q["timer"]["cw_wait_ms"] for q in j["records"])
                lk = j["receipt"]["lock_writes"] if j["receipt"] else 0
                late_j = sum(
                    w["eligible_ns"] >= w["end_ns"]
                    for w in local
                    if w["iteration"] == idx
                )
                count = None
            check(cycle_ms >= ms and cycle_j + 1e-7 >= en, "invalid release aperture")
            waits.append(ww)
            late += late_j
            diagnostics.append(
                dict(
                    index=idx,
                    arm=a,
                    T_s=ms / 1000,
                    T_through_reset_s=cycle_ms / 1000,
                    E_through_reset_j=cycle_j,
                    E_j=en,
                    P_avg_w=1000 * en / ms,
                    B_gpu_s=bb,
                    clock_writes=j["clock_writes"],
                    lock_writes=lk,
                    late_commands=late_j,
                    max_wait_ms=ww,
                    feedback_evals=len(j["feedback"]),
                    rewrites=j["feedback_rewrites"],
                    rollbacks=sum(e["rollback"] for e in j["feedback"]),
                    psm=count,
                    time_ns=j["time_ns"],
                )
            )
        roll[a] = dict(
            label=NAMES[i],
            T_s=t["T_ms"] / 1000 if is_video else t["T_s"],
            E_j=t["E_j"],
            P_avg_w=t["P_avg_w"],
            B_gpu_s=t["B_gpu_s"],
            bubble_frac=t["bubble_frac"],
            replanned_of_50=changed,
            planned_locks=planned,
            applied_locks=applied,
            locked_rank_windows=locks,
            clock_writes=t["clock_writes"],
            lock_writes=t["lock_writes"],
            late=late,
            feedback_evals=t["feedback_evals"],
            feedback_rewrites=t["feedback_rewrites"],
            step_downs=t["feedback_step_downs" if is_video else "step_downs"],
            rollbacks=t["feedback_rollbacks"],
            rollbacks_or_vetoes=t["rollbacks_or_vetoes"],
            holds=t["feedback_holds" if is_video else "holds"],
            disposition=dict(counters),
            cw_wait_ms=t["cw_wait_ms"],
            cw_wait_max_ms=max(waits),
            iterations_wait_gt4=sum(x > 4 for x in waits),
            transport=detail["transport"][a]
            if is_video
            else dict(a2a_peer_payload_bytes=t["a2a_peer_payload_bytes"]),
            observed=by_rung(local),
            confirmed_windows=sum(bool(w["within30"]) for w in local if w["mhz"]),
            sm_misses=[
                (w["iteration"], w["rank"], w["phase"], w["mhz"], w["n"])
                for w in local
                if w["mhz"] and not w["within30"]
            ],
            routes=detail["routes_rank_counts"][a] if is_video else None,
            D36_gpu_s=d36(is_video, current),
            boost_confirmed_after=len(checks_ms),
            confirmation_ms=summary(checks_ms),
            forecast_c=prior[a],
        )
        roll[a]["absolute_pct_error"] = {
            k: 100 * abs(prior[a][k] / y - 1.0)
            for k, y in (("T_ms", roll[a]["T_s"] * 1000), ("E_j", roll[a]["E_j"]))
        }
        if is_video:
            roll[a].update(
                T_through_reset_s=math.fsum(
                    d["T_through_reset_s"] for d in diagnostics if d["arm"] == a
                ),
                E_through_reset_j=math.fsum(
                    d["E_through_reset_j"] for d in diagnostics if d["arm"] == a
                ),
                observed_short=t["observed_short"],
                outside_target=t["outside_target"],
                latent_gradients=t["gradient_verified_handoffs"],
                padded_attention_flops=t["padded_attention_flops"],
                logical_attention_flops=t["attn_flops"],
                gated_gangs=t["gated_gangs"],
                retained_rank_phases=t["retained_rank_phases"],
                reset_spill_ms=t["reset_spill_ms"],
            )
        else:
            if sealed.get("release_policy"):
                roll[a]["early_releases"] = t["early_releases"]
            roll[a].update(
                T_through_reset_s=t["T_through_reset_s"],
                E_through_reset_j=t["E_through_reset_j"],
                through_reset_delta_t_pct=t["vs_base"]["through_reset_delta_t_pct"],
                through_reset_delta_e_pct=t["vs_base"]["through_reset_delta_e_pct"],
            )
        for k in [
            "E_j",
            "B_gpu_s",
            "T_through_reset_s",
            "E_through_reset_j",
            "T_s",
            "clock_writes",
            "lock_writes",
            "feedback_evals",
        ]:
            check(
                math.isclose(
                    roll[a][k], math.fsum(d[k] for d in diagnostics if d["arm"] == a)
                ),
                k + " mismatch",
            )
        check(math.isclose(roll[a]["P_avg_w"], roll[a]["E_j"] / roll[a]["T_s"]), "P")
    base, l1 = [roll[a] for a in ARMS[:2]]
    if not boost_pair:
        only, joint, full = [roll[a] for a in ARMS[2:]]
    if n >= 42 and not is_video and not boost_pair:
        from feedback205_units import groups

        units = groups([j for j in jobs if j["arm"] == ARMS[-1]])
        by_rank = units["rank_windows"]
        check(
            full["feedback_evals"] == by_rank["evals"]
            and full["feedback_rewrites"] == by_rank["rewrites"]
            and full["holds"] == by_rank["holds"]
            and full["rollbacks"] == by_rank["rollbacks"]
            and full["step_downs"] == by_rank["step_downs"]
            and full["rollbacks_or_vetoes"] == by_rank["rollbacks"] + by_rank["vetoes"],
            "rank and group feedback drift",
        )
        full["feedback_units"] = units
    for q in roll.values():
        # Keep earlier sealed reports byte-identical. Their per-step view
        # is a separate supplement linked to the original CSV and receipt.
        if n >= 42:
            for metric, value in means(q, base).items():
                q.setdefault(metric, value)
        q["vs_base"] = delta(q, base)
        q["vs_L1"] = delta(q, l1)
        if not boost_pair:
            q["vs_open"] = delta(q, joint)
        for var, key in [("t", "T_through_reset_s"), ("e", "E_through_reset_j")]:
            q[f"through_reset_delta_{var}_pct"] = 100 * (q[key] / base[key] - 1)
    for row in diagnostics:
        prev = diagnostics[row["index"] - 10]
        check(prev["index"] == row["index"] and prev["arm"] == ARMS[0], "pairing")
        row.update({"pct_" + k: v for k, v in delta(row, prev).items()})
    warm = [
        j
        for j in data
        if (
            j["iter"] < 10 if is_video else j["kind"] == "iteration" and j["index"] < 10
        )
    ]
    check(len(warm) == 10 * len(ARMS), "warmup rows")
    warm_writes = sum(j["clock_writes"] for j in warm)
    measured_writes = sum(x["clock_writes"] for x in roll.values())
    check(
        warm_writes + measured_writes == lease["clock_writes"], "writes outside replay"
    )
    psm = [j["psm_count"] for j in data] if is_video else []
    watch = lines(raw / "watch.jsonl")
    gaps = [(b["time_ns"] - a["time_ns"]) / 1e9 for a, b in zip(jobs, jobs[1:])]
    check(all(x > 0 for x in gaps), "nonmonotone heartbeat")
    if boost_pair:
        check(
            measured_writes == warm_writes == 0 and l1["replanned_of_50"] > 0,
            "contaminated diagnostic",
        )
        activity = dict(
            replanned_of_50=l1["replanned_of_50"],
            l2_only_locks=None,
            joint_locks=None,
            full_locks=None,
            clock_writes=measured_writes,
            warmup_writes_excluded=warm_writes,
            feedback_evals=None,
            feedback_rewrites=None,
            step_downs=None,
            rollbacks_or_vetoes=None,
            holds=None,
            eligible_for_panel=False,
            missing_arms=["L2-only", "L1+L2-open", "L1+L2-full"],
        )
        tests = {
            "positive_L1_replan": True,
            "boost_only": True,
            "eligible_for_panel": False,
        }
    else:
        activity = dict(
            replanned_of_50=full["replanned_of_50"],
            l2_only_locks=only["locked_rank_windows"],
            joint_locks=joint["locked_rank_windows"],
            full_locks=full["locked_rank_windows"],
            clock_writes=measured_writes,
            warmup_writes_excluded=warm_writes,
            feedback_evals=full["feedback_evals"],
            feedback_rewrites=full["feedback_rewrites"],
            step_downs=full["step_downs"],
            rollbacks_or_vetoes=full["rollbacks_or_vetoes"],
            holds=full["holds"],
        )
        control = cell_id == "balanced"
        tests = gates(roll, control)
    tests["inter_arm_boost"] = all(
        q["boost_confirmed_after"] == 400 for q in roll.values()
    )
    if is_video:
        tests["reset_inside_all_meters"] = all(
            r["reset_spill_ms"] == 0 for r in roll.values()
        )
        tests["active_duration_and_sm"] = all(
            q["observed_short"] == 0 and q["outside_target"] == 0 for q in roll.values()
        )
    else:
        tests["complete_telemetry"] = detail["gates"]["complete_telemetry"]
        tests["confirmed_sm"] = detail["gates"]["confirmed_sm"]
        if sealed.get("release_policy"):
            for name in (
                "reset_inside_all_meters",
                "reset_before_estimated_fanin",
                "two_in_cap_probes",
                "long_enough_cap",
            ):
                tests[name] = detail["gates"][name]
    tests["clean_shm"] = load(raw / "rank_exit.json")["psm_left"] in ([], 0)
    tests["unblocked_write"] = all(q["cw_wait_max_ms"] <= 15 for q in roll.values())
    info = dict(
        schema="b300.w8.boost_pair.1" if boost_pair else "b300.w8.receipt.r108.1",
        D31=descriptor,
        D36_scope="Disjoint elapsed GPU seconds. Exposed host waits quantify direct DVFS blocking only. Transfer includes exposed GET and VAE gather. PG construction is outside the trial. A2A and gradient SUM use their realized intervals. No causal attribution of overlapped work.",
        legacy_full_not_slower_than_l1=None if boost_pair else full["T_s"] <= l1["T_s"],
        preregistered_switch_profile=controller["profile_sha256"],
        controller_edge_sha256=controller["cycle_sha256"],
        entry_ms=controller["switch_ms"],
        release_ms=controller["reset_ms"],
        priming=detail["priming"] if is_video else prove(data, sealed, True),
        anchor_and_replay_errors_separate=True,
        release_scope="FlexSP returns to Boost inside T,E. The secondary window includes two passive Boost reads. Fan-in is a proxy from the same-node monotonic epoch plus pre-reduction CUDA duration. Independent reads between reset ACK and this proxy are separate evidence."
        if not is_video and sealed.get("release_policy")
        else "Arachne includes phase resets in T and E. FlexSP releases the final vector after T and E. In both systems the secondary window ends after two consecutive default Boost readbacks on the local device, before gathering the confirmation records.",
        measurement_scope="Independent Boost diagnostic. 10 warmups excluded, 50 measurements each of Native and L1 only. Three L2 arms unmeasured. Never pooled."
        if boost_pair
        else "10 warmups excluded. 50 measured per arm. Static prior used for Full. One complete block per cell.",
        model=detail["model"],
        cell=cell_id,
        framework="Arachne" if is_video else "FlexSP",
        id=block["id"],
        code_sha=details["sha"],
        plan_sha256=block["plan_sha256"],
        workload_sha256=digest(json.dumps(tape, separators=(",", ":")).encode()),
        run=n,
        definition="Top-level lock counts are nonzero applied rank windows. In the arm table, Arachne planned and applied counts are gangs, FlexSP uses rank iterations. Only clock_writes and lock_writes count verified physical commands. Sample coverage follows controller acknowledgment until compute end or an earlier reset submission."
        if not is_video and sealed.get("release_policy")
        else "Top-level lock counts are nonzero applied rank windows. In the arm table, Arachne planned and applied counts are gangs, FlexSP uses rank iterations. Only clock_writes and lock_writes count verified physical commands. Sample coverage follows controller acknowledgment through compute end.",
        warmup=10,
        measured=50,
        FLOP_r=1.0,
        pure_ulysses=True,
        offload=False,
        arms=roll,
        paired_contrasts=contrasts(
            is_video,
            jobs,
            diagnostics,
            ARMS,
            roll,
            None if is_video else sealed["models"][detail["model"]]["cells"][cell_id],
        ),
        heldout_mape=block["heldout"],
        paired_boost_mape=boost,
        heartbeat_gap_s=summary(gaps),
        pool_final={
            key: sum(r["transport"]["pool_stats"][key] for r in data[-1]["ranks"])
            for key in [
                "allocations",
                "reuses",
                "evictions",
                "fallbacks",
                "registered",
                "reserved_bytes",
                "in_use",
            ]
        }
        if is_video
        else None,
        psm=dict(
            warmup=psm[: len(warm)],
            measured_max=max(psm[len(warm) :], default=0),
            tail=psm[-10:],
            peak=max(j["psm"] for j in watch),
            exit=load(raw / "rank_exit.json")["psm_left"],
        ),
        gates=tests,
        status="HOLD" if hold or not all(tests.values()) else "measured",
        node_rc=lease["node_rc"],
        all_pass=not hold and all(tests.values()),
        observer_sha256=meter_sha,
        **activity,
    )
    if actions:
        # Require a complete partition of the hardware commands by ordinary
        # task windows. A future controller with extra actions needs a new
        # attribution rule before it can use this receipt.
        check(not boost_pair, "action coverage requires five arms")
        for arm, entry in roll.items():
            selected = [j for j in jobs if j["arm"] == arm]
            active = retained = commands = 0
            for step in selected:
                if is_video:
                    phases = [p for r in step["ranks"] for p in r["phases"]]
                    kept = sum("retained_from" in p for p in phases)
                    check(
                        kept == step["retained_rank_phases"]
                        and all(
                            p["target_mhz"] == p["requested_mhz"] > 0
                            for p in phases
                            if "retained_from" in p
                        ),
                        "unexplained retention",
                    )
                    targets = sum(bool(p["target_mhz"]) for p in phases)
                    check(
                        step["lock_writes"] == targets - kept, "unattributed video lock"
                    )
                else:
                    kept = 0
                    targets = sum(bool(f) for f in step["requested"])
                    receipt = step["receipt"]
                    if targets:
                        check(
                            receipt
                            and receipt["targets"] == step["requested"]
                            and receipt["lock_writes"] == targets,
                            "unattributed text lock",
                        )
                    else:
                        check(receipt is None, "unexpected Boost transaction")
                check(
                    step["clock_writes"] == 2 * (targets - kept),
                    "new clock action needs explicit attribution",
                )
                commands += step["clock_writes"]
                active += targets
                retained += kept
            check(
                len(selected) == 50
                and entry["clock_writes"] == commands
                and entry["lock_writes"] == active - retained
                and entry["locked_rank_windows"] == active,
                "action partition",
            )
            entry.update(
                same_target_retained=retained,
                inherited_hold=0,
                tail_parking=0,
            )
        info["action_units"] = (
            "Measured rank phases. same_target_retained counts an explicitly targeted "
            "phase with an earlier continuing lock. inherited_hold refers only to a short "
            "untargeted middle phase. tail_parking requires a separate post-obligation "
            "clock interval. Neither latter action is enabled in this executor. "
            "Every measured lock and reset is assigned to a targeted task."
        )
    if not boost_pair:
        info["R110_cell_without_mape"] = pareto(info)
    out.mkdir(exist_ok=True, parents=True)
    write(out / "reconstructed.json", detail)
    write(out / ("pair.json" if boost_pair else "cell.json"), info)
    for name, table in [("rank_windows", windows), ("iterations", diagnostics)]:
        file = out / (name + ".csv")
        import io

        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
        if file.exists():
            check(file.read_text() == buf.getvalue(), "refuse to replace " + name)
        else:
            file.open("x").write(buf.getvalue())
    print(
        json.dumps(
            dict(
                **activity,
                gates=tests,
                full_vs_base=None if boost_pair else full["vs_base"],
                full_vs_L1=None if boost_pair else full["vs_L1"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=int)
    parser.add_argument("--meter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--boost-pair", action="store_true")
    parser.add_argument("--actions", action="store_true")
    args = parser.parse_args()
    if args.boost_pair:
        check(not args.actions, "pair")
        pair(args.run, args.meter, args.out)
    else:
        cell(args.run, args.meter, args.out, actions=args.actions)

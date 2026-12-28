"""Join one pre-registered five-arm run to its immutable clocks and telemetry.

Use Python 3.12 (the workers' version) with the checkout of the result commit.
The meter can be in separate storage. Its SHA-256 must match the original.
"""

import argparse
import bisect
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
import tempfile

from audit205_b300 import ROOT, EXP, main as audit_lease, digest, lines, load, check

B = ROOT / "experiments" / EXP / "b300v58"
NAMES = ("Base/Native", "L1", "L2-only", "L1+L2-open", "L1+L2-full")
METRICS = ("T_s", "E_j", "P_avg_w", "B_gpu_s")


def summary(values):
    v = sorted(values)
    return (
        dict(
            n=len(v),
            minimum=min(v),
            median=median(v),
            mean=mean(v),
            p95=v[math.ceil(0.95 * len(v)) - 1],
            maximum=max(v),
        )
        if v
        else dict(n=0)
    )


def delta(v, b):
    return {k: 100 * (v[k] / b[k] - 1) if b[k] else None for k in METRICS}


def write(path, data):
    raw = json.dumps(data, allow_nan=False, indent=2) + "\n"
    if path.exists():
        check(raw == path.read_text(), "refuse to replace " + str(path))
    else:
        path.open("x").write(raw)


def samples(meter, windows):
    """Count complete samples per rank, after the hardware receipt, before compute ends."""
    for w in windows:
        w["n"] = w["within30"] = w["sum_mhz"] = w["c4"] = w["above_1100w"] = 0
    work = [
        sorted((w for w in windows if w["rank"] == g), key=lambda w: w["start_ns"])
        for g in range(8)
    ]
    starts = []
    for tasks in work:
        check(
            all(x["end_ns"] <= y["start_ns"] for x, y in zip(tasks, tasks[1:])),
            "overlap",
        )
        starts.append([w["start_ns"] for w in tasks])
    previous = [0] * 8
    with gzip.open(meter, "rt") as stream:
        check(json.loads(next(stream))[0] == "rank", "expected rank meter")
        for line in stream:
            g, lo, sm, a, power, b, mask, hi = json.loads(line)
            check(
                0 <= g < 8
                and previous[g] < lo <= a <= b <= hi
                and sm > 0
                and power >= 0,
                "sample",
            )
            previous[g] = lo
            i = bisect.bisect_right(starts[g], lo) - 1
            if i < 0:
                continue
            w = work[g][i]
            if hi > w["end_ns"] or lo < w["eligible_ns"]:
                continue
            w["n"] += 1
            w["sum_mhz"] += sm
            if w["mhz"]:
                w["within30"] += abs(sm - w["mhz"]) <= 30
            w["c4"] += bool(mask & 4)
            w["above_1100w"] += power > 1100000


def by_rung(windows):
    result = {}
    for f in sorted(set(w["mhz"] for w in windows)):
        t = [w for w in windows if w["mhz"] == f]
        n = sum(w["n"] for w in t)
        sm = sum(w["sum_mhz"] for w in t) / n if n else None
        result[str(f)] = dict(
            windows=len(t),
            samples=n,
            missing=sum(not w["n"] for w in t),
            late=sum(w["eligible_ns"] >= w["end_ns"] for w in t),
            mean_sm_mhz=sm,
            actual_over_target=sm / f if sm and f else None,
            within30=sum(w["within30"] for w in t) / n if f and n else None,
            windows_with_match=sum(w["within30"] > 0 for w in t) if f else None,
            reason4=sum(w["c4"] for w in t) / n if n else None,
            above_1100w=sum(w["above_1100w"] for w in t) / n if n else None,
        )
    return result


def ara_window(j, rank, q):
    f = q["target_mhz"]
    lo = q["active_start_ns"]
    return dict(
        arm=j["arm"],
        iteration=j["iter"],
        rank=rank,
        phase=q["index"],
        start_ns=lo,
        end_ns=q["active_end_ns"],
        mhz=f,
        eligible_ns=max(lo, q["transitions"][0]["end_ns"]) if f else lo,
    )


def flex_window(j, r, v):
    f = j["requested"][r]
    lo = v["t0_ns"]
    ack = j["receipt"]
    return dict(
        arm=j["arm"],
        iteration=j["index"],
        rank=r,
        phase="train",
        start_ns=lo,
        end_ns=min(v["compute_end_ns"], j["terminal_reset"]["begin_ns"])
        if f and j["records"][0].get("cap_observation")
        else v["compute_end_ns"],
        mhz=f,
        eligible_ns=max(lo, ack["end_ns"]) if ack and r in ack["changed"] else lo,
    )


def cell(n, meter, out):
    lease = audit_lease(n)
    check(lease["node_rc"] == 0, "failed block cannot enter the five arm panel")
    return reconstruct(n, meter, out, lease, False)


def reconstruct(n, meter, out, lease, hold):
    check((lease["node_rc"] != 0) == hold, "failed run must remain HOLD")
    raw = ROOT / "results" / EXP / f"run-{n}" / "artifacts/outputs"
    details = load(raw / "details.json")
    block = details["block"]
    is_video = block["worker"] == "arachne/replay.py"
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
    if is_video:
        from report import audit
        from protocol import ARMS

        detail = audit(plan, path)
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
            ara_window(j, r["rank"], q)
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
                base_ms_mape_pct=mean(x["native_time_ape"] for x in v),
                cs_ms_mape_pct=mean(x["cs_time_ape"] for x in v),
                cs_energy_mape_pct=mean(x["cs_energy_ape"] for x in v),
            )
        cell_id = detail["res"]
        tape = [j["clips"] for j in load(plan)["plans"]]
    else:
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
        jobs = [j for j in data if j["kind"] == "iteration"]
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
    check(len(jobs) == 250 and len(ARMS) == 5 and len(tape) == 60, "coverage")
    samples(meter, windows)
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
            check(t["lock_writes"] == locks, "missed rank")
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
        late = 0
        for idx, j in enumerate(current, 10):
            if is_video:
                ms = j["T_ms"]
                en = j["E_j"]
                bb = j["B_gpu_s"]
                ww = j["cw_wait_max_ms"]
                lk = j["lock_writes"]
                late_j = j["late_locks"]
                count = j["psm_count"]
            else:
                ms = j["iter_ts"] * 1000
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
            waits.append(ww)
            late += late_j
            diagnostics.append(
                dict(
                    index=idx,
                    arm=a,
                    T_s=ms / 1000,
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
        )
        for k in [
            "E_j",
            "B_gpu_s",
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
    base, l1, only, joint, full = [roll[a] for a in ARMS]
    for q in roll.values():
        q["vs_base"] = delta(q, base)
        q["vs_L1"] = delta(q, l1)
        q["vs_open"] = delta(q, joint)
    for row in diagnostics:
        prev = diagnostics[row["index"] - 10]
        check(prev["index"] == row["index"] and prev["arm"] == ARMS[0], "pairing")
        row.update({"pct_" + k: v for k, v in delta(row, prev).items()})
    check(
        sum(x["clock_writes"] for x in roll.values()) == lease["clock_writes"],
        "writes outside measured iterations",
    )
    clocks = [w for w in windows if w["mhz"]]
    psm = [j["psm_count"] for j in data] if is_video else []
    watch = lines(raw / "watch.jsonl")
    gaps = [
        (b["time_ns"] - a["time_ns"]) / 1e9
        for a, b in zip(jobs, jobs[1:])
        if is_video or a["arm"] == b["arm"]
    ]
    check(all(x > 0 for x in gaps), "nonmonotone heartbeat")
    activity = dict(
        replanned_of_50=full["replanned_of_50"],
        l2_only_locks=only["locked_rank_windows"],
        joint_locks=joint["locked_rank_windows"],
        full_locks=full["locked_rank_windows"],
        clock_writes=lease["clock_writes"],
        feedback_evals=full["feedback_evals"],
        feedback_rewrites=full["feedback_rewrites"],
        step_downs=full["step_downs"],
        rollbacks_or_vetoes=full["rollbacks_or_vetoes"],
        holds=full["holds"],
    )
    tests = dict(
        planning=full["replanned_of_50"] > 0,
        positive_locks=all(q["applied_locks"] > 0 for q in [only, joint, full]),
        positive_writes=all(
            q["lock_writes"] > 0 and q["clock_writes"] > 0 for q in [only, joint, full]
        ),
        feedback_evaluated=full["feedback_evals"] > 0,
        timely=not any(q["late"] for q in roll.values()),
        locked_windows_observed=bool(clocks) and all(w["n"] for w in clocks),
        win_time=full["T_s"] < base["T_s"],
        win_energy=full["E_j"] < base["E_j"],
        win_bubble=full["B_gpu_s"] < base["B_gpu_s"],
        no_slower_than_L1=full["T_s"] <= l1["T_s"],
        incremental_time_under_half_pct=full["vs_L1"]["T_s"] < 0.5,
        full_saves_vs_L1=full["E_j"] < l1["E_j"],
    )
    info = dict(
        model=detail["model"],
        cell=cell_id,
        framework="Arachne" if is_video else "FlexSP",
        id=block["id"],
        code_sha=details["sha"],
        plan_sha256=block["plan_sha256"],
        workload_sha256=digest(json.dumps(tape, separators=(",", ":")).encode()),
        run=n,
        definition="Top-level lock counts are nonzero applied rank windows. In the arm table, Arachne planned and applied counts are gangs, FlexSP uses rank iterations. Only clock_writes and lock_writes count verified physical commands. Sample coverage follows controller acknowledgment through compute end.",
        warmup=10,
        measured=50,
        FLOP_r=1.0,
        pure_ulysses=True,
        offload=False,
        arms=roll,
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
            warmup=psm[:50],
            measured_max=max(psm[50:], default=0),
            tail=psm[-10:],
            peak=max(j["psm"] for j in watch),
            exit=load(raw / "rank_exit.json")["psm_left"],
        ),
        gates=tests,
        status="HOLD" if hold else "measured",
        node_rc=lease["node_rc"],
        all_pass=not hold and all(tests.values()),
        observer_sha256=meter_sha,
        **activity,
    )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "reconstructed.json", detail)
    write(out / "cell.json", info)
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
                full_vs_base=full["vs_base"],
                full_vs_L1=full["vs_L1"],
            )
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=int)
    parser.add_argument("--meter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cell(args.run, args.meter, args.out)

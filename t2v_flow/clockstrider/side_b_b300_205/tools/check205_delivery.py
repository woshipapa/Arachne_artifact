"""Reconcile physical cap cycles and phase windows for the five-arm W8 replays.

The phase checks are per rank. A retained cap needs an uninterrupted interval
from the owning command to the matching release. Controller service sums use
exactly one copy of each vector. This file performs no edits to the traces.
"""

import csv
import math
from pathlib import Path
from statistics import median

from audit205_b300 import ROOT, EXP, check, load, lines, digest
from audit205_cell import write


def video_channels(rows, totals, windows):
    """Prove the separate, measured counts before reporting clock coverage."""
    active = requested = issued = retained = 0
    for j in rows:
        hw = reuse = seen = 0
        for rank in j["ranks"]:
            me = rank["rank"]
            owner = None
            for p in rank["phases"]:
                f = p["target_mhz"]
                requested += bool(p["requested_mhz"])
                if not f:
                    check(
                        not p["transitions"] and "retained_from" not in p, "Boost owner"
                    )
                    owner = None
                    continue
                seen += 1
                if "retained_from" in p:
                    check(
                        owner is not None
                        and not p["transitions"]
                        and p["retained_from"] == owner["index"]
                        and f == owner["target_mhz"]
                        and p["retained_entry_ns"]
                        == owner["transitions"][0]["end_ns"]
                        <= p["active_start_ns"]
                        < p["active_end_ns"]
                        <= owner["transitions"][1]["begin_ns"],
                        "uncovered retained phase",
                    )
                    reuse += 1
                else:
                    entry, release = p["transitions"]
                    check(
                        entry["targets"][me] == f
                        and me in entry["changed"]
                        and entry["lock_writes"] == len(entry["changed"])
                        and release["targets"][me] == 0
                        and me in release["changed"]
                        and release["lock_writes"] == 0
                        and entry["end_ns"] <= release["begin_ns"],
                        "unmatched physical clock pair",
                    )
                    hw += 1
                    owner = p
        check(j["lock_writes"] == hw and j["clock_writes"] == 2 * hw, "changed ranks")
        check(reuse == j["retained_rank_phases"] and seen == hw + reuse, "reuse count")
        issued += hw
        retained += reuse
        active += seen
    check(
        windows == active == issued + retained
        and totals["lock_writes"] == issued
        and totals["clock_writes"] == 2 * issued
        and totals["retained_rank_phases"] == retained,
        "physical locks and retained windows",
    )
    return dict(
        requested_rank_phases=requested,
        retained_rank_phases=retained,
        issued_locks=issued,
        issued_releases=issued,
        covered_rank_phases=active,
    )


def wait_trace(j, ops, trial):
    """Separate a delayed lock from a delayed return before the next phase."""
    waits = []
    for rank in j["ranks"]:
        phases = rank["phases"]
        for idx, p in enumerate(phases):
            if p["target_mhz"] or p["reset_ms"] or p["cw_wait_ms"]:
                waits.append(
                    dict(
                        rank=rank["rank"],
                        task=p["index"],
                        mhz=p["target_mhz"],
                        next_task=phases[idx + 1]["index"]
                        if idx + 1 < len(phases)
                        else None,
                        enter_wait_ms=p["cw_wait_ms"],
                        release_wait_ms=p["reset_ms"],
                        observed_mhz=p["sm_mhz_end"],
                        active_ms=p["active_ms"],
                    )
                )
    rows = []
    for v in ops:
        key = "entry_ms" if v["lock_writes"] else "release_ms"
        price = trial[key][str(v["clock_writes"])]
        check(
            price is not None and price >= 15 and v["duration_ms"] > 0, "disabled edge"
        )
        rows.append(
            dict(
                task=v["phase_id"][-1],
                kind=key,
                ranks=v["changed"],
                service_ms=v["duration_ms"],
                charge_ms=price,
                exceeds_median_price=v["duration_ms"] > price,
            )
        )
    check(
        math.isclose(
            sum(w["enter_wait_ms"] + w["release_wait_ms"] for w in waits),
            j["cw_wait_ms"],
        )
        and math.isclose(
            max(
                (max(w["enter_wait_ms"], w["release_wait_ms"]) for w in waits),
                default=0,
            ),
            j["cw_wait_max_ms"],
        ),
        "lost exposed wait",
    )
    return dict(edge_service=rows, edge_waits=waits)


def service(samples):
    return dict(
        count=len(samples),
        total_ms=math.fsum(samples),
        median_ms=median(samples) if samples else None,
        maximum_ms=max(samples, default=None),
    )


def analyze(n):
    leaf = ROOT / "docs/research/checks/cs114" / f"205-{n}"
    raw = ROOT / "results" / EXP / f"run-{n}/artifacts/outputs"
    trial = load(leaf / "cell.json")
    video = trial["framework"] == "Arachne"
    trace = raw / ("replay/ranks.jsonl" if video else "iter_progress.jsonl")
    rows = lines(trace)
    measured = [
        r
        for r in rows
        if (r["iter"] >= 10 if video else r["kind"] == "iteration" and r["index"] >= 10)
    ]
    d49 = load(leaf.parent / f"by-rank/{n}.json")
    check(
        d49["journal_sha256"] == digest(trace.read_bytes())
        and d49["receipt_sha256"] == digest((leaf / "cell.json").read_bytes()),
        "evidence drift",
    )
    with (leaf / "rank_windows.csv").open() as fp:
        readbacks = list(csv.DictReader(fp))
    with (leaf / "iterations.csv").open() as fp:
        inputs = {(r["arm"], int(r["index"])): r for r in csv.DictReader(fp)}
    check(len(inputs) == len(measured) == 250, "expected 5x50")
    names = list(trial["arms"])
    result = {}
    for pos, (name, q) in enumerate(trial["arms"].items()):
        ref = names[1] if pos >= 3 else names[0]
        selected = [j for j in measured if j["arm"] == name]
        check(
            [x["iter" if video else "index"] for x in selected] == list(range(10, 60)),
            "input IDs",
        )
        window_count = q["locked_rank_windows"]
        if video:
            counts = video_channels(selected, q, window_count)
        else:
            counts = dict(
                requested_rank_phases=sum(
                    bool(x) for j in selected for x in j["planned"]
                ),
                retained_rank_phases=0,
                issued_locks=q["lock_writes"],
                issued_releases=q["clock_writes"] - q["lock_writes"],
                covered_rank_phases=window_count,
            )
            check(
                counts["issued_locks"] == counts["issued_releases"] == window_count,
                "text resets",
            )
        locked = [r for r in readbacks if r["arm"] == name and int(r["mhz"])]
        check(len(locked) == window_count, "coverage")
        hits = sum(int(r["within30"]) for r in locked)
        samples = sum(int(r["n"]) for r in locked)
        valid = sum(int(r["within30"]) > 0 for r in locked)
        check(valid == q["confirmed_windows"] and 0 <= hits <= samples, "hit count")
        per = []
        entry, release = [], []
        for i, j in enumerate(selected, 10):
            row, base = inputs[name, i], inputs[ref, i]
            ops = (
                [
                    v
                    for r in j["ranks"]
                    for p in r["phases"]
                    for v in p["transitions"]
                    if r["rank"] == v["rank"]
                ]
                if video
                else [
                    v
                    for v in (j["receipt"], j["terminal_reset"])
                    if v and v["clock_writes"]
                ]
            )
            check(
                sum(t["clock_writes"] for t in ops) == int(float(row["clock_writes"])),
                "physical writes",
            )
            for t in ops:
                (entry if t["lock_writes"] else release).append(t["duration_ms"])
            observed = [r for r in locked if int(r["iteration"]) == i]
            events = j["feedback"]
            diffs = {
                k: float(row[k]) - float(base[k]) for k in ("T_s", "E_j", "B_gpu_s")
            }
            per.append(
                dict(
                    index=i,
                    position=int(row["position"]),
                    delta_vs_reference=diffs,
                    actual_writes=int(float(row["clock_writes"])),
                    exposed_max_ms=float(row["max_wait_ms"]),
                    request_count=j["planned_gangs"]
                    if video
                    else sum(bool(f) for f in j["planned"]),
                    lock_rank_windows=len(observed),
                    retained_rank_phases=j.get("retained_rank_phases", 0),
                    hits=sum(int(r["within30"]) for r in observed),
                    samples=sum(int(r["n"]) for r in observed),
                    reset_spill_ms=j.get("reset_spill_ms") if video else None,
                    **(wait_trace(j, ops, trial) if video else {}),
                    decisions=[
                        {
                            k: v
                            for k, v in e.items()
                            if k
                            in (
                                "index",
                                "rank",
                                "reason",
                                "action",
                                "critical",
                                "slack_ms",
                                "overshoot",
                                "rollback",
                                "veto",
                                "next_mhz",
                            )
                        }
                        for e in events
                    ],
                )
            )
        check(
            len(entry) + len(release) == d49["arms"][name]["controller_vectors"]
            and math.isclose(
                math.fsum(entry + release), d49["arms"][name]["controller_sum_ms"]
            ),
            "service totals",
        )
        check(
            q["feedback_evals"] == sum(len(r["decisions"]) for r in per),
            "decision counts",
        )
        vetoes = q["rollbacks_or_vetoes"] - q["rollbacks"]
        check(0 <= vetoes <= q["feedback_evals"], "veto count")
        cuts = {}
        for group in ("requested", "applied", "without_commands", "all"):
            subset = [
                p
                for p in per
                if {
                    "requested": p["request_count"],
                    "applied": p["actual_writes"],
                    "without_commands": not p["actual_writes"],
                    "all": True,
                }[group]
            ]
            cuts[group] = dict(
                n=len(subset),
                indices=[q["index"] for q in subset],
                delta={
                    k: math.fsum(p["delta_vs_reference"][k] for p in subset)
                    for k in ("T_s", "E_j", "B_gpu_s")
                }
                if subset
                else None,
            )
        check(cuts["applied"]["n"] + cuts["without_commands"]["n"] == 50, "partition")
        result[name] = dict(
            **counts,
            reference=ref,
            hits=hits,
            samples=samples,
            hit_fraction=hits / samples if samples else None,
            windows_with_match=valid,
            entry_service=service(entry),
            release_service=service(release),
            vetoes_excluding_rollbacks=vetoes,
            rollbacks=q["rollbacks"],
            dispositions=q["disposition"],
            cuts=cuts,
            inputs=per,
        )
    return dict(
        run=n,
        code_sha=trial["code_sha"],
        plan_sha256=trial["plan_sha256"],
        journal_sha256=d49["journal_sha256"],
        receipt_sha256=d49["receipt_sha256"],
        definition="Post-ack SM samples within 30 MHz during the rank's compute window. "
        "A vector contributes service once. Hardware writes count changed ranks. "
        "Arachne request counts use gangs and FlexSP uses rank iterations. "
        "Input cuts are descriptive and do not select the population for any gate.",
        arms=result,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, analyze(args.run))

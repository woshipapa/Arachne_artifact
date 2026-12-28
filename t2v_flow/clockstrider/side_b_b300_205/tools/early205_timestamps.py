"""Reconstruct the pre-reduction clock window. Never infer admission from the observer."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from bisect import bisect_left
import gzip
import json

from audit205_b300 import ROOT, EXP, check, digest, load, lines
from audit205_cell import write


def ms(ns):
    return round(ns / 1e6, 6)


def aggregate(rows):
    def numbers(k):
        q = [r[k] for r in rows]
        return dict(n=len(q), median=median(q) if q else None, max=max(q, default=None))

    return dict(
        rank_windows=len(rows),
        dual_probe_misses=sum(not x["both"] for x in rows),
        early_probes=sum(
            t["lag_after_ack_ms"] < x["settling_budget_ms"]
            for x in rows
            for t in x["probes"]
        ),
        in_window_observer_no_hits=sum(x["monitor"]["within30"] == 0 for x in rows),
        residence_failures=sum(not x["dwell_met"] for x in rows),
        dispatch_ms=numbers("dispatch_ms"),
        clock_call_ms=numbers("clock_call_ms"),
        reset_call_ms=numbers("reset_call_ms"),
        exposed_join_ms=numbers("wait_ms"),
        min_fanin_margin_ms=min((x["fanin_margin_ms"] for x in rows), default=None),
    )


def analyze(n, tag, plan, meter):
    registration = ROOT / "experiments" / EXP / "b300v58" / "registered" / tag
    b = load(registration / "block.json")
    check(
        b["id"] == tag and b["run"] == n and b["worker"] == "flex/replay.py",
        "wrong block",
    )
    check(digest(plan.read_bytes()) == b["plan_sha256"], "plan pin")
    schedule = load(plan)["models"][b["argv"][b["argv"].index("--model") + 1]]["cells"]
    records = schedule[b["argv"][b["argv"].index("--dataset") + 1]]
    raw = ROOT / "results" / EXP / f"run-{n}" / "artifacts/outputs"
    sensors = digest(meter.read_bytes())
    registry = ROOT / "docs/research/checks/cs114" / f"205-{n}" / "RAW_SHA256SUMS"
    check(
        f"{sensors}  outputs/nvml.jsonl.gz" in registry.read_text().splitlines(),
        "independent observer",
    )
    hw = [[] for _ in range(8)]
    with gzip.open(meter) as inp:
        check(
            json.loads(next(inp))[0:3] == ["rank", "begin_ns", "sm_mhz"],
            "unexpected meter format",
        )
        for g, t, f, mid, p, p_end, r, end in map(json.loads, inp):
            check(
                t <= mid <= p_end <= end and f > 0 and (not hw[g] or hw[g][-1][0] < t),
                "sample timing",
            )
            hw[g].append((t, end, f))
    clock = lines(raw / "clock.jsonl")
    signed = {e["end_ns"]: e for e in clock if e["changed"]}
    steps = [a for a in lines(raw / "iter_progress.jsonl") if a["kind"] == "iteration"]
    check(
        len(steps) == 300 and sum(bool(a["measured"]) for a in steps) == 250,
        "incomplete replay",
    )
    obs = []
    for a in steps:
        i, arm = a["index"], a["arm"]
        check(a["measured"] is (i >= 10), "warmup boundary")
        entry = a["receipt"]
        if not entry:
            check(not any(a["requested"]) and a["clock_writes"] == 0, "missing entry")
            continue
        window = records[i]["actions"][arm]["cap_window"]
        u = a["records"][0]["cap_observation"]
        t0 = a["records"][0]["t0_ns"]
        ack = u["ack_ns"]
        end = u["release_ns"]
        reset = a["terminal_reset"]
        check(
            signed.get(ack) == entry
            and signed.get(reset["end_ns"]) == reset
            and end == reset["begin_ns"],
            "clock journal",
        )
        settle = window["settle_ms"]
        minimum = window["min_residency_ms"]
        if "post_ack_ms" in window:
            probe_anchor = max(
                t0 + round(settle * 1e6), ack + round(window["post_ack_ms"] * 1e6)
            )
            expected = [
                (probe_anchor + round(k * minimum / 3 * 1e6), g)
                for k in (1, 2)
                for g in entry["changed"]
            ]
            check(
                [(p["due_ns"], p["rank"]) for p in u["samples"]]
                == expected[: len(u["samples"])]
                and all(
                    p["due_ns"] <= p["begin_ns"] < u["deadline_ns"]
                    for p in u["samples"]
                )
                and u["deadline_ns"] == t0 + round(window["release_ms"] * 1e6),
                "probe timing or release drift",
            )
        fanin = max(
            r["t0_ns"] + round(r["timer"]["pre_dp_ms"] * 1e6) for r in a["records"]
        )
        for g in entry["changed"]:
            target = a["requested"][g]
            check(target > 0 and target == entry["targets"][g], "target")
            readings = [
                dict(
                    lag_after_ack_ms=ms(v["begin_ns"] - ack),
                    due_from_t0_ms=ms(v["due_ns"] - t0),
                    mhz=v["sm_mhz"],
                    ok=abs(v["sm_mhz"] - target) <= 30
                    and v["end_ns"] < u["deadline_ns"],
                )
                for v in u["samples"]
                if v["rank"] == g
            ]
            samples = hw[g]
            start = bisect_left(samples, (ack,))
            stop = bisect_left(samples, (min(end, a["records"][g]["compute_end_ns"]),))
            keep = [
                q
                for q in samples[start:stop]
                if q[1] <= min(end, a["records"][g]["compute_end_ns"])
            ]
            hits = [q for q in keep if abs(q[2] - target) <= 30]
            obs.append(
                dict(
                    index=i,
                    arm=arm,
                    rank=g,
                    target=target,
                    wait_ms=a["cw_wait_ms"],
                    dispatch_ms=ms(entry["begin_ns"] - t0),
                    clock_call_ms=ms(ack - entry["begin_ns"]),
                    ack_from_t0_ms=ms(ack - t0),
                    settling_budget_ms=window.get("post_ack_ms", settle),
                    probes=readings,
                    both=len(readings) == 2 and all(t["ok"] for t in readings),
                    dwell_ms=ms(end - ack),
                    minimum_ms=minimum,
                    dwell_met=(end - ack) / 1e6 >= minimum,
                    reset_call_ms=ms(reset["end_ns"] - end),
                    fanin_margin_ms=ms(fanin - reset["end_ns"]),
                    monitor=dict(
                        n=len(keep),
                        within30=len(hits),
                        first_hit_start_after_ack_ms=ms(hits[0][0] - ack)
                        if hits
                        else None,
                    ),
                )
            )
    check(2 * len(obs) == sum(a["clock_writes"] for a in steps), "clock window count")
    return dict(
        run=n,
        tag=tag,
        worker_sha=load(raw / "details.json")["sha"],
        plan_sha256=b["plan_sha256"],
        observer_sha256=sensors,
        description="Timing diagnosis only. The external stream cannot replace either preregistered probe. Multiple ranks can share a single clock transaction. A first hit gives a sampled time, not the exact settling time.",
        warmup=aggregate([x for x in obs if x["index"] < 10]),
        measured=aggregate([x for x in obs if x["index"] >= 10]),
        rank_windows=obs,
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("run", type=int)
    p.add_argument("tag")
    for arg in ("meter", "out", "plan"):
        p.add_argument("--" + arg, type=Path, required=True)
    data = p.parse_args()
    report = analyze(data.run, data.tag, data.plan, data.meter)
    write(data.out, report)
    print(report["measured"])

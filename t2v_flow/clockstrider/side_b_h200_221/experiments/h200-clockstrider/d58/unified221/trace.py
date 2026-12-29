"""Offline reconstruction from raw rank-local endpoints and telemetry, without fitting."""

import gzip
import json
import math
import statistics
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy

from package58 import EXP
from register import filehash, read
from plan58 import base_dir, committed, root
from site58 import matched
from unified221.clock import inspect_writes
from unified221.edge import enabled as has_edge
from unified221.feedback import Feedback, counters
from unified221.plans import control
from unified221.preflight import sealed
from unified221.program import Program
from unified221.receipt import measure
from unified221.replay import inputs, progress, validate


def verify(got, want, where=""):
    """Numbers in ns and mJ must be exact, including above the FP64 mantissa limit."""
    if isinstance(want, (tuple, list)):
        assert isinstance(got, (list, tuple)) and len(got) == len(want), where
        for i, (x, y) in enumerate(zip(got, want, strict=True)):
            verify(x, y, f"{where}[{i}]")
    elif isinstance(want, dict):
        assert got.keys() == want.keys(), (where, got.keys() ^ want.keys())
        for key, expected in want.items():
            verify(got[key], expected, f"{where}.{key}")
    elif isinstance(want, float):
        assert isinstance(got, (int, float)) and math.isfinite(got)
        assert math.isclose(got, want, rel_tol=2e-13, abs_tol=1e-12), (where, got, want)
    else:
        assert type(got) is type(want) and got == want, (where, got, want)


def meter(rec, lane, seq):
    assert lane["i"] == rec["i"] == seq
    a, b = rec["a"], rec["b"]
    assert rec["pre"] <= a < b <= rec["post"]
    assert [a - rec["pre"], rec["post"] - b] == lane["meter_ns"]
    assert (lane["a"], lane["b"], lane["ns"]) == (a, b, b - a)
    assert lane["mj"] == rec["e1"] - rec["e0"] >= 0
    samples = [x for x in rec["points"] if a <= x[0] <= b]
    assert all(x[0] <= y[0] for x, y in zip(samples, samples[1:]))
    assert lane["n"] == len(samples)
    assert lane["c4"] == sum(bool(x[3] & 4) for x in samples)
    assert lane["max_w"] == max((x[2] for x in samples), default=0) / 1000
    verify(lane["sm"], statistics.mean(x[1] for x in samples) if samples else None)
    verify(
        lane["mean_w"],
        statistics.mean(x[2] for x in samples) / 1000 if samples else None,
    )
    before = deepcopy(lane["writes"])
    assert inspect_writes(lane, samples) == lane["clock_anomalies"]
    assert lane["writes"] == before
    for v in lane["phases"]:
        assert a <= v["start"] < v["end"] <= b
        observed = [x for x in samples if v["start"] <= x[0] <= v["end"]]
        assert v["samples"] == len(observed)
        assert v["observed"] == (
            sum(abs(x[1] - v["target"]) <= 15 for x in observed) if v["target"] else 0
        )
        verify(
            v["mean_sm_mhz"],
            math.fsum(x[1] for x in observed) / len(observed) if observed else None,
        )
    return sum(p[2] > 700000 for p in samples)


def evidence(rows, tasks, targets, fb, plan, arm, enabled):
    flags = plan.get("mechanisms", {})
    eligible = enabled and plan["domain"] != "balanced"
    for r in rows:
        rank = r["rank"]
        prog = Program(
            tasks,
            targets,
            rank,
            fb,
            plan["provenance"]["wait_w"],
            eligible,
            bridge=flags.get("bridge", True),
            tail=flags.get("tail", True),
        )
        assert prog.local == [p["i"] for p in r["phases"]]
        if not eligible:
            assert not r["writes"] and not any(p.get("park") for p in r["parking"])
        for p in r["phases"]:
            i = p["i"]
            assert prog.targets[i] == p["target"] and prog.actions.get(i) == p.get(
                "bridge_action"
            )
            calls = [v for v in r["writes"] if v["phase"] == str(i)]
            assert len(calls) == int(p["submitted"])
            if calls:
                assert calls[0]["target"] == p["target"]
                assert p["start"] <= calls[0]["submitted"] <= p["end"]
            expected_marker = (
                has_edge(plan) and bool(p.get("gradient")) and i == prog.local[-1]
            )
            assert ("release_edge" in p) == expected_marker
            if expected_marker:
                from unified221 import byte_edge

                mark = p["release_edge"]
                policy = plan["chronology"]["release_edge"]
                assert ("byte_edge" in mark) == (policy["mode"] == byte_edge.MODE)
                if "byte_edge" in mark:
                    byte_edge.verify_copy(mark, p["gradient"])
            if p.get("gradient"):
                g = p["gradient"]
                width = len(tasks[i]["gpus"])
                assert g["a2a_calls"] == (0 if width == 1 else 6 * plan["geometry"][0])
        for e in r["parking"]:
            if e["park"]:
                assert e["park_mhz"] == 900 and e["net_saved_j"] > e["switch_j"]
                if fb.min_park:
                    from unified221.edge import verify_park

                    verify_park(e)
                else:
                    assert e["predicted_wait_ms"] - e["restore_after_ms"] >= 80 - 1e-6
        for cmd in r["writes"]:
            if cmd["phase"].startswith("upshift-"):
                i = int(cmd["phase"].split("-")[1])
                j = prog.local.index(i) + 1
                assert not cmd["target"] and prog.targets[i] > 0
                assert j == len(prog.local) or not prog.targets[prog.local[j]]
        if plan["kind"] == "video":
            assert not r["ring_ms"]
            p = r["transport"]["pool_stats"]
            assert p["in_use"] == p["fallbacks"] == p["evictions"] == 0
            assert p["allocations"] == p["registered"]


def replay_rows(plan, progress_rows, streams, ranklog):
    """Re-run only the CPU decisions and accounting in their original order."""
    orders = validate(plan)
    arms = plan["arms"]
    assert control(plan["records"]) == plan["control"]
    history = {k: {} for k in arms}
    controllers = {k: Feedback.for_plan(plan) for k in arms}
    measured = []
    diagnostics = []
    times = []
    pools = set()
    last = [None] * plan["world"]
    previous_post = [None] * plan["world"]
    seq = 0
    totals = {arm: Counter() for arm in arms}
    for i, (record, order) in enumerate(zip(plan["records"], orders, strict=True)):
        source = record["source"]
        warm = i < 10
        flops = set()
        for position, arm in enumerate(order):
            entry = progress_rows[seq]
            audit = json.loads(next(ranklog))
            raw = audit["raw"]
            assert len(raw) == plan["world"]
            for z in (entry, audit):
                assert (z["iter"], z["position"], z["arm"], z["warmup"]) == (
                    i,
                    position,
                    arm,
                    warm,
                )
            tasks, requested, enabled = inputs(arm, record)
            assert audit["requested"] == requested
            closed = enabled and arm == "L2-full"
            fb = controllers[arm]
            if closed:
                targets, stats, choices = fb.choose(
                    tasks, requested, i, balanced=plan["domain"] == "balanced"
                )
            else:
                targets, stats, choices = list(requested), counters(), []
            assert audit["targets"] == targets == entry["targets_mhz"]
            verify(audit["choices"], choices, "choices")
            evidence(raw, tasks, targets, fb, plan, arm, enabled)
            if plan["kind"] == "video":
                pools.add(tuple(r["transport"]["psm_count"] for r in raw))
            same_arm = totals[arm]
            faults = []
            event_times = []
            for j, (stream, r) in enumerate(zip(streams, raw, strict=True)):
                assert j == r["rank"]
                met = json.loads(next(stream))
                above = meter(met, r, seq)
                if seq:
                    assert previous_post[j] <= met["pre"] and last[j] <= met["e0"]
                previous_post[j] = met["post"]
                last[j] = met["e1"]
                assert "d49_ns" in r and sum(r["d49_ns"].values()) == entry["wall_ns"]
                if not warm:
                    same_arm.update(
                        dict(over_cap_samples=above, c4_samples=r["c4"], count=r["n"])
                    )
                    same_arm["hit_span_ns"] += sum(
                        w.get("hit_span_ns", 0) for w in r["writes"]
                    )
                    same_arm["reset_after_arrival"] += sum(
                        int(
                            p.get("park", False)
                            and r["writes"][p["release_index"]]["end"]
                            > p.get("arrived_ns", 0)
                        )
                        for p in r["parking"]
                    )
                if (
                    r["clock_anomalies"]
                    or not r["n"]
                    or not r["mj"]
                    or any(p["target"] and not p["observed"] for p in r["phases"])
                ):
                    faults.append(
                        dict(
                            rank=j,
                            anomalies=r["clock_anomalies"],
                            writes=r["writes"],
                            parks=r["parking"],
                            t0=r["a"],
                            t1=r["b"],
                            phase_misses=[
                                p["i"]
                                for p in r["phases"]
                                if p["target"] and not p["observed"]
                            ],
                        )
                    )
                for w in r["writes"]:
                    assert w["queue_ns"] >= 0 and w["call_ns"] > 0
                    event_times.append(
                        (j, w["queue_ns"], w["call_ns"], w["end"] - r["b"])
                    )
            exact = measure(plan, source, tasks, targets, raw, arm)
            updates = fb.observe(tasks, targets, raw, i, stats) if closed else []
            verify(audit["updates"], updates, "phase updates")
            assert exact["FLOP_r"] == 1.0
            flops.add(exact["logical_flops"])
            exact.update(
                stats,
                iter=i,
                position=position,
                measured_iter=None if warm else i - 10,
                warmup=warm,
                arm=arm,
                changed=record["changed"] and arm in ("L1", "L2-open", "L2-full"),
                cell=plan["model"] + "/" + plan["domain"],
                planned_locks=sum(bool(x) for x in requested),
                actual_locks=sum(bool(x) for x in targets),
            )
            if not warm:
                history[arm][i] = exact
                exact.update(progress(history, i, arm, arms[0]))
                if position == len(order) - 1:
                    exact["complete_input_delta_pct"] = {
                        k: progress(history, i, k, arms[0])["cumulative_delta_pct"]
                        for k in arms
                    }
                measured.append(exact)
            verify(entry, exact, f"window {seq}")
            if faults or exact["anomaly_flag"]:
                diagnostics.append(
                    dict(
                        row=seq + 1,
                        arm=arm,
                        iter=i,
                        measured=not warm,
                        anomalies=exact["anomalies"],
                        ranks=faults,
                    )
                )
            times.append(
                dict(
                    row=seq + 1,
                    iter=i,
                    arm=arm,
                    warmup=warm,
                    queue_max_ns=max((v[1] for v in event_times), default=0),
                    call_max_ns=max((v[2] for v in event_times), default=0),
                    late=sum(v[3] > 0 for v in event_times),
                    slow_queue=sum(v[1] > 5_000_000 for v in event_times),
                )
            )
            seq += 1
        assert len(flops) == 1
    assert not ranklog.readline() and all(not s.readline() for s in streams)
    assert seq == len(progress_rows) == len(arms) * 60
    assert len(measured) == len(arms) * 50 and all(
        len(v) == 50 for v in history.values()
    )
    return measured, diagnostics, times, pools, totals


def audit(raw):
    rec = read(raw / "receipt.json")
    spec = root() / rec["plan"]
    proof = sealed(spec)
    assert rec["process_pass"] and proof["sha"] == rec["plan_sha256"]
    plan = read(spec)
    identity = matched(raw, plan)
    sites = [raw / k / EXP for k in rec["sites"]]
    base = sites[0]
    from unified221 import peer_liveness

    if peer_liveness.enabled(plan):
        assert not any(list(s.glob("failure-rank-*.json")) for s in sites)
        peer_liveness.confirm(
            read(base / "peer-before.json"),
            read(base / "peer-after.json"),
            2 if plan["kind"] == "video" else 1,
        )
    result = read(base / "result.json")
    assert result["code"] == read(base / "source.json")
    assert result["world"] == plan["world"]
    assert result["code"]["code"] == rec["code"] and result["plan"] == proof["sha"]
    assert result["code"]["plan"] == proof["sha"]
    assert rec["package"] == filehash(raw / "PACKAGE.SHA256SUMS")
    for p in sites:
        final = read(p / "loaded-post.json")
        assert len(final) == plan["world"] and all(
            not z["spare"] and max(z["sm"]) > max(plan["clocks"]) for z in final
        )
        assert all(
            not any(x["foreign"])
            for x in map(json.loads, (p / "watch.jsonl").read_bytes().splitlines())
        )
    shape = None
    if plan["kind"] == "flex":
        from primes58 import audit as priming

        shape = priming(plan, sites)
    from unified221.revision import oracle_path

    oracle = oracle_path(base_dir(), plan)
    committed(oracle)
    score = read(oracle)
    assert score["plan"] == proof.get("fit_manifest", proof["manifest"])
    log = [
        json.loads(row)
        for row in (base / "iter_progress.jsonl").read_bytes().splitlines()
    ]
    with ExitStack() as stack:

        def reader(path):
            return stack.enter_context(gzip.open(path, "rb"))

        files = [
            reader(sites[j // 8] / f"telemetry-{j:02d}.jsonl.gz")
            for j in range(plan["world"])
        ]
        rows, diag, times, pools, totals = replay_rows(
            plan, log, files, reader(base / "rank-audit.jsonl.gz")
        )
    assert rows == result["rows"]
    arrays = read(base / "measured-arrays.json")
    assert set(arrays) == set(plan["arms"])
    for k, v in arrays.items():
        xs = [r for r in rows if r["arm"] == k]
        verify(
            v,
            dict(
                iter_ts=[x["wall_ns"] / 1e9 for x in xs],
                iter_es=[x["board_mj"] / 1e3 for x in xs],
                sm_mhz=[x["sm_mhz"] for x in xs],
                cw_wait_ms=[x["cw_wait_ms"] for x in xs],
                **{"0x4": [x["c4_frac"] for x in xs]},
            ),
        )
    stable = True
    capacities = []
    if plan["kind"] == "video":
        item = read(base / "pool-admission.json")
        for site, p in enumerate(sites):
            capacity = sum(z["capacity"] for z in item[site * 8 : site * 8 + 8])
            capacities.append(capacity)
            watch = list(map(json.loads, (p / "watch.jsonl").read_bytes().splitlines()))
            stable &= all(x["psm_count"] <= capacity for x in watch)
        stable &= pools == {tuple(n for n in capacities for j in range(8))}
    return (
        dict(
            name=raw.name,
            scheme=plan["scheme"],
            model=plan["model"],
            domain=plan["domain"],
            control=plan["control"],
            receipt=rec,
            provenance=proof,
            identity=identity,
            shape_init=shape,
            capacities=capacities,
            stable=stable,
            pools=sorted(pools),
            scores=score["errors"],
            arrays_sha=filehash(base / "measured-arrays.json"),
            progress_sha=filehash(base / "iter_progress.jsonl"),
            rank_sha=filehash(base / "rank-audit.jsonl.gz"),
            measured=len(rows),
            warmup=len(log) - len(rows),
            telemetry_windows=len(log) * plan["world"],
            totals=totals,
        ),
        rows,
        diag,
        times,
    )

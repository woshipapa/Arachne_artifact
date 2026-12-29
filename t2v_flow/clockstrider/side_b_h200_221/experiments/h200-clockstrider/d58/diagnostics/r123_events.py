"""Reconcile an immutable prefix or a completed R123 run without inventing samples.

This is an independent timing and decision audit. A diagnostic prefix omits
individual NVML points and cannot establish a block result. Only a full
unified221.trace.audit can establish the power, post-reset and sample checks.
"""

from collections import Counter
import gzip
import json
from pathlib import Path
import sys

from package58 import EXP
from plan58 import base_dir, check_list, committed, root, seal
from register import filehash, read, write
from unified221.feedback import Feedback, counters
from unified221.preflight import sealed
from unified221.receipt import measure
from unified221.replay import validate, inputs
from unified221.trace import evidence, verify


def commands(r):
    """Split enqueue latency into previous same-device activity and residual."""
    last = None
    for cmd in r["writes"]:
        t, a, b = cmd["submitted"], cmd["start"], cmd["end"]
        assert r["a"] <= t <= a <= b
        assert cmd["queue_ns"] == a - t and cmd["call_ns"] == b - a
        if last:
            assert last["end"] <= a and last["submitted"] <= t
        busy = 0 if last is None else max(0, last["end"] - t)
        assert 0 <= busy <= a - t
        yield dict(
            phase=cmd["phase"],
            target=cmd["target"],
            previous=last["phase"] if last else None,
            queue_ns=a - t,
            call_ns=b - a,
            previous_in_flight_ns=busy,
            remaining_queue_ns=a - t - busy,
            lead_ns=r["b"] - t,
            completion_minus_t1_ns=b - r["b"],
            late_release=not cmd["target"] and b > r["b"],
            queue_gt5=a - t > 5_000_000,
            physical_hits=cmd.get("hits"),
            hit_span_ns=cmd.get("hit_span_ns"),
        )
        last = cmd


def parks(r):
    for q in r["parking"]:
        if not q["park"]:
            continue
        last = r["writes"][q["release_index"]]
        assert last["target"] == 0 and last["phase"] == "park-release-" + q["trigger"]
        assert q["deadline_ns"] == q["start_ns"] + int(
            q["restore_after_ms"] / 1000 * 1e9
        )
        # A tail notification is logged after board.stop. For measurement
        # coverage the earlier board endpoint always takes precedence.
        arrival = q.get("arrived_ns")
        endpoint = r["b"] if arrival is None else min(arrival, r["b"])
        available = endpoint - q["start_ns"]
        yield dict(
            label=q["label"],
            trigger=q["trigger"],
            predicted_ns=round(1e6 * q["predicted_wait_ms"]),
            observed_ns=available,
            notification_minus_t1_ns=None if arrival is None else arrival - r["b"],
            arrived_before_deadline_ns=q["deadline_ns"] - endpoint,
            dispatch_minus_deadline_ns=last["submitted"] - q["deadline_ns"],
            completion_minus_endpoint_ns=last["end"] - endpoint,
            arrival_unknown=arrival is None,
            late_or_missing=arrival is None or last["end"] > endpoint,
        )


def audit(path, log, ranklog):
    proof = sealed(path)
    plan = read(path)
    order = validate(plan)
    assert len(log) == len(ranklog) and 0 < len(log) <= len(order) * len(plan["arms"])
    feedback = Feedback.for_plan(plan)
    controls = Counter()
    support = Counter()
    attempts = []
    waits = []
    incidents = []
    input_work = {}
    for line, (r, s) in enumerate(zip(log, ranklog, strict=True), 1):
        v, x = json.loads(r), json.loads(s)
        i, j = divmod(line - 1, len(plan["arms"]))
        arm = order[i][j]
        for rec in (x, v):
            assert (rec["arm"], rec["iter"], rec["position"], rec["warmup"]) == (
                arm,
                i,
                j,
                i < 10,
            )
        raw = x["raw"]
        assert [r["rank"] for r in raw] == list(range(plan["world"]))
        row = plan["records"][i]
        tasks, requested, enabled = inputs(arm, row)
        assert requested == x["requested"]
        closed = arm == "L2-full" and enabled
        if closed:
            targets, counts, choices = feedback.choose(
                tasks, requested, i, balanced=plan["domain"] == "balanced"
            )
        else:
            targets, counts, choices = requested, counters(), []
        assert targets == x["targets"] == v["targets_mhz"]
        verify(x["choices"], choices)
        evidence(raw, tasks, targets, feedback, plan, arm, enabled)
        predicted = measure(plan, row["source"], tasks, targets, raw, arm)
        assert v["FLOP_r"] == 1.0
        assert input_work.setdefault(i, v["logical_flops"]) == v["logical_flops"]
        verify({k: v[k] for k in predicted}, predicted)
        observed = feedback.observe(tasks, targets, raw, i, counts) if closed else []
        verify(x["updates"], observed)
        verify({k: v[k] for k in counts}, counts)
        if i >= 10:
            controls.update(counts)
        for lane in raw:
            ident = dict(window=line, rank=lane["rank"], arm=arm, warmup=i < 10)
            for q in commands(lane):
                attempts.append(dict(**ident, **q))
                if q["target"] and not i < 10:
                    support[
                        arm,
                        q["target"],
                        "parking" if q["phase"].startswith("park-") else "compute",
                    ] += 1
            for q in parks(lane):
                waits.append(dict(**ident, **q))
        if v["anomaly_flag"]:
            incidents.append(dict(window=line, arm=arm, anomalies=v["anomalies"]))
    slow = [x for x in attempts if x["queue_gt5"]]
    delay = [x for x in attempts if x["late_release"]]
    problems = [x for x in waits if x["late_or_missing"]]
    assert sum(x["target"] > 0 for x in attempts) == sum(support.values())
    assert sum(
        x["phase"].startswith("park-") and x["target"] > 0 for x in attempts
    ) == len(waits)
    return (
        dict(
            application=proof["sha"],
            manifest=proof["manifest"],
            diagnostic_only=True,
            individual_samples_checked=False,
            windows=len(log),
            rank_windows=len(log) * plan["world"],
            full_inputs=len(log) // len(plan["arms"]),
            feedback=dict(controls),
            incidents=incidents,
            writes=sum(support.values()),
            by_target=[
                dict(arm=k[0], mhz=k[1], kind=k[2], count=v)
                for k, v in sorted(support.items())
            ],
            overlaps=sum(x["previous_in_flight_ns"] > 0 for x in slow),
            slow_queues=len(slow),
            late_releases=len(delay),
            parks=len(waits),
            late_or_missing_parks=len(problems),
        ),
        attempts,
        waits,
    )


def evidence_prefix(name, path, length=None):
    folder = base_dir()
    if length:
        source = folder / "snapshots" / (name + "-" + str(length))
        data = source
        key = source.name
    else:
        source = folder / "raw" / name
        rec = read(source / "receipt.json")
        assert path == root() / rec["plan"] and rec["process_pass"]
        data = source / sorted(rec["sites"])[0] / EXP
        key = name
    check_list(source)
    original = committed(source / "SHA256SUMS")
    log = (data / "iter_progress.jsonl").read_bytes().splitlines(keepends=True)
    with gzip.open(data / "rank-audit.jsonl.gz") as f:
        ranklog = f.readlines()
    assert all(row.endswith(b"\n") for row in log + ranklog)
    if length:
        assert len(log) == length
    else:
        assert len(log) == 60 * len(read(path)["arms"])
    previous = {}
    for v in (folder / "snapshots").glob(name + "-[0-9]*"):
        n = int(v.name.removeprefix(name + "-"))
        if n >= len(log):
            continue
        check_list(v)
        assert (v / "iter_progress.jsonl").read_bytes() == b"".join(log[:n])
        with gzip.open(v / "rank-audit.jsonl.gz") as f:
            assert f.read() == b"".join(ranklog[:n])
        previous[str(n)] = filehash(v / "SHA256SUMS")
    facts, events, parking = audit(path, log, ranklog)
    dest = folder / "r123-events" / key
    dest.mkdir(parents=True)
    write(
        dest / "counts.json", dict(**facts, source=original, matched_prefixes=previous)
    )
    write(dest / "commands.json", events)
    write(dest / "parking.json", parking)
    seal(dest)
    print({k: v for k, v in facts.items() if isinstance(v, int)})


if __name__ == "__main__":
    name, plan, *target = sys.argv[1:]
    evidence_prefix(name, Path(plan).resolve(), int(target[0]) if target else None)

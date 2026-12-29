"""Two- and five-arm execution with counterbalanced, paired monitoring."""

from collections import Counter
from contextlib import ExitStack
from math import fsum

from io58 import Journal, touch
from register import ARMS, write
from unified221 import VERSION
from unified221.clock import inspect_writes
from unified221.feedback import Feedback, counters
from unified221.megatron_uniform_l2_portable_r123 import abba_order
from unified221.program import Program
from unified221.receipt import measure
from order58 import abba


def validate(plan):
    from unified221.revision import check_application

    check_application(plan)
    assert plan["unified"] == VERSION and plan["scheme"] in ("five", "megatron")
    assert (
        plan["control"]["baseline_targets"]
        == plan["control"]["baseline_locked_points"]
        == 0
    )
    two = plan["scheme"] == "megatron"
    arms = list(abba_order(0)) if two else list(ARMS)
    assert plan["arms"] == arms
    orders = (
        [list(abba_order(i)) for n in (10, 50) for i in range(n)] if two else abba()
    )
    assert orders == plan["chronology"]["schedule"]
    assert all(
        set(Counter(col).values()) == {50 // len(arms)}
        for col in zip(*orders[10:], strict=True)
    )
    assert len(plan["records"]) == len(orders) == 60
    for i, r in enumerate(plan["records"]):
        assert r["source"]["index"] == i and r["source"]["warmup"] is (i < 10)
        for path in ("base", "l1"):
            b = r[path]
            assert all(t["args"].get("target_sm_mhz", 0) == 0 for t in b["tasks"])
            if i < 10 or plan["domain"] == "balanced":
                assert not any(b["targets"])
            if two:
                assert not r["changed"]
                for t, q in zip(b["tasks"], r["base"]["tasks"], strict=True):
                    assert t["gpus"] == q["gpus"] and t["name"] == q["name"]
                    assert t["gpus"] in plan["uniform"]["groups"]
    return orders


def inputs(arm, row):
    if arm in ("Base", "L2-only", "Megatron_Boost", "Megatron_L2_DVFS"):
        path = row["base"]
    elif arm in ("L1", "L2-open", "L2-full"):
        path = row["l1"]
    else:
        raise KeyError(arm)
    enabled = (
        arm not in ("Base", "L1", "Megatron_Boost") and not row["source"]["warmup"]
    )
    return (
        path["tasks"],
        list(path["targets"]) if enabled else [0] * len(path["tasks"]),
        enabled,
    )


def progress(history, index, arm, reference):
    from replay58 import ratios

    pairs = sorted(history[reference].keys() & history[arm].keys())
    if not pairs:
        return dict(paired_inputs=0, cumulative_delta_pct=None)
    assert pairs == list(range(10, 10 + len(pairs))) and pairs[-1] <= index

    def total(tag):
        return {
            k: fsum(history[tag][j][k] for j in pairs)
            for k in ("T_iter_ms", "E_iter_j", "B_gpu_s")
        }

    return dict(
        paired_inputs=len(pairs),
        cumulative_delta_pct=ratios(total(arm), total(reference)),
    )


def perform(plan, engine, source, tasks, program, clock, board, gather):
    import torch
    import torch.distributed as dist
    from comm58 import log_offset
    from unified221 import steps

    clock.begin()
    touch()
    engine.prepare(tasks)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    epoch = board.start()
    body = steps.flex if plan["kind"] == "flex" else steps.video
    raw = body(engine, source, tasks, program, clock, epoch)
    dist.barrier()
    raw.update(board.stop())
    if plan["kind"] == "video":
        clock.arrive("tail")
    raw["nccl_log"] = log_offset()
    raw["writes"] = clock.drain()
    assert not clock.requested
    raw.update(
        parking=clock.decisions,
        upshifts=program.lookahead,
        peak=torch.cuda.max_memory_allocated(),
        reserved=torch.cuda.max_memory_reserved(),
    )
    raw["clock_anomalies"] = inspect_writes(raw, board.last_points)
    engine.finish(raw)
    for x in raw["phases"]:
        pts = [p for p in board.last_points if x["start"] <= p[0] <= x["end"]]
        x["samples"] = len(pts)
        x["observed"] = (
            sum(abs(p[1] - x["target"]) <= 15 for p in pts) if x["target"] else 0
        )
        x["mean_sm_mhz"] = fsum(p[1] for p in pts) / len(pts) if pts else None
        if plan["kind"] == "flex":
            x["a2a_ms"] = raw["cuda_intervals_ms"].get("a2a_wait_ms", 0.0)
    return gather(raw)


def replay(plan, rank, device, gather, group, board, clock, log):
    from replay58 import instantiate
    from unified221 import peer_liveness

    orders = validate(plan)
    arms = plan["arms"]
    history = {a: {} for a in arms}
    is_flex = plan["kind"] == "flex"
    wait = plan["provenance"]["wait_w"]
    streams = {a: Feedback.for_plan(plan) for a in arms}
    allrows = []
    with ExitStack() as stack:
        engine = instantiate(plan, rank, device, group, gather)
        stack.callback(engine.close)
        routes = None
        minimum = 1 if is_flex else 2
        if peer_liveness.enabled(plan):
            routes = peer_liveness.audit(rank, gather, minimum)
        audit = Journal("rank-audit.jsonl.gz") if rank == 0 else None
        if audit:
            stack.callback(audit.close)
        for i, (record, line) in enumerate(zip(plan["records"], orders, strict=True)):
            source = record["source"]
            warm = i < 10
            if i == 10 and is_flex:
                from primes58 import run as prime

                prime(plan, engine, rank, clock, board, gather)
            work = set()
            for position, arm in enumerate(line):
                tasks, requested, enable = inputs(arm, record)
                fb = streams[arm]
                closed = enable and arm == "L2-full"
                balance = plan["domain"] == "balanced"
                if closed:
                    targets, stats, choices = fb.choose(
                        tasks, requested, i, balanced=balance
                    )
                else:
                    targets, stats, choices = list(requested), counters(), []
                # No arm observes a different arm's timing or telemetry.
                flags = plan.get("mechanisms", {})
                program = Program(
                    tasks,
                    targets,
                    rank,
                    fb,
                    wait,
                    enable and not balance,
                    bridge=flags.get("bridge", True),
                    tail=flags.get("tail", True),
                )
                try:
                    rows = perform(
                        plan, engine, source, tasks, program, clock, board, gather
                    )
                except BaseException as exc:
                    if routes is not None:
                        peer_liveness.failure(rank, i, position, arm, exc)
                    raise
                m = measure(plan, source, tasks, targets, rows, arm)
                work.add(m["logical_flops"])
                updates = fb.observe(tasks, targets, rows, i, stats) if closed else []
                m.update(
                    stats,
                    iter=i,
                    measured_iter=None if warm else i - 10,
                    warmup=warm,
                    position=position,
                    cell=plan["model"] + "/" + plan["domain"],
                    arm=arm,
                    changed=record["changed"] and arm in ("L1", "L2-open", "L2-full"),
                    planned_locks=sum(bool(x) for x in requested),
                    actual_locks=sum(bool(x) for x in targets),
                )
                if audit:
                    audit.push(
                        dict(
                            iter=i,
                            position=position,
                            arm=arm,
                            warmup=warm,
                            raw=rows,
                            requested=requested,
                            targets=targets,
                            choices=choices,
                            updates=updates,
                        )
                    )
                if not warm:
                    history[arm][i] = m
                    m.update(progress(history, i, arm, arms[0]))
                    if position == len(line) - 1:
                        m["complete_input_delta_pct"] = {
                            k: progress(history, i, k, arms[0])["cumulative_delta_pct"]
                            for k in arms
                        }
                    allrows.append(m)
                log(m)
            assert len(work) == 1
        if routes is not None:
            peer_liveness.audit(rank, gather, minimum, routes)
    assert len(allrows) == 50 * len(arms)
    if rank == 0:
        summary = {}
        for arm in arms:
            rows = list(history[arm].values())
            assert len(rows) == 50
            summary[arm] = dict(
                iter_ts=[r["wall_ns"] / 1e9 for r in rows],
                iter_es=[r["board_mj"] / 1000 for r in rows],
                sm_mhz=[r["sm_mhz"] for r in rows],
                cw_wait_ms=[r["cw_wait_ms"] for r in rows],
                **{"0x4": [r["c4_frac"] for r in rows]},
            )
        write("measured-arrays.json", summary)
    return allrows

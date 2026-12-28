"""Symmetric five-arm execution, asynchronous control, exact D49 receipt per iteration."""

from contextlib import ExitStack
from collections import Counter
import math
import torch
import torch.distributed as dist
from d49 import slice_lane
from io58 import Journal, telemetry, touch
from register import ARMS, CLOCKS, LANG, VIDEO, pure, write
from policy58 import action, Feedback, feedback_counts
from video_inputs import tokens
from fabric import staged
from comm58 import prime, log_offset
from order58 import order, warmup_order
import controller108
import clock_segments


def instantiate(plan, rank, device, group, gather):
    gangs = set()
    flex = plan["kind"] == "flex"
    if flex:
        from flex_replay import Flex as engine, groups_for
    else:
        assert plan["kind"] == "video"
        from video_replay import Arachne as engine
    for row in plan["records"]:
        for which in ("base", "l1"):
            tasks = row[which]["tasks"]
            if flex:
                gangs.update(groups_for(tasks, plan["world"]))
            else:
                for t in tasks:
                    pure(plan["model"], len(t["gpus"]), plan["world"])
                    gangs.add(tuple(t["gpus"]))
    groups = {}
    # Resolve communicators once, outside every arm, in the same global order.
    gangs.update((r,) for r in range(plan["world"]))
    for g in sorted(gangs):
        pg = group(g)
        groups[g] = pg
        if rank in g:
            dev = "cpu" if staged(pg) else device
            one = torch.ones(1, dtype=torch.int32, device=dev)
            dist.all_reduce(one, group=pg)
            assert one.item() == len(g)
        touch()
    dist.barrier()
    if rank == 0:
        write("communicators.json", sorted(gangs))
    prime(plan, rank, groups, device, gather)
    if "video_link" in plan.get("chronology", {}):
        from video_link import install

        install(plan, groups, rank, device, gather, group)
    return engine(plan, rank, device, groups, gather)


def work_check(plan, source, tasks, rows):
    # Count actual rank participation and recompute visits independently of the
    # input token identity. Never treat ceil padding as a new logical example.
    is_flex = plan["kind"] == "flex"
    depth, heads, dim = VIDEO[plan["model"]] if not is_flex else (0, 0, 0)
    actual, physical = 0, 0
    lengths = {}
    video = set()
    times = []
    by_task = [{} for _ in tasks]
    for r, x in enumerate(rows):
        assert r == x["rank"]
        for event in x["phases"]:
            i = event["i"]
            assert r in tasks[i]["gpus"] and r not in by_task[i]
            by_task[i][r] = event
    for t, ranks in zip(tasks, by_task, strict=True):
        assert sorted(ranks) == t["gpus"]
        times.append(max(v["end"] - v["start"] for v in ranks.values()) / 1e6)
        w = len(ranks)
        if is_flex:
            depth, d, ff, nh, kv = LANG[plan["model"]]
            assert nh % w == 0
            for v in ranks.values():
                assert (
                    v["slots"] == t["slots"]
                    and v["sp"] == w
                    and v["depth_visits"] == 2 * depth * len(t["slots"])
                )
                assert v["lengths"] == [source["lengths"][k] for k in t["slots"]]
            for k in t["slots"]:
                assert k not in lengths
                lengths[k] = source["lengths"][k]
                assert lengths[k] % w == 0
        else:
            slot = t["slot"]
            op = t["args"]["task_type"]
            s = t["shape"]
            assert source["shapes"][slot] == s and (slot, op) not in video
            video.add((slot, op))
            pure(plan["model"], w, plan["world"])
            if op == "DIT":
                local = math.ceil(tokens(s) / w)
                assert all(
                    v["local_tokens"] == local and v["depth_visits"] == 2 * depth
                    for v in ranks.values()
                )
                if "video_link" in plan.get("chronology", {}):
                    from video_link import check

                    check(plan, t, ranks)
                actual += s[0] * tokens(s) ** 2
                physical += s[0] * (local * w) ** 2
            else:
                cond = int(math.ceil(math.ceil(s[1] / 4) / w) >= 3)
                assert all(
                    v["temporal"] == cond and v["latent_bytes"] > 0
                    for v in ranks.values()
                )
    if is_flex:
        assert [lengths[i] for i in range(plan["world"])] == source["lengths"]
        total_tokens = sum(lengths.values())
        q = sum(x * x for x in lengths.values())
        assert (total_tokens, q) == (source["sum_l"], source["sum_l2"])

        def flops(a, b):
            return (
                4 * depth * (2 * a * d * (2 * d + 256 * kv + 3 * ff) + 2 * d * (a + b))
            )

        actual = physical = flops(total_tokens, q)
        expected = flops(source["sum_l"], source["sum_l2"])
    else:
        assert video == {(k, op) for k in range(4) for op in ("VAE", "DIT")}
        scale = 4 * 4 * depth * heads * dim
        actual *= scale
        physical *= scale
        expected = scale * sum(s[0] * tokens(s) ** 2 for s in source["shapes"])
    assert actual == expected and actual > 0 and min(times) > 0
    return times, dict(
        logical_flops=actual, physical_flops=physical, FLOP_r=actual / expected
    )


def measurements(plan, source, tasks, targets, rows, feedback, arm):
    times, invariants = work_check(plan, source, tasks, rows)
    wall = max(v["ns"] for v in rows)
    total = Counter()
    hits = Counter()
    writes = []
    present = 0
    for rank, r in enumerate(rows):
        a, b = r["a"], r["b"]
        assert b - a == r["ns"]
        changes = r["writes"]
        for v in r["phases"]:
            assert v["target"] == targets[v["i"]]
            if v["target"]:
                present += int(v["observed"] > 0)
        writes.extend(changes)
        controls = [
            (max(v["start"], a), min(v["end"], b))
            for v in changes
            if v["end"] > a and v["start"] < b
        ]
        cuts = slice_lane(a, b, r["events"] + [("sync", b)], controls)
        cuts["tail"] += wall - r["ns"]
        assert sum(cuts.values()) == wall
        r["d49_ns"] = cuts
        total.update(cuts)
        if "transport" in r:
            hits.update(
                {k: v for k, v in r["transport"].items() if isinstance(v, (float, int))}
            )
    assert sum(total.values()) == plan["world"] * wall
    if arm in ("Base", "L1"):
        assert not any(targets) and not writes
    if plan["kind"] == "flex" and plan["world"] == 16:
        depth, dim, ff, heads, kv = LANG[plan["model"]]
        payload = 2 * depth * (2 * dim + dim * (2 * dim + 256 * kv + 3 * ff))
        for site in (0, 8):
            traffic = [r["intersite"] for r in rows[site : site + 8]]
            assert (
                sum(x["tx"] for x in traffic)
                == sum(x["rx"] for x in traffic)
                == payload
            )
            for k, x in enumerate(traffic):
                assert x["leader"] == rows[site + k]["phases"][0]["dp_leader"]
                assert x["bytes_per_direction"] == payload == 8 * x["rx"] == 8 * x["tx"]
                assert (
                    x["channels"] == 4
                    and x["buckets"] == (payload + 2**30 - 1) // 2**30
                )
        hits["cross_site_bytes_per_direction"] = payload
    if "video_link" in plan.get("chronology", {}):
        hits["cross_site_dit_bytes_per_direction"] = sum(
            t.get("remote_bytes_per_direction", 0) for t in tasks
        )
        hits["cross_site_dit_tasks"] = sum(
            t.get("remote_bytes_per_direction", 0) > 0 for t in tasks
        )
    set_calls = sum(bool(x["target"]) for x in writes)
    continuity = (
        clock_segments.check(tasks, targets, rows, per_rank=clock_segments.latest(plan))
        if clock_segments.enabled(plan)
        else {}
    )
    if clock_segments.flex_latest(plan):
        continuity = clock_segments.flex_checks(rows)
    if not continuity:
        assert all(p.get("held_from") is None for r in rows for p in r["phases"])
    obligations = sum(len(t["gpus"]) for t, f in zip(tasks, targets, strict=True) if f)
    assert set_calls + continuity.get("held_phases", 0) == obligations
    queue_ms = max((x["queue_ns"] for x in writes), default=0.0) / 1e6
    call_ms = max((x["call_ns"] for x in writes), default=0.0) / 1e6
    E = sum(r["mj"] for r in rows) / 1e3
    status = []
    if "terminal" in plan.get("chronology", {}):
        from terminal.evidence import flags

        status.extend(flags(plan, tasks, rows))
    else:
        assert all(
            "terminal" not in p and "terminal_dwell" not in p
            for r in rows
            for p in r["phases"]
        )
    if queue_ms > 5:
        status.append("clock_queue_gt5")
    if continuity.get("slot_wait_ms", 0) > 5:
        status.append("superseded_queue_gt5")
    if clock_segments.single_slot(plan):
        assert 2 * set_calls == len(writes) + continuity["superseded_resets"]
        if any(w["end"] > r["b"] for r in rows for w in r["writes"] if not w["target"]):
            status.append("late_release")
    if any(not r["n"] or r["mj"] <= 0 for r in rows):
        status.append("missing_meter")
    if set_calls and not present:
        status.append("no_observed_target")
    if continuity and present != obligations:
        status.append("missing_phase_readback")
    if any(w["end"] > r["b"] for r in rows for w in r["writes"] if w["target"]):
        status.append("late_lock")
    return dict(
        T_iter_ms=wall / 1e6,
        E_iter_j=E,
        P_avg_w=E * 1e9 / wall,
        B_gpu_s=(plan["world"] * wall - total["active"]) / 1e9,
        d49_ns=total,
        phase_ms=times,
        targets_mhz=targets,
        clock_writes=set_calls,
        clock_resets=len(writes) - set_calls,
        observed_phases=present,
        **continuity,
        cw_wait_ms=queue_ms,
        cw_call_ms=call_ms,
        blocking_wait_ms=0.0,
        anomaly_flag=bool(status),
        anomalies=status,
        peak_gib=max(r["peak"] for r in rows) / 2**30,
        transport=hits,
        **telemetry(rows),
        **invariants,
        **feedback_counts(feedback),
    )


def perform(engine, source, tasks, targets, clock, board, gather):
    assert not clock.all and not clock.requested
    touch()
    engine.prepare(tasks)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    dist.barrier()
    board.start()
    raw = engine.step(source, tasks, targets, clock)
    dist.barrier()
    sample = board.stop()
    raw.update(sample)
    # Do not call Future.result or synchronize a device for feedback.
    # Audit only after the terminal barrier and both meter reads.
    raw["nccl_log"] = log_offset()
    raw["writes"] = clock.drain()
    raw["peak"] = torch.cuda.max_memory_allocated()
    raw["reserved"] = torch.cuda.max_memory_reserved()
    for p in raw["phases"]:
        points = [v for v in board.last_points if p["start"] <= v[0] <= p["end"]]
        p["samples"] = len(points)
        p["observed"] = (
            sum(abs(v[1] - p["target"]) <= 15 for v in points) if p["target"] else 0
        )
    if any("terminal" in p for p in raw["phases"]):
        from terminal.evidence import attach

        attach(raw, board.last_points, verify=False)
    engine.finish(raw)
    return gather(raw)


def ratios(curr, base):
    out = {
        k: 100 * (curr[k] / base[k] - 1) if base[k] > 0 else None
        for k in ("T_iter_ms", "E_iter_j", "B_gpu_s")
    }
    out["P_avg_w"] = (
        100
        * (
            (curr["E_iter_j"] / curr["T_iter_ms"])
            / (base["E_iter_j"] / base["T_iter_ms"])
            - 1
        )
        if base["E_iter_j"]
        else None
    )
    return out


def run_cell(plan, rank, engine, board, clock, gather, log, audit):
    records = plan["records"]
    assert plan["arms"] == list(ARMS) and plan["clocks"] == list(CLOCKS)
    assert [q["source"]["warmup"] for q in records] == [True] * 10 + [False] * 50
    allrows = []
    cumul = defaultdict_counter()
    matched = {}
    canonical = bool(plan.get("canonical"))
    video108 = canonical and plan["kind"] == "video"
    warm = {} if video108 else set()
    if video108:
        controller108.validate(plan)
    counterbalanced = "chronology" in plan

    def iteration(arm, item, index, fb=None):
        source = item["source"]
        assert source["index"] == index
        warmup = index < 10
        tasks, targets = action(item, arm)
        requested = targets.copy()
        feedback = []
        if fb is not None:
            if video108:
                targets = fb.propose(tasks, targets, warm)
            else:
                targets, feedback = fb.propose(tasks, targets)
        veto = []
        if video108:
            veto = controller108.gate(tasks, targets, warm)
        elif plan["kind"] == "video":
            for i, t in enumerate(tasks):
                key = (tuple(t["shape"]), t["args"]["task_type"], len(t["gpus"]))
                if targets[i] and key not in warm:
                    veto.append(i)
                    targets[i] = 0
        rows = perform(engine, source, tasks, targets, clock, board, gather)
        if video108 and fb is not None:
            feedback = fb.observe(tasks, requested, targets, warm, rows)
        # Populate D49 exactly once before handing the immutable rows to the writer.
        m = measurements(plan, source, tasks, targets, rows, feedback, arm)
        if audit:
            audit.push(
                dict(
                    iter=index,
                    arm=arm,
                    warmup=warmup,
                    raw=rows,
                    feedback=feedback,
                    requested=requested,
                    observed_gate_veto=veto,
                )
            )
        m.update(
            iter=index,
            measured_iter=None if warmup else index - 10,
            warmup=warmup,
            cell=plan["model"] + "/" + plan["domain"],
            arm=arm,
            changed=item["changed"] if arm not in ("Base", "L2-only") else False,
            gate_vetoes=len(veto),
            planned_locks=sum(map(bool, requested)),
            actual_locks=sum(map(bool, targets)),
        )
        if warmup:
            if video108 and arm in ("Base", "L1"):
                controller108.record_warmup(warm, tasks, rows)
            elif plan["kind"] == "video" and arm in ("Base", "L1"):
                for t, d in zip(tasks, m["phase_ms"]):
                    if d >= 150:
                        warm.add(
                            (tuple(t["shape"]), t["args"]["task_type"], len(t["gpus"]))
                        )
        else:
            c = cumul[arm]
            for k in ("T_iter_ms", "E_iter_j", "B_gpu_s"):
                if canonical:
                    c[k] = math.fsum(
                        [x[k] for x in allrows if x["arm"] == arm] + [m[k]]
                    )
                else:
                    c[k] += m[k]
            matched[arm, index] = dict(c)
            last = index if ("Base", index) in matched else index - 1
            m["cumulative_delta_pct"] = ratios(
                matched[arm, last], matched["Base", last]
            )
            if counterbalanced:
                m["paired_through"] = last
                m["position"] = len(allrows) % 5
                if m["position"] == 4:
                    m["complete_delta_pct"] = {
                        k: ratios(matched[k, index], matched["Base", index])
                        for k in ARMS
                    }
            if fb is not None and not counterbalanced:
                compare = matched["L1", index]["T_iter_ms"] - matched.get(
                    ("L1", index - 1), {}
                ).get("T_iter_ms", 0)
                fb.observe(
                    index,
                    tasks,
                    m["phase_ms"],
                    m["T_iter_ms"],
                    compare,
                    m["cw_wait_ms"],
                )
            allrows.append(m)
        log(m)

    # Warmups use all arms. No warmup sample enters measured totals or feedback.
    for index, arm in warmup_order(plan):
        iteration(arm, records[index], index)
    if "video_init" in plan.get("chronology", {}):
        from video_init58 import run as prime_video
        from copy import deepcopy

        assert video108 and not allrows and "shape_init" not in plan["chronology"]
        original_warm = deepcopy(warm)
        prime_video(plan, engine, rank, clock, board, gather)
        assert warm == original_warm and not allrows
    if "shape_init" in plan.get("chronology", {}):
        from primes58 import run as prime_shapes

        assert plan["kind"] == "flex" and canonical and not allrows
        prime_shapes(plan, engine, rank, clock, board, gather)
    if video108:
        controller = controller108.Controller(plan)
    elif "flex_timing" in plan.get("chronology", {}):
        from causal58 import enabled, CausalFeedback

        assert enabled(plan)
        controller = CausalFeedback(plan["world"], plan["provenance"]["idle_w"])
    else:
        controller = Feedback(plan["world"], plan["provenance"]["idle_w"], canonical)
    for index, arm in order(plan):
        iteration(arm, records[index], index, controller if arm == "L2-full" else None)
        if counterbalanced and not video108 and len(allrows) % 5 == 0:
            cycle = {v["arm"]: v for v in allrows[-5:]}
            assert len(cycle) == 5 and all(v["iter"] == index for v in cycle.values())
            current = cycle["L2-full"]
            tasks, static = action(records[index], "L2-full")
            controller.observe(
                index,
                tasks,
                current["phase_ms"],
                current["T_iter_ms"],
                cycle["L1"]["T_iter_ms"],
                current["cw_wait_ms"],
                static,
            )
    if "flex_timing" in plan.get("chronology", {}):
        assert controller.last == 59 and controller.pending is None
    assert len(allrows) == 250
    return allrows


def defaultdict_counter():
    return {arm: Counter() for arm in ARMS}


def replay(plan, rank, device, gather, group, board, clock, log):
    with ExitStack() as stack:
        engine = instantiate(plan, rank, device, group, gather)
        stack.callback(engine.close)
        audit = Journal("rank-audit.jsonl.gz") if rank == 0 else None
        if audit:
            stack.callback(audit.close)
        return run_cell(plan, rank, engine, board, clock, gather, log, audit)

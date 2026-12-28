"""Five counterbalanced arms, one worker session per sealed 60-iteration cell."""

import argparse
import boost_readback
import json
import os
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import time

from physics import runs
from device import Blocks, groups_for, init
from priming import prime
from policy import Controller, graph, schedule, verify, attn_work
from protocol import REFERENCE, WORLD, ARMS, dump, require, digest
from transport import Fences, broker_class, join_shm_tracker


def elapsed(start):
    return (time.monotonic_ns() - start) / 1e6


def run_rank(env, blocks, clock, writer, runtime, plan, g, offers, arm=None):
    torch, dist, nv, handle, dev, rank = env
    tasks = g["tasks"]
    local = [j for j, t in enumerate(tasks) if rank in t["gpus"]]
    by_name = {t["name"]: t for t in tasks}
    phases = []
    spans = runs(tasks, [q["target_mhz"] for q in offers])
    owners = {}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    dist.barrier()
    mj0 = int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))
    start = time.monotonic_ns()
    blocks.reset()
    runtime.begin_iteration(tasks)
    fence = Fences(tasks, torch, dist, rank)
    reset = None
    grouped = os.environ.get("CS114_GROUP_VOTE") == "1"

    def request(i, target):
        if grouped:
            return writer.submit(clock.vote, plan["iter"], arm, i, target)
        return writer.submit(clock.apply_rank, rank, target)

    def drain_reset():
        nonlocal reset
        if reset is None:
            return 0.0
        previous, last, job = reset
        before = time.monotonic_ns()
        receipt = job.result(timeout=35)
        last["reset_ms"] = elapsed(before)
        require(
            receipt["targets"][rank] == 0
            and receipt["clock_writes"] == previous.get("vote_width", 1),
            "reset mismatch",
        )
        previous["transitions"].append(receipt)
        previous["reset_return_ns"] = time.monotonic_ns()
        reset = None
        return last["reset_ms"]

    for n, i in enumerate(local):
        task = tasks[i]
        row = dict(index=i, phase=task["name"], **offers[i])
        phases.append(row)
        slot = task["args"]["slot"]
        seed = 2027000 + 128 * plan["iter"] + 16 * slot
        name = task["name"]
        dit = task["args"]["task_type"] == "DIT"
        runtime.schedule_prefetch([tasks[j] for j in local[n + 1 :]])
        before = time.monotonic_ns()
        fence.before(i)
        row["fence_ms"] = elapsed(before)
        if dit:
            source = task["args"]["data_source_task"]
            before = time.monotonic_ns()
            latent = runtime.get_dependency_data(source, task)["latents"]
            blocks.api._check_latents(latent, by_name[source], dev)
            edge = runtime.edges[name]
            row.update(
                transfer_ms=elapsed(before),
                source=source,
                latent_bytes=latent.numel() * latent.element_size(),
                broker=runtime.brokers[source],
                consumer_leader=edge.leader,
                path="cache"
                if edge.subset
                else "broadcast"
                if edge.overlap
                else "broker",
            )
        freq = row["target_mhz"]
        # Drain the previous reset before any new active phase. Overlap the
        # host transition with descriptor work, GET and dependency waits.
        drain_reset()
        transitions = []
        row.update(cw_wait_ms=0.0, reset_ms=0.0, transitions=transitions)
        owner, stop = spans[i]
        if freq and owner != i:
            head = owners[owner]
            require(
                head["target_mhz"] == freq and len(head["transitions"]) == 1,
                "retained vote mismatch",
            )
            row.update(
                retained_from=owner,
                retained_entry_ns=head["transitions"][0]["end_ns"],
                late_lock=False,
            )
        if freq and owner == i:
            owners[i] = row
            row["submit_ns"] = time.monotonic_ns()
            if grouped:
                row["vote_width"] = len(task["gpus"])
            pending = request(i, freq)
        row["active_start_ns"] = time.monotonic_ns()
        row["start_ms"] = elapsed(start)
        if dit:
            row["ngrad"] = blocks.dit(task, latent, seed + 12)
            row["attn_flops"] = attn_work(blocks.model, plan["clips"][slot]) / len(
                task["gpus"]
            )
            row.update(blocks.executed)
            del latent
        else:
            shard = blocks.encode(task, seed)
            row["encoded_shard"] = list(shard.shape)
        torch.cuda.current_stream(dev).synchronize()
        row["active_end_ns"] = time.monotonic_ns()
        row["end_ms"] = elapsed(start)
        row["sm_mhz_end"] = int(nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM))
        row["active_ms"] = row["end_ms"] - row["start_ms"]
        if freq and owner == i:
            # The compute fence already resolved phase completion. Include
            # every late callback and return to Boost in the timed step.
            before = time.monotonic_ns()
            receipt = pending.result(timeout=35)
            row["cw_wait_ms"] = elapsed(before)
            require(
                receipt["targets"][rank] == freq
                and receipt["lock_writes"] == row.get("vote_width", 1),
                "lock mismatch",
            )
            transitions.append(receipt)
            row["delivery_ms"] = (receipt["end_ns"] - row["submit_ns"]) / 1e6
            row["late_lock"] = receipt["end_ns"] > row["active_end_ns"]
        if freq and i == stop:
            # Only an identical contiguous group can inherit a cap. All
            # ranks release the original authenticated token together.
            reset = (owners[owner], row, request(owner, 0))
        row["a2a_ms"] = blocks.comm_ms()
        row["a2a_events"] = blocks.pair_events
        if dit:
            require(
                (row["u"] == 1 and row["a2a_events"] == 0)
                or (row["u"] > 1 and row["a2a_events"] > 0),
                "missing Ulysses exchange",
            )
        if dit:
            norm = float(blocks.grad_l2)
            require(
                math.isfinite(norm) and norm > 0,
                "zero or nonfinite delivered-latent gradient",
            )
            row["latent_grad_l2"] = norm
        else:
            before = time.monotonic_ns()
            payload = blocks.gather(task, shard)
            torch.cuda.current_stream(dev).synchronize()
            row["vae_gather_ms"] = elapsed(before)
            row["latent_bytes"] = payload.numel() * payload.element_size()
            runtime.publish_task(name, {"latents": payload})
            del payload, shard
        fence.complete(i)
    fence.drain()
    transport = runtime.end_iteration()
    ready_ms = elapsed(start)
    # The existing Gloo barrier overlaps a terminal release. Later GPU
    # tasks never start with a stale cap. Include any exposed wait and
    # fail the common-aperture test if a peer already closed its meter.
    dist.barrier()
    barrier_end_ns = time.monotonic_ns()
    ready_ms += drain_reset()
    wall = elapsed(start)
    energy_begin_ns = time.monotonic_ns()
    mj1 = int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))
    require(mj1 > mj0 and wall > 0, "invalid energy/time")
    meter_end = time.monotonic_ns()
    observed = boost_readback.witness(
        lambda: nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM)
    )
    confirmed = time.monotonic_ns()
    mj2 = int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))
    active = math.fsum(p["active_ms"] for p in phases)
    return dict(
        rank=rank,
        time_ms=wall,
        ready_ms=ready_ms,
        meter_end_ns=meter_end,
        barrier_end_ns=barrier_end_ns,
        energy_begin_ns=energy_begin_ns,
        confirmation_ns=confirmed,
        boost=observed,
        confirmed_mJ=mj2,
        start_ns=start,
        active_ms=active,
        wait_ms=wall - active,
        barrier_ms=wall - ready_ms,
        mJ=[mj0, mj1],
        energy_j=(mj1 - mj0) / 1000,
        peak_bytes=torch.cuda.max_memory_allocated(),
        transport=transport,
        phases=phases,
    )


def summarize(plan, arm, model, ranks, feedback):
    wall = max(r["time_ms"] for r in ranks)
    phases = [p for r in ranks for p in r["phases"]]
    energy = math.fsum(r["energy_j"] for r in ranks)
    require(energy > 0, "invalid node energy")
    work = math.fsum(p.get("attn_flops", 0) for p in phases)
    expected = sum(attn_work(model, clip) for clip in plan["clips"])
    require(work == expected, "logical attention work mismatch")
    padded_work = math.fsum(
        p["attn_flops"] * (p["padded_tokens"] / p["real_tokens"]) ** 2
        for p in phases
        if "source" in p
    )
    require(padded_work >= expected, "shortened attention")
    g = graph(plan, arm)
    producer_bytes = {
        p["phase"]: p["latent_bytes"] for p in phases if "source" not in p
    }
    for p in phases:
        if "source" in p:
            require(
                producer_bytes[p["source"]] == p["latent_bytes"]
                and p["latent_grad_l2"] > 0,
                "broken BF16 handoff",
            )
    require(
        len(producer_bytes) == 4
        and len({p["phase"] for p in phases if "source" in p}) == 4,
        "incomplete DP4 handoffs",
    )
    ops = [
        q
        for r in ranks
        for p in r["phases"]
        for q in p["transitions"]
        if "phase_id" not in q or r["rank"] == q["rank"]
    ]
    for q in ops:
        if "phase_id" in q:
            i = q["phase_id"][-1]
            require(
                q["phase_id"] == [plan["iter"], arm, i]
                and q["changed"] == g["tasks"][i]["gpus"],
                "group id",
            )
            voters = [
                r["rank"]
                for r in ranks
                for p in r["phases"]
                if p["index"] == i and q in p["transitions"]
            ]
            require(voters == q["changed"], "incomplete group receipt")
    require(
        sum(q["clock_writes"] for q in ops)
        == sum(len(p["transitions"]) for p in phases),
        "duplicate transition",
    )
    if arm in ("Native", "L1"):
        require(
            not ops and all(not p["requested_mhz"] for p in phases), "Boost changed"
        )
    release_end = max((v["end_ns"] for v in ops if not v["lock_writes"]), default=0)
    spill_ns = max(0, release_end - min(r["energy_begin_ns"] for r in ranks))
    active = math.fsum(r["active_ms"] for r in ranks)
    capacity = WORLD * wall
    delta = dict(
        iter=plan["iter"],
        source_iter=plan["source_iter"],
        phase=plan["phase"],
        arm=arm,
        placement=g["placement"],
        T_ms=wall,
        E_j=energy,
        B_gpu_s=(capacity - active) / 1000,
        bubble_frac=1 - active / capacity,
        active_gpu_ms=active,
        attn_flops=work,
        FLOP_r=work / expected,
        padded_attention_flops=padded_work,
        dropped_tokens=0,
        a2a_events=sum(p["a2a_events"] for p in phases),
        lock_writes=sum(q["lock_writes"] for q in ops),
        clock_writes=sum(q["clock_writes"] for q in ops),
        lock_gangs=len({p["index"] for p in phases if p["target_mhz"]}),
        retained_rank_phases=sum("retained_from" in p for p in phases),
        reset_spill_ms=spill_ns / 1e6,
        planned_gangs=len({p["index"] for p in phases if p["requested_mhz"]}),
        cw_wait_ms=math.fsum(p["cw_wait_ms"] + p["reset_ms"] for p in phases),
        cw_wait_max_ms=max(max(p["cw_wait_ms"], p["reset_ms"]) for p in phases),
        rollbacks_or_vetoes=sum(q["action"] == "rollbacks_or_vetoes" for q in feedback),
        late_locks=sum(p.get("late_lock", False) for p in phases),
        gloo_bytes=sum(r["transport"]["bytes_transferred"] for r in ranks),
        gradient_verified_handoffs=4,
        grad_rank_count=sum("source" in p for p in phases),
        feedback_evals=len(feedback),
        feedback_rewrites=len(
            {
                p["index"]
                for p in phases
                if arm == "Closed"
                and p["admitted"]
                and p["target_mhz"] != p["requested_mhz"]
            }
        ),
        feedback_step_downs=sum(q["reason"] == "step_down" for q in feedback),
        feedback_rollbacks=sum(q["rollback"] for q in feedback),
        feedback_holds=sum(q["action"] == "holds" for q in feedback),
        feedback=feedback,
        outside_target=sum(
            bool(p["target_mhz"]) and abs(p["sm_mhz_end"] - p["target_mhz"]) > 30
            for p in phases
        ),
        observed_short=sum(
            bool(p["target_mhz"]) and p["active_ms"] < 10 * g["switch_ms"][p["index"]]
            for p in phases
        ),
        gated_gangs=len(
            {p["index"] for p in phases if p["requested_mhz"] and not p["admitted"]}
        ),
        psm_count=len(list(Path("/dev/shm").glob("psm_*"))),
        time_ns=time.time_ns(),
    )
    require(
        len(feedback)
        == delta["feedback_holds"]
        + delta["feedback_step_downs"]
        + delta["rollbacks_or_vetoes"],
        "unaccounted feedback decisions",
    )
    return delta


PAIR_SCOPE = "HOLD: independent Boost-only Native/L1 diagnostic, excluded from R110"
PAIR_ORDER = "Native, L1 on even indices. L1, Native on odd indices."


def arms_for(path, b, pair):
    if not pair:
        return ARMS
    pre = json.loads((path.parent / "preflight.json").read_bytes())
    sig = pre["cells"][b["res"]]
    require(
        pre["plan_sha256"] == b["plan_sha256"]
        and sig["admissible"] is False
        and sig["decision"] == "HOLD before execution"
        and sig["replanned_of_50"] == b["counts"]["replanned"] > 0
        and (not sig["l2_only_locks"] or not sig["joint_locks"]),
        "paired diagnostic requires a real L1 change and failed lock preflight",
    )
    return ARMS[:2]


def pair_order(mirror):
    if mirror:
        return "L1, Native on even indices. Native, L1 on odd indices."
    return PAIR_ORDER


def trial_order(plan, pair, mirror=False):
    require(pair or not mirror, "reversal is restricted to a held Boost diagnostic")
    if not pair:
        return schedule(plan)
    return ARMS[:2][::-1] if bool(plan["iter"] % 2) != mirror else ARMS[:2]


def run(args, b):
    from b300_clock import Clocks

    pair = getattr(args, "boost_pair", False)
    mirror = getattr(args, "reverse_pair", False)
    require(pair or not mirror, "reversal is restricted to Boost diagnostics")
    arms = arms_for(args.plan, b, pair)
    env = init()
    torch, dist, nv, handle, dev, rank = env
    model = b["model"]
    with ExitStack() as stack:
        stack.callback(dist.destroy_process_group)
        stack.callback(nv.nvmlShutdown)
        clock = Clocks()
        stack.callback(clock.close)
        writer = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        names = [None] * WORLD
        dist.all_gather_object(names, (b["plan_sha256"], arms, mirror))
        require(len(set(names)) == 1, "plan disagreement")
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=False)
            raw = stack.enter_context((args.out / "ranks.jsonl").open("x"))
            progress = stack.enter_context((args.out / "iter_progress.jsonl").open("x"))
            print("sealed", b["plan_sha256"], flush=True)
        gangs = {
            tuple(t["gpus"])
            for p in b["plans"]
            for name in ("native", "joint")
            for t in p[name]["tasks"]
        }
        groups = groups_for(dist, torch, dev, gangs)
        # R102 tests membership before creating a group. Nonmembers must also
        # carry every group's key to avoid divergent dist.new_group calls.
        groups = {g: groups.get(g) for g in gangs}
        blocks = Blocks(args.reference, torch, dev, groups, model)
        priming = prime(env, blocks, b)
        transport = dict(
            multi_broker=True,
            parallel_h2d=True,
            prefetch=True,
            lookahead=2,
            max_inflight=1,
            min_parallel_bytes=0,
            timeout=120.0,
            prefetch_timeout=120.0,
            pool_enabled=True,
            pool_bytes=1 << 30,
        )
        # ExitStack runs this callback after runtime.close has drained all
        # broker services, IPC mappings, DMA events and owned allocations.
        stack.callback(join_shm_tracker)
        runtime = broker_class(args.reference)(dev, groups=groups, **transport)
        stack.callback(runtime.close)
        controller = Controller()
        measurements = {a: [] for a in arms}
        for plan in b["plans"]:
            for arm in trial_order(plan, pair, mirror):
                offers = controller.offer(plan, arm)
                if pair:
                    require(
                        not any(x["target_mhz"] or x["requested_mhz"] for x in offers),
                        "non-Boost request in paired diagnostic",
                    )
                record = run_rank(
                    env,
                    blocks,
                    clock,
                    writer,
                    runtime,
                    plan,
                    graph(plan, arm),
                    offers,
                    arm,
                )
                ranks = [None] * WORLD
                dist.all_gather_object(ranks, record)
                for r in ranks:
                    boost_readback.verify(
                        r["boost"], r["meter_end_ns"], r["confirmation_ns"]
                    )
                feedback = controller.observe(plan, arm, offers, ranks)
                if rank == 0:
                    s = summarize(plan, arm, model, ranks, feedback)
                    print(dump(dict(**s, ranks=ranks)), file=raw, flush=True)
                    print(dump(s), file=progress, flush=True)
                    print(
                        plan["iter"],
                        arm,
                        round(s["T_ms"], 2),
                        s["lock_writes"],
                        s["psm_count"],
                        flush=True,
                    )
                    if plan["iter"] >= 10:
                        measurements[arm].append(
                            {
                                k: s[k]
                                for k in (
                                    "T_ms",
                                    "E_j",
                                    "B_gpu_s",
                                    "lock_gangs",
                                    "planned_gangs",
                                    "clock_writes",
                                    "lock_writes",
                                    "gloo_bytes",
                                    "cw_wait_ms",
                                    "gradient_verified_handoffs",
                                    "late_locks",
                                    "reset_spill_ms",
                                    "retained_rank_phases",
                                    "outside_target",
                                    "observed_short",
                                    "gated_gangs",
                                    "padded_attention_flops",
                                    "attn_flops",
                                    "a2a_events",
                                    "rollbacks_or_vetoes",
                                    "feedback_evals",
                                    "feedback_rewrites",
                                    "feedback_step_downs",
                                    "feedback_rollbacks",
                                    "feedback_holds",
                                )
                            }
                        )

        dist.barrier()
    if rank == 0:
        totals = {
            a: dict(iterations=len(v), **{k: math.fsum(q[k] for q in v) for k in v[0]})
            for a, v in measurements.items()
        }
        require(
            all(t["iterations"] == 50 for t in totals.values()), "missing measurements"
        )
        for arm, t in totals.items():
            t["P_avg_w"] = 1000 * t["E_j"] / t["T_ms"]
            t["bubble_frac"] = t["B_gpu_s"] * 1000 / (WORLD * t["T_ms"])
        control = totals["Native"]
        delta_pct = {
            a: {
                k: 100 * (t[k] / control[k] - 1)
                for k in ("T_ms", "E_j", "B_gpu_s", "P_avg_w")
                if control[k]
            }
            for a, t in totals.items()
        }
        report = dict(
            delta_pct=delta_pct,
            priming=priming,
            canonical=b["canonical"],
            switch=b["clock"]["controller"],
            arm_order=pair_order(mirror) if pair else b["schedule"],
            native_fit_locked_rows=sum(k[-1] != 0 for k in b["native_keys"]),
            r=1,
            calibration_sha256=b["calibration_sha256"],
            physical_padding_ratio={
                a: v["padded_attention_flops"] / v["attn_flops"]
                for a, v in totals.items()
            },
            replanned_of_50=b["counts"]["replanned"],
            feedback_measured=None if pair else totals["Closed"]["feedback_evals"] > 0,
            plan_sha256=b["plan_sha256"],
            model=model,
            res=b["res"],
            totals=totals,
            raw_sha256=digest(args.out / "ranks.jsonl"),
            transport=transport,
            progress_sha256=digest(args.out / "iter_progress.jsonl"),
            FLOP_r=1.0,
            l2_only_locks=None if pair else totals["L2"]["lock_writes"],
            joint_locks=None if pair else totals["L1+L2"]["lock_writes"],
            full_locks=None if pair else totals["Closed"]["lock_writes"],
            feedback_evals=None if pair else totals["Closed"]["feedback_evals"],
            step_downs=None if pair else totals["Closed"]["feedback_step_downs"],
            holds=None if pair else totals["Closed"]["feedback_holds"],
            rollbacks_or_vetoes=None
            if pair
            else totals["Closed"]["rollbacks_or_vetoes"],
            clock_writes={a: v["clock_writes"] for a, v in totals.items()},
            heldout_mape_pct=json.loads(
                (args.plan.parent / "heldout.json").read_bytes()
            )["mape_pct"],
            no_op=None
            if pair
            else [a for a in ARMS[2:] if not totals[a]["lock_writes"]],
        )
        if pair:
            require(
                all(
                    t["clock_writes"] == t["planned_gangs"] == t["feedback_evals"] == 0
                    for t in totals.values()
                ),
                "unexpected actuation",
            )
            report.update(
                scope=PAIR_SCOPE, missing_arms=list(ARMS[2:]), eligible_for_panel=False
            )
        with (args.out / ("pair.json" if pair else "result.json")).open("x") as f:
            print(dump(report), file=f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    p.add_argument("--out", type=Path)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--boost-pair", action="store_true")
    p.add_argument("--reverse-pair", action="store_true")
    args = p.parse_args()
    b = verify(args.plan)
    if args.execute:
        require(
            all(
                os.environ.get(k) == v
                for k, v in b["clock"]["controller"]["env"].items()
            ),
            "NCCL drift",
        )
        require(os.environ.get("CS114_GROUP_VOTE") == "1", "require group votes")
        require(args.out and args.out.is_absolute(), "need absolute --out")
        run(args, b)
    else:
        print("verified", b["plan_sha256"], b["counts"])


if __name__ == "__main__":
    main()

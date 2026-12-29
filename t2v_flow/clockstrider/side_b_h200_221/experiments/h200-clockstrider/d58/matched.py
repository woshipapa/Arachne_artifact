"""R104 matched-SP diagnostic. Keep pure Ring local-mean semantics visible."""

import gc
import inspect
import os
from fabric import builder
import torch
import torch.distributed as dist
from io58 import telemetry, touch
from pilot import clock_summary
from register import micros, VIDEO, pure


def build_device(model, dev, groups, offload=False, *, count=False):
    import arachne_d46_models as models

    # Choose ATC47's H100 definition for Hopper on BOTH widths. The branch on
    # world in that source otherwise imports the private RTX implementation.
    world = int(os.environ["WORLD_SIZE"])
    if count:
        from unified221.gradient import counted_builder

        build, traffic = counted_builder(models, world)
    else:
        build = builder(models, world)
    with torch.device(dev):
        vae, mod, dit, shape = build(model, 8, dev, groups, offload)
    assert shape == VIDEO[model]
    helpers = inspect.getclosurevars(dit).nonlocals
    if count:
        helpers["traffic"] = traffic
    return vae, mod, helpers


def run_matched(plan, rank, device, gather, group, board, clock, log):
    from bench_matched_sp_ring_vs_ulysses_r104 import workload, discard_gradient

    if "unified" in plan:
        from unified221.pair_matched import validate

        validate(plan)
    if plan.get("channels"):
        from stripe58 import Pipe, create
        from fabric import bind_pair, validate_staging

        validate_staging()
        assert plan["world"] == 16 and plan["channels"] == 16
        template = micros(16)
        spec = template.copy()
        spec["pairs"] = [template["pairs"][i] for i in plan["indices"]]
        assert spec == {k: v for k, v in plan.items() if k in template}
    else:
        assert plan == micros(plan["world"])
    gang = plan["pairs"][0]["ranks"]
    pg = group(gang)
    pipe = None
    if plan.get("channels"):
        g = [pg] + create(rank, group, plan["channels"] - 1)
        if rank in gang:
            pipe = Pipe(g, 8 - rank)
            bind_pair(pg, pipe)
    selected = None
    mod = helpers = call = stats = None
    data = []
    for i, pair in enumerate(plan["pairs"]):
        model = pair["model"]
        sp = pair["sp"]
        assert pair["ranks"] == gang
        r = workload(model, pair["res"], sp)
        assert (pair["total"], pair["flops"]) == (
            r["global_tokens"],
            r["attention_forward_flops"],
        )
        assert pure(model, sp, plan["world"]) == (sp, 1)
        member = rank in gang
        if member and model != selected:
            if selected is not None:
                del mod, helpers, call, stats
                gc.collect()
                torch.cuda.empty_cache()
            vae, mod, helpers = build_device(model, device, {tuple(gang): pg})
            del vae
            call, stats = helpers["run"], helpers["_CommStats"]
            for p in mod.parameters():
                p.register_post_accumulate_grad_hook(discard_gradient)
            selected = model
        if member:
            clock.submit(pair["target"], f"pilot-{i}")
        writes = clock.drain()
        for j, method in enumerate(pair["arms"]):
            ring = method == "ring"
            if member:
                ix = gang.index(rank)
                # R104 assumes range(sp). These are the actual process-group
                # members, including global rank 8 in the cross-node test.
                ctx = dict(
                    sp=sp,
                    u=1 if ring else sp,
                    r=sp if ring else 1,
                    u_pg=None if ring else pg,
                    r_pg=pg if ring else None,
                    ring_send=gang[(ix + 1) % sp] if ring else -1,
                    ring_recv=gang[ix - 1] if ring else -1,
                )
                torch.manual_seed(plan["seed"] + ix)
                for _ in range(plan["warmup"]):
                    call(1, r["local_tokens"], ctx)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                stats.reset()
            touch()
            dist.barrier()
            count = plan["repeats"]
            if pipe:
                pre = (pipe.calls, pipe.rx_bytes)
            board.start()
            if member:
                for _ in range(count):
                    call(1, r["local_tokens"], ctx)
                torch.cuda.synchronize()
            if member:
                obs = board.stop()
                row = dict(
                    **obs,
                    a2a_ms=stats.a2a_ms / count,
                    ring_ms=stats.ring_ms / count,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    writes=writes if not j else [],
                    transport=(
                        dict(
                            channels=len(pipe.groups),
                            calls=pipe.calls - pre[0],
                            bytes=pipe.rx_bytes - pre[1],
                        )
                        if pipe
                        else None
                    ),
                )
                dist.barrier()
            else:
                dist.barrier()
                row = board.stop()
            rows = gather(row)
            active = [rows[k] for k in gang]
            transport = "ring_ms" if ring else "a2a_ms"
            other = "a2a_ms" if ring else "ring_ms"
            assert all(
                x[transport] > 0 and x[other] == 0 and x["peak_bytes"] > 0
                for x in active
            )
            short = any(x["mj"] <= 0 or not x["n"] for x in active)
            wait = clock_summary(dict(ranks=active))
            if short:
                wait["anomalies"].append("missing_meter")
            if pair["target"] and not short:
                if abs(telemetry(active)["sm_mhz"] - pair["target"]) >= 60:
                    wait["anomalies"].append("clock_outside_60mhz")
            wait["anomaly_flag"] = bool(wait["anomalies"])
            out = dict(
                cell=model + "/" + pair["res"],
                arm=method,
                iter=i,
                target=pair["target"],
                sp=sp,
                u=1 if ring else sp,
                r=sp if ring else 1,
                gang=gang,
                T_iter_ms=max(x["ns"] for x in active) / 1e6 / count,
                E_iter_j=sum(x["mj"] for x in active) / 1000 / count,
                all_board_j=sum(x["mj"] for x in rows) / 1000 / count,
                peak_gib=max(x["peak_bytes"] for x in active) / 2**30,
                a2a_ms=max(x["a2a_ms"] for x in active),
                ring_ms=max(x["ring_ms"] for x in active),
                B_gpu_s=None,
                **telemetry(active),
                **wait,
                targets_mhz=[pair["target"]] * sp,
                flops=pair["flops"],
                FLOP_r=1.0,
                rank_records=rows,
            )
            if plan.get("channels"):
                out["source_pair"] = plan["indices"][i]
                tx = [x["transport"] for x in active]
                assert tx[0] == tx[1] and tx[0]["bytes"] > 0
                out["wire"] = tx[0]
            log({k: v for k, v in out.items() if k != "rank_records"})
            data.append(out)
        if i == len(plan["pairs"]) - 1 or plan["pairs"][i + 1]["model"] != model:
            if member:
                clock.submit(0, "micro-reset")
                reset = clock.drain()
            data[-1]["reset"] = gather(reset if member else [])
    return data

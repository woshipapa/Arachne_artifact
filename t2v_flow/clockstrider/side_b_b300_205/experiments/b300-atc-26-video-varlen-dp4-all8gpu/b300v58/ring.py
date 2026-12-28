"""Matched-SP B300 control. R104 source is pinned and left intact on disk."""

import argparse
from contextlib import ExitStack
from datetime import timedelta
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import time

BASE = (
    Path(__file__).resolve().parents[3]
    / "references/side_a_clockstrider_r100_r105/papers/atc_clockstrider/scripts"
)
PINS = {
    "common/bench_matched_sp_ring_vs_ulysses_r104.py": "1fa6b2d4895a885439b9da6ee1e3c306b3b44af47d7739d199262bb1ab249893",
    "common/analyze_ring_vs_ulysses_r104.py": "1ca48c0dd15ce4520578189819968d0292ccfc409db9e68263d6d871804f2576",
    "atc47/arachne_d46_models.py": "9ea31659f4105eb74abe375541cc060d9d281eeb53fccc81baf370a86311e9f7",
}
WORLD, SP, WARMUP, COUNT, LOCK = 8, 6, 10, 50, 1500


def require(ok, why):
    if not ok:
        raise ValueError(why)


def read(rel):
    body = (BASE / rel).read_bytes()
    require(hashlib.sha256(body).hexdigest() == PINS[rel], "pinned reference changed")
    return body.decode()


for rel in PINS:
    read(rel)
sys.path.insert(0, str(BASE / "common"))
import bench_matched_sp_ring_vs_ulysses_r104 as bench


def builder():
    # Only change the moment of observation. Both algorithms use the same
    # deferred events resolved after the normal iteration completion fence.
    rel = "atc47/arachne_d46_models.py"
    s = read(rel)
    for op in ("a2a_ms", "ring_ms"):
        pattern = f"torch.cuda.current_stream().synchronize()\n            _CommStats.{op} += float(e0.elapsed_time(e1))"
        require(s.count(pattern) == 2, "unexpected event instrumentation")
        s = s.replace(pattern, f"_CommStats.pending.append(('{op}',e0,e1))")
    ns = {"__file__": str(BASE / rel)}
    exec(compile(s, str(BASE / rel), "exec"), ns)
    return ns["build"]


def configuration(model):
    require(SP in bench.degrees(model, WORLD), "not matched or indivisible")
    pairs = []
    for mhz in (0, LOCK):
        for res in bench.SHAPES:
            work = bench.workload(model, res, SP)
            arms = [dict(method="ulysses", u=SP, r=1), dict(method="ring", u=1, r=SP)]
            if len(pairs) % 2:
                arms.reverse()
            for a in arms:
                for r in range(SP):
                    bench.context(work, a, r, None)
            pairs.append(dict(**work, arms=arms, target_mhz=mhz, save_on_cpu=False))
    return dict(
        schema=bench.SCHEMA,
        world_size=WORLD,
        device_family="b300",
        pairs=pairs,
        seed=2027,
        precision="bf16",
        checkpoint="non_reentrant_per_block",
        code_sha256=PINS,
        warmup=WARMUP,
        repeats=COUNT,
        FLOP_r=1.0,
        clock_backend="supervisor_lease",
        gradient_policy="discard_after_accumulate_no_optimizer",
        ring_reduction="mean_of_shard_local_sdpa",
        energy_source="nvml_total_energy_active_subgroup; separate entire eight-GPU fence",
        timing="max rank mean per iteration, end-of-step CUDA fence",
        communication="max rank mean per iteration, deferred event reads",
    )


def summarize(arm, steps):
    require([q["index"] for q in steps] == list(range(60)), "incomplete arm")
    require(
        [q["measured"] for q in steps] == [False] * WARMUP + [True] * COUNT, "warmup"
    )
    keep = steps[WARMUP:]
    rows = []
    for rank in range(SP):
        local = [q["ranks"][rank] for q in keep]
        require(
            all(
                r["rank"] == rank
                and r["wall_ms"] > 0
                and r["peak_vram_bytes"] > 0
                and r["mJ"][2] >= r["mJ"][1] >= r["mJ"][0]
                for r in local
            ),
            "rank or meter",
        )
        rows.append(
            dict(
                rank=rank,
                wall_ms=mean(r["wall_ms"] for r in local),
                energy_j=mean((r["mJ"][1] - r["mJ"][0]) / 1000 for r in local),
                peak_vram_bytes=max(r["peak_vram_bytes"] for r in local),
                **{
                    k: mean(r[k] for r in local)
                    for k in ("a2a_ms", "ring_ms", "observed_mhz")
                },
            )
        )
    out = bench.aggregate(arm, rows)
    out["eight_gpu_j"] = mean(
        sum(r["mJ"][2] - r["mJ"][0] for r in q["ranks"]) / 1000 for q in keep
    )
    out["eight_gpu_ms"] = mean(max(r["fence_ms"] for r in q["ranks"]) for q in keep)
    out["max_step_mean_ms"] = mean(
        max(r["wall_ms"] for r in q["ranks"][:SP]) for q in keep
    )
    out["power_w"] = 1000 * out["energy_j"] / out["wall_ms"]
    require(out["eight_gpu_j"] >= out["energy_j"] > 0, "energy conservation")
    return out


def compare(path):
    # Keep all validation of R104. Extend its site list for this specific
    # eight-GPU B300 configuration without passing the site off as H100.
    rel = "common/analyze_ring_vs_ulysses_r104.py"
    body = read(rel)
    old = '(world == 16 or family == "h100")'
    require(body.count(old) == 1, "site check changed")
    body = body.replace(old, '(world == 8 and family == "b300")')
    ns = dict(__file__=str(BASE / rel), __name__="r104_checked")
    exec(compile(body, str(BASE / rel), "exec"), ns)
    bench.CLOCKS["b300"] = (LOCK,)
    try:
        return [dict(row, source=path.name) for row in ns["matched"](path)]
    finally:
        del bench.CLOCKS["b300"]


def audit(path):
    raw = json.loads(path.read_bytes())
    spec = configuration(raw["pairs"][0]["model"])
    require(
        all(raw[k] == v for k, v in spec.items() if k != "pairs"), "configuration drift"
    )
    timeline = [
        json.loads(x)
        for x in (path.parent / "iter_progress.jsonl").read_text().splitlines()
    ]
    require(len(timeline) == len(spec["pairs"]) * 2 * 60, "missing steps")
    offset = 0
    for i, (p, entry) in enumerate(zip(spec["pairs"], raw["pairs"], strict=True)):
        require(
            all(entry[k] == v for k, v in p.items() if k != "arms"), "workload changed"
        )
        for a, full in zip(p["arms"], entry["arms"], strict=True):
            steps = timeline[offset : offset + 60]
            require(
                all(
                    q["pair"] == i
                    and q["method"] == a["method"]
                    and q["target_mhz"] == p["target_mhz"]
                    and [r["rank"] for r in q["ranks"]] == list(range(WORLD))
                    for q in steps
                ),
                "order",
            )
            require(dict(**a, **summarize(a, steps)) == full, "step aggregation")
            offset += 60
    return compare(path)


def execute(cfg, out):
    import torch
    import torch.distributed as dist
    import pynvml as nv
    from b300_clock import Clocks

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    limit = timedelta(seconds=200)
    with ExitStack() as stack:
        dist.init_process_group("gloo", timeout=limit)
        stack.callback(dist.destroy_process_group)
        require(dist.get_rank() == rank and dist.get_world_size() == WORLD, "world")

        def gather(x):
            rows = [None] * WORLD
            dist.all_gather_object(rows, x)
            return rows

        nv.nvmlInit()
        stack.callback(nv.nvmlShutdown)
        handle = nv.nvmlDeviceGetHandleByIndex(rank)
        props = torch.cuda.get_device_properties(rank)
        uid = nv.nvmlDeviceGetUUID(handle)
        if isinstance(uid, bytes):
            uid = uid.decode()
        require(
            "B300" in props.name
            and uid.removeprefix("GPU-") == str(props.uuid).removeprefix("GPU-"),
            "wrong board",
        )
        uids = gather(uid)
        require(len(set(uids)) == WORLD, "duplicate board")
        cfg.update(uuids=uids, torch=str(torch.__version__))
        if rank == 0:
            clk = Clocks()
            stack.callback(clk.close)
            beat = stack.enter_context((out / "iter_progress.jsonl").open("x"))
        active = rank < SP
        peers = list(range(SP))
        group = dist.new_group(peers, backend="nccl", timeout=limit)
        model = cfg["pairs"][0]["model"]
        if active:
            torch.manual_seed(cfg["seed"])
            with torch.device(device):
                vae, module, driver, geometry = builder()(
                    model, WORLD, device, {tuple(peers): group}, False
                )
            del vae
            require(geometry == bench.MODELS[model], "geometry")
            for p in module.parameters():
                p.register_post_accumulate_grad_hook(bench.discard_gradient)
            helpers = inspect.getclosurevars(driver).nonlocals
            run, stats = helpers["run"], helpers["_CommStats"]
            # Prime NCCL only. The paired network calls below use 10+50.
            dist.all_reduce(torch.ones(1, device=device), group=group)
            torch.cuda.synchronize()
        dist.barrier()

        def energy():
            return int(nv.nvmlDeviceGetTotalEnergyConsumption(handle))

        def sm():
            return int(nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM))

        def loaded_peak():
            x = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
            end = time.perf_counter() + 0.5
            peak = 0
            while time.perf_counter() < end:
                for _ in range(16):
                    torch.mm(x, x)
                torch.cuda.synchronize()
                peak = max(peak, sm())
            return peak

        def apply(target):
            if rank == 0:
                clk.apply([target] * SP + [0] * (WORLD - SP))
            dist.barrier()
            time.sleep(0.12)
            peak = loaded_peak()
            if target and active:
                require(abs(peak - target) <= 30, "unverified lock")
            else:
                require(peak > LOCK, "unverified Boost")
            return peak

        last = None
        for i, pair in enumerate(cfg["pairs"]):
            target = pair["target_mhz"]
            if target != last:
                pair["loaded_peak"] = gather(apply(target))
                last = target
            for arm in pair["arms"]:
                if active:
                    ctx = bench.context(pair, arm, rank, group)
                torch.manual_seed(cfg["seed"] + rank)
                steps = []
                for j in range(WARMUP + COUNT):
                    if active:
                        stats.reset()
                        stats.pending = []
                        torch.cuda.reset_peak_memory_stats(device)
                    dist.barrier()
                    e0 = energy()
                    t0 = time.monotonic_ns()
                    if active:
                        run(pair["batch"], pair["local_tokens"], ctx)
                        torch.cuda.synchronize()
                    t1 = time.monotonic_ns()
                    e1 = energy()
                    dist.barrier()
                    t2 = time.monotonic_ns()
                    e2 = energy()
                    row = dict(
                        rank=rank,
                        wall_ms=(t1 - t0) / 1e6,
                        fence_ms=(t2 - t0) / 1e6,
                        mJ=[e0, e1, e2],
                        observed_mhz=sm(),
                        mono_ns=[t0, t1, t2],
                    )
                    if active:
                        row.update(
                            a2a_ms=0.0,
                            ring_ms=0.0,
                            peak_vram_bytes=torch.cuda.max_memory_allocated(device),
                        )
                        for op, start, end in stats.pending:
                            row[op] += float(start.elapsed_time(end))
                        require(
                            row["a2a_ms" if arm["r"] == 1 else "ring_ms"] > 0
                            and row["ring_ms" if arm["r"] == 1 else "a2a_ms"] == 0,
                            "wrong communication path",
                        )
                    rows = gather(row)
                    event = dict(
                        time=time.time(),
                        pair=i,
                        method=arm["method"],
                        index=j,
                        target_mhz=target,
                        measured=j >= WARMUP,
                        ranks=rows,
                    )
                    steps.append(event)
                    if rank == 0:
                        print(
                            json.dumps(event, allow_nan=False, separators=(",", ":")),
                            file=beat,
                            flush=True,
                        )
                        if (j + 1) % 10 == 0:
                            print(
                                model,
                                pair["resolution"],
                                target,
                                arm["method"],
                                j + 1,
                                round(max(z["wall_ms"] for z in rows), 3),
                                flush=True,
                            )
                arm.update(summarize(arm, steps))
        peak = apply(0)
        cfg.update(
            measured=True,
            post_reset=gather(
                dict(
                    reset_ack=True,
                    loaded_peak_mhz=peak,
                    highest_lock_mhz=LOCK if active else 0,
                )
            ),
        )
        if rank == 0:
            report = out / "matched.json"
            with report.open("x") as f:
                json.dump(cfg, f, allow_nan=False, indent=2)
            with (out / "contrasts.json").open("x") as f:
                json.dump(audit(report), f, allow_nan=False, indent=2)
        dist.barrier()


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--model", choices=bench.MODELS)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--audit", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.audit:
        print(json.dumps(audit(args.audit), allow_nan=False))
    elif args.check:
        builder()
        for model in bench.MODELS:
            cfg = configuration(model)
            print(
                model,
                len(cfg["pairs"]),
                [pair["global_tokens"] for pair in cfg["pairs"]],
            )
    else:
        require(
            args.out and args.out.is_absolute() and args.model,
            "absolute output directory and model",
        )
        execute(configuration(args.model), args.out)

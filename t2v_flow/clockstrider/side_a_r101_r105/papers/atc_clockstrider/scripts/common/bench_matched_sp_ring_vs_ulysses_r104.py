#!/usr/bin/env python3
"""Full-depth DiT training microbenchmark, one active subgroup at a time.

CPU: python bench_matched_sp_ring_vs_ulysses_r104.py --world-size 16 --check
GPU: torchrun --standalone --nproc-per-node=8 bench_matched_sp_ring_vs_ulysses_r104.py \
     --world-size 8 --execute --out measured.json

On two nodes use the site's eight processes per node and --world-size 16.
Ring uses the pinned KV exchange and mean of shard-local SDPA outputs. It
measures that communication path, without claiming global softmax equivalence.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import timedelta
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import signal
import sys
import time

ATC47 = Path(__file__).resolve().parents[1] / "atc47"
SCHEMA = "matched-sp-ring-ulysses-v1"
# layers, attention heads, head dimension
MODELS = {"wan21_1_3b": (30, 12, 128), "hunyuan_60l": (60, 24, 128), "cogvideox_5b": (42, 48, 64)}
SHAPES = {"360p": (352, 656, 65), "720p": (1280, 720, 49), "1080p": (1072, 1936, 33)}
WIDTHS = (2, 3, 4, 6, 8, 12)
CLOCKS = {"h100": (1350, 1500, 1650), "5090": (1650, 1800, 2100)}
PROTECTED = {"h100_9of9_live_v5", "5090_9of9_live_r99", "r101_pure_ulysses_arachne"}


def degrees(model, world_size):
    heads = MODELS[model][1]
    return [sp for sp in WIDTHS if sp <= world_size and heads % sp == 0]


def workload(model, resolution, sp):
    layers, heads, dim = MODELS[model]
    h, w, frames = SHAPES[resolution]
    raw = ((frames + 3) // 4) * (h // 16) * (w // 16)
    # Same padding even when the job is restricted to a single width.
    multiple = math.lcm(*WIDTHS)
    total = math.ceil(raw / multiple) * multiple
    return dict(
        model=model,
        layers=layers,
        heads=heads,
        head_dim=dim,
        resolution=resolution,
        h=h,
        w=w,
        frames=frames,
        batch=1,
        raw_tokens=raw,
        global_tokens=total,
        local_tokens=total // sp,
        padding=total - raw,
        sp=sp,
        ranks=list(range(sp)),
        attention_forward_flops=4 * layers * heads * dim * total**2,
    )


def plan(args):
    family = args.device_family or ("h100" if args.world_size == 8 else "5090")
    if args.world_size == 8 and family != "h100":
        raise ValueError("eight workers require H100")
    locked = args.lock_mhz or [CLOCKS[family][0], CLOCKS[family][-1]]
    if len(locked) > 2 or len(set(locked)) != len(locked) or not set(locked) <= set(CLOCKS[family]):
        raise ValueError(f"choose one or two distinct supported locks from {CLOCKS[family]}")
    if min(args.warmup, args.repeats) < 1:
        raise ValueError("warmup and repeats must be positive")
    backend = args.clock_backend or ("daemon" if family == "h100" else "nvml")
    if backend == "daemon" and family != "h100":
        raise ValueError("daemon backend requires H100")
    pairs = []
    for model in args.models:
        widths = degrees(model, args.world_size)
        if args.sp and not set(args.sp) <= set(widths):
            raise ValueError(f"{model} needs SP in {widths}")
        for target in [0, *locked]:
            for sp in args.sp or widths:
                for resolution in args.resolutions:
                    arms = [dict(method="ulysses", u=sp, r=1), dict(method="ring", u=1, r=sp)]
                    if len(pairs) % 2:
                        arms.reverse()
                    pairs.append(
                        dict(
                            **workload(model, resolution, sp),
                            target_mhz=target,
                            save_on_cpu=family == "5090" and model != "wan21_1_3b",
                            arms=arms,
                        )
                    )
    sources = [ATC47 / "arachne_d46_models.py"]
    if args.world_size == 16:
        sources.append(ATC47.parent / "atc48/rtx5090_n16_atc48_step1_profile_costs.py")
    return dict(
        schema=SCHEMA,
        device_family=family,
        world_size=args.world_size,
        pairs=pairs,
        precision="bf16",
        checkpoint="non_reentrant_per_block",
        seed=2027,
        clock_backend=backend,
        warmup=args.warmup,
        repeats=args.repeats,
        energy_source="nvml_total_energy_active_subgroup",
        gradient_policy="discard_after_accumulate_no_optimizer",
        ring_reduction="mean_of_shard_local_sdpa",
        timing="max_rank_window_per_call",
        communication="max_rank_per_call",
        source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )


def context(pair, arm, rank, group):
    ranks, sp = pair["ranks"], pair["sp"]
    u, r = arm["u"], arm["r"]
    if ranks != list(range(sp)) or (u, r) != {"ulysses": (sp, 1), "ring": (1, sp)}[arm["method"]]:
        raise ValueError("invalid matched subgroup")
    i = ranks.index(rank)
    return dict(
        sp=sp,
        u=u,
        r=r,
        u_pg=group if u > 1 else None,
        r_pg=group if r > 1 else None,
        ring_send=ranks[(i + 1) % sp] if r > 1 else -1,
        ring_recv=ranks[i - 1] if r > 1 else -1,
    )


def clock_writer(backend, nv, handle):
    if backend == "nvml":

        def write(mhz):
            if mhz:
                nv.nvmlDeviceSetGpuLockedClocks(handle, mhz, mhz)
            else:
                nv.nvmlDeviceResetGpuLockedClocks(handle)
    else:
        sys.path.insert(0, "/mnt/nvme_pool/yp/clockstrider_h100_atc07")
        from clockstrider_h100_common import ClockDaemonClient

        client = ClockDaemonClient()
        index = nv.nvmlDeviceGetIndex(handle)

        def write(mhz):
            if mhz:
                client.set_clocks({index: mhz})
            else:
                client.rpc({"op": "apply_delta", "plan": {str(index): 0}})

    return write


def post_reset_check(write, sample_under_load, max_lock):
    """An acknowledged reset alone cannot establish that a previous cap cleared."""
    write(0)
    observed = max(sample_under_load())
    if observed <= max_lock:
        raise RuntimeError(f"Boost check inconclusive: {observed} MHz after {max_lock} MHz cap")
    return dict(reset_ack=True, loaded_peak_mhz=observed, highest_lock_mhz=max_lock)


def build_driver(torch, model, world, device, groups, offload):
    sys.path.insert(0, str(ATC47))
    from arachne_d46_models import build

    vae, module, driver, geometry = build(model, world, device, groups, offload)
    del vae
    if geometry != MODELS[model]:
        raise RuntimeError("pinned geometry changed")
    # The public driver chooses gcd(heads, SP) unconditionally. Use its exact
    # training closure so the only arm-specific argument is the SP context.
    helpers = inspect.getclosurevars(driver).nonlocals
    for parameter in module.parameters():
        parameter.register_post_accumulate_grad_hook(discard_gradient)
    return helpers["run"], helpers["_CommStats"]


def discard_gradient(parameter):
    parameter.grad = None


def measure(torch, dist, nv, handle, device, group, config, pair, arm, run, stats):
    rank = dist.get_rank()
    ctx = context(pair, arm, rank, group)
    # Identical per-rank input sequence across both arms, distinct shards.
    torch.manual_seed(config["seed"] + rank)
    for _ in range(config["warmup"]):
        run(pair["batch"], pair["local_tokens"], ctx)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    stats.reset()
    dist.barrier(group=group)
    torch.cuda.synchronize(device)
    e0 = nv.nvmlDeviceGetTotalEnergyConsumption(handle)
    start = time.perf_counter()
    count = config["repeats"]
    for _ in range(count):
        run(pair["batch"], pair["local_tokens"], ctx)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    delta = nv.nvmlDeviceGetTotalEnergyConsumption(handle) - e0
    return dict(
        rank=rank,
        wall_ms=elapsed * 1000 / count,
        energy_j=delta / (1000 * count),
        a2a_ms=stats.a2a_ms / count,
        ring_ms=stats.ring_ms / count,
        observed_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
        peak_vram_bytes=torch.cuda.max_memory_allocated(device),
    )


def aggregate(arm, rows):
    if [x["rank"] for x in rows] != list(range(arm["u"] * arm["r"])):
        raise ValueError("missing or extra ranks")
    comm, other = ("a2a_ms", "ring_ms") if arm["r"] == 1 else ("ring_ms", "a2a_ms")
    for row in rows:
        if row[other] != 0 or any(
            not math.isfinite(row[k]) or row[k] <= 0 for k in ("wall_ms", "energy_j", "peak_vram_bytes", comm)
        ):
            raise ValueError("invalid energy, wall time, peak memory or communication path")
    return dict(
        rank_records=rows,
        energy_j=sum(x["energy_j"] for x in rows),
        **{k: max(x[k] for x in rows) for k in ("wall_ms", "a2a_ms", "ring_ms", "peak_vram_bytes")},
    )


def execute(config):
    world = config["world_size"]
    if int(os.environ.get("WORLD_SIZE", 0)) != world or int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != 8:
        raise ValueError("use torchrun with eight workers per node")
    import torch
    import torch.distributed as dist
    import pynvml as nv

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if config["device_family"] not in torch.cuda.get_device_name(device).lower():
        raise ValueError("device family mismatch")
    timeout = timedelta(minutes=30)
    with ExitStack() as cleanup:
        dist.init_process_group("gloo", timeout=timeout)
        cleanup.callback(dist.destroy_process_group)
        rank = dist.get_rank()

        def gather(value):
            rows = [None] * world
            dist.all_gather_object(rows, value)
            return rows

        if len(set(gather(hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()))) != 1:
            raise ValueError("different worker plans")
        # Every rank creates every group in the same order, including idle ranks.
        groups = {
            ranks: dist.new_group(list(ranks), backend="nccl", timeout=timeout)
            for ranks in sorted({tuple(pair["ranks"]) for pair in config["pairs"]})
        }
        nv.nvmlInit()
        cleanup.callback(nv.nvmlShutdown)
        uuid = str(torch.cuda.get_device_properties(device).uuid).removeprefix("GPU-")
        if len(set(gather(uuid))) != world:
            raise ValueError("duplicate GPU assignment")
        handle = nv.nvmlDeviceGetHandleByUUID("GPU-" + uuid)
        write = clock_writer(config["clock_backend"], nv, handle)

        def loaded_clocks():
            x = torch.randn((2048, 2048), dtype=torch.bfloat16, device=device)
            end = time.monotonic() + 0.5
            while time.monotonic() < end:
                for _ in range(16):
                    torch.mm(x, x)
                torch.cuda.synchronize(device)
                yield nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM)

        # torchrun sends SIGTERM to peers when another worker fails. Unwind
        # through the same reset path as Ctrl-C and ordinary Python exceptions.
        def terminate(signum, frame):
            raise SystemExit(128 + signum)

        previous = signal.signal(signal.SIGTERM, terminate)
        cleanup.callback(signal.signal, signal.SIGTERM, previous)
        current = run = stats = target = reset = None
        max_lock = 0
        try:
            for pair in config["pairs"]:
                active = rank in pair["ranks"]
                if active and current != pair["model"]:
                    run = stats = None
                    gc.collect()
                    torch.cuda.empty_cache()
                    current = pair["model"]
                    run, stats = build_driver(torch, current, world, device, groups, pair["save_on_cpu"])
                if active and target != pair["target_mhz"]:
                    target = pair["target_mhz"]
                    max_lock = max(target, max_lock)
                    write(target)
                    time.sleep(0.1)
                    if target and abs(max(loaded_clocks()) - target) > 30:
                        raise RuntimeError(f"could not verify requested {target} MHz lock under load")
                for arm in pair["arms"]:
                    local = None
                    if active:
                        local = measure(
                            torch,
                            dist,
                            nv,
                            handle,
                            device,
                            groups[tuple(pair["ranks"])],
                            config,
                            pair,
                            arm,
                            run,
                            stats,
                        )
                    rows = [row for row in gather(local) if row is not None]
                    arm.update(aggregate(arm, rows))
        finally:
            if target is not None:
                reset = post_reset_check(write, loaded_clocks, max_lock)
        config.update(measured=True, post_reset=gather(reset))
        return rank == 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--world-size", type=int, choices=(8, 16), required=True)
    parser.add_argument("--device-family", choices=CLOCKS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--resolutions", nargs="+", choices=SHAPES, default=list(SHAPES))
    parser.add_argument("--sp", nargs="+", type=int, choices=WIDTHS)
    parser.add_argument("--clock-backend", choices=("daemon", "nvml"))
    parser.add_argument("--lock-mhz", type=int, nargs="+")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", "--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.execute and not args.out:
        parser.error("--execute requires --out")
    if args.out and (args.out.exists() or not PROTECTED.isdisjoint(args.out.resolve().parts)):
        parser.error("choose a fresh unprotected output")
    for options in (args.models, args.resolutions, args.sp or []):
        if len(options) != len(set(options)):
            parser.error("duplicate selection")
    config = plan(args)
    config["measured"] = False
    if args.execute and not execute(config):
        return
    text = json.dumps(config, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x") as stream:
            stream.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()

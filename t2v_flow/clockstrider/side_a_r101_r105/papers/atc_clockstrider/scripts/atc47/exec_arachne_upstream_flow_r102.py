#!/usr/bin/env python3
"""R102 Arachne flow on checked D46 plans. Default mode is offline validation.

Use --run only on an authorized R53 site. A separately provisioned two-node
H100 torchrun uses --execute --world-size 16 --device-family h100.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import copy
from datetime import timedelta
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import secrets
import sys
import time

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent / "common"
sys.path[:0] = [str(HERE), str(COMMON)]


# ruff: noqa: E402
@contextmanager
def _legacy_imports(nv=None):
    """The legacy CLIs import optional bindings even when using only their classes."""
    from importlib.util import find_spec
    from types import ModuleType

    added = []
    try:
        if "yaml" not in sys.modules and find_spec("yaml") is None:
            # D46 plans are JSON. Never parse general YAML through this adapter.
            yaml = ModuleType("yaml")
            yaml.safe_load = json.loads
            sys.modules["yaml"] = yaml
            added.append("yaml")
        if nv is not None and "pynvml" not in sys.modules:
            sys.modules["pynvml"] = nv
            added.append("pynvml")
        yield
    finally:
        for name in added:
            del sys.modules[name]


with _legacy_imports():
    import arachne_d46 as d
    import arachne_d46_worker as worker
    import exec_arachne_3model_monotonic_r75 as r75
    from arachne_closed_loop_exec_r68 import Replay, H100_COMMON
    from iter_progress_logger_r75 import IterProgressLogger

PIN = "11489c082f920c50798d11a36b346de778bf5841505d9b502250e0f0c31a35fb"
RESULT = "result_r102.json"
PROTECTED = {"h100_9of9_live_v5", "5090_9of9_live_r99", "r101_pure_ulysses_arachne"}


def assert_pure_ulysses(heads, sp, allow_ring_fallback=False):
    d.require(
        sp > 0 and (math.gcd(heads, sp) == sp or allow_ring_fallback),
        f"pure Ulysses requires SP={sp} to divide heads={heads}",
    )


def _options(args):
    env = os.environ

    def enabled(name, disabled):
        return not disabled and env.get(name, "1") == "1"

    prefetch_wait = float(env.get("REMOTE_GET_PREFETCH_WAIT_TIMEOUT", "120"))
    extra = float(env.get("REMOTE_GET_PREFETCH_SYNC_FALLBACK_TIMEOUT", "0"))
    opts = dict(
        multi_broker=enabled("ENABLE_MULTI_BROKER", args.disable_multi_broker),
        parallel_h2d=enabled("ENABLE_PARALLEL_H2D", args.disable_parallel_h2d),
        prefetch=enabled("ENABLE_REMOTE_GET_PREFETCH", args.disable_prefetch),
        lookahead=int(env.get("REMOTE_GET_PREFETCH_LOOKAHEAD", "2")),
        max_inflight=int(env.get("REMOTE_GET_PREFETCH_MAX_INFLIGHT", "1")),
        timeout=float(env.get("BROKER_GET_WAIT_TIMEOUT", str(prefetch_wait))),
        prefetch_timeout=prefetch_wait + extra,
        min_parallel_bytes=int(float(env.get("PARALLEL_H2D_MIN_MB", "4")) * (1 << 20)),
        pool_bytes=int(float(env.get("HOST_MEM_POOL_MAX_GB", "16")) * (1 << 30)),
        pool_enabled=enabled("ENABLE_PINNED_HOST_POOL", False),
    )
    d.require(
        all(math.isfinite(x) and x >= 0 for x in opts.values())
        and opts["max_inflight"] > 0
        and min(opts["timeout"], prefetch_wait) > 0,
        "invalid transport settings",
    )
    return opts


def _validate(args):
    d.require((args.warmup_iters, args.meas_iters) == (10, 50), "require 10 warmups and 50 measurements")
    d.v4.admit_phase(0, args.switch_ms)
    d.require(r75.check_fingerprint() == PIN, "R37 fingerprint drift")
    raw = args.plans.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    d.require(not args.sha256 or args.sha256 == digest, "staged bundle digest mismatch")
    bundle = json.loads(raw)
    config, pairs = d.preflight(bundle, args.world_size, 10, 50)
    model = config["arms"]["native"]["space"]["model"]
    d.require(model in r75.MODELS, "outside canonical model scope")
    heads = d.r9.MODELS[model][1]
    for sp in bundle["stage"]["sps"]:
        assert_pure_ulysses(heads, sp, args.allow_ring_fallback)
    for _, record in pairs:
        for arm in record["arms"].values():
            for t in arm["tasks"]:
                assert_pure_ulysses(heads, len(t["gpus"]), args.allow_ring_fallback)
                if args.device_family == "h100":
                    for field in ("target_sm_mhz", "l2_sm_mhz"):
                        d.v4._clock_target(t["args"].get(field, 0))
    replay = Replay(args.world_size, closed_loop=args.closed_loop_l2)
    if args.closed_loop_l2 and args.world_size == 16 and args.device_family == "h100":
        # R68 selects its ladder by world size. The 5090-only 2100 MHz rung
        # must never be proposed by feedback on a two-node H100 job.
        from arachne_closed_loop_l2_r68 import ArachneClosedLoopL2, RUNGS

        feedback = ArachneClosedLoopL2(16)
        feedback.rungs = tuple(rung for rung in RUNGS[16] if rung < 1980)

        def phases(dag, rank, world, dvfs, estimates, switch_ms):
            rows = d.phases(dag, rank, world, dvfs, estimates, switch_ms)
            if dvfs:
                feedback.apply(dag, rank, rows)
            return rows

        def observation(row, ranks, world):
            sample = d.observation(row, ranks, world)
            if row["phase"] == "measure":
                feedback.observe(replay.dags[row["iter"]], sample)
            return sample

        replay.api.phases, replay.api.observation = phases, observation
    proof = replay.dry_run(config, pairs)
    d.require(proof["FLOP_r"] == "1.0000", "invalid work ratio")
    return (
        bundle,
        config,
        pairs,
        replay,
        dict(
            proof,
            plans_sha256=digest,
            fingerprint=PIN,
            transport_calls=0,
            transport=args.transport,
            device_family=args.device_family,
            allow_ring_fallback=args.allow_ring_fallback,
            check="PASS",
        ),
    )


def _groups(pairs, heads, dev, rank, torch, dist, gloo):
    # The entire cell is known. Create the union in global order before any arm.
    keys = set(worker.groups(pairs, heads))
    keys.update(
        tuple(task["gpus"])
        for _, record in pairs
        for arm in record["arms"].values()
        for task in arm["tasks"]
        if len(task["gpus"]) > 1
    )
    groups = {}
    for ranks in sorted(keys):
        pg = dist.new_group(list(ranks), backend="nccl")
        groups[ranks] = pg
        if rank in ranks:
            size = len(ranks)
            x = torch.zeros(size, device=dev, dtype=torch.bfloat16)
            dist.all_to_all_single(torch.empty_like(x), x, group=pg)
            dist.all_gather_into_tensor(torch.empty_like(x), x[:1], group=pg)
            dist.broadcast(x, src=ranks[0], group=pg)
            if math.gcd(heads, size) != size:
                i = ranks.index(rank)
                for req in dist.batch_isend_irecv(
                    [
                        dist.P2POp(dist.isend, x, ranks[(i + 1) % size], group=pg),
                        dist.P2POp(dist.irecv, torch.empty_like(x), ranks[i - 1], group=pg),
                    ]
                ):
                    req.wait()
            torch.cuda.current_stream(dev).synchronize()
    dist.barrier(group=gloo)
    return groups


def _layout(task):
    b, f, w, h = map(int, task["name"].split("_")[:4])
    return b, (f + 3) // 4, h, w


def encoder_shape(task):
    # D46 _VAE uses three spatial stride-2 convolutions and conditional dt.
    b, frames, h, w = _layout(task)
    sp = len(task["gpus"])
    shard = math.ceil(frames / sp)
    encoded = (shard + 1) // 2 if shard >= 3 else shard
    return b, 48, sp * encoded, math.ceil((h // 8) / 8), math.ceil((w // 8) / 8)


def _check_latents(latents, producer, dev):
    import torch

    d.require(
        tuple(latents.shape) == encoder_shape(producer)
        and latents.dtype == torch.bfloat16
        and latents.device == dev,
        f"invalid latent geometry, precision or device for {producer['name']}",
    )
    d.require(bool(torch.isfinite(latents).all()), "nonfinite VAE output")


def latent_tokens(latents, task, rank, projection):
    """Adapt all encoder features to the exact D46 image sequence and pad only its tail."""
    import torch.nn.functional as F

    b, frames, h, w = _layout(task)
    grid = (frames, h // 16, w // 16)
    size = math.prod(grid)
    ranks = task["gpus"]
    length = math.ceil(size / len(ranks))
    start = ranks.index(rank) * length
    features = F.interpolate(latents.float(), size=grid, mode="trilinear", align_corners=False)
    features = features.reshape(b, 48, size).transpose(1, 2)[:, start : start + length]
    local = F.pad(features.to(latents.dtype), (0, 0, 0, length - features.size(1)))
    return F.linear(local, projection).detach().requires_grad_(True)


def _dit(model, mod, tokens, ctx, save_on_cpu):
    import torch
    from torch.utils.checkpoint import checkpoint

    x = tokens
    if model != "cogvideox_5b":
        text = torch.randn((x.size(0), 64, x.size(-1)), dtype=x.dtype, device=x.device) * 0.02
    with torch.autograd.graph.save_on_cpu(pin_memory=True) if save_on_cpu else nullcontext():
        if model == "hunyuan_60l":
            dual, single = mod
            for block in dual:
                x, text = checkpoint(block, x, text, ctx, use_reentrant=False)
            for block in single:
                x = checkpoint(block, x, ctx, use_reentrant=False)
        else:
            args = (ctx,) if model == "cogvideox_5b" else (text, ctx)
            for block in mod:
                x = checkpoint(block, x, *args, use_reentrant=False)
    x.float().square().mean().backward()


class _Dependencies:
    """Keep ordering-only edges. The VAE data edge itself carries the full tensor."""

    def __init__(self, dag, phases, runtime, groups, torch, dist, gloo):
        self.dag, self.runtime, self.groups = dag, runtime, groups
        self.torch, self.dist = torch, dist
        self.upcoming = [task for task, _ in phases]
        order = copy.copy(dag)
        order.parents = {}
        order.destinations = {name: set() for name in dag.by_name}
        for name, parents in dag.parents.items():
            task = dag.by_name[name]
            source = task["args"].get("data_source_task")
            order.parents[name] = tuple(p for p in parents if p != source)
            for parent in order.parents[name]:
                order.destinations[parent].update(task["gpus"])
        self.order = d.v4._DirectFence(order, runtime.rank, torch, dist, gloo)
        self.shard = self.latents = None
        self.gather_ms = 0.0

    def before(self, task):
        self.upcoming.pop(0)
        self.runtime.schedule_prefetch(self.upcoming)
        self.order.before(task)
        if task["args"]["task_type"] == "DIT":
            source = task["args"]["data_source_task"]
            package = self.runtime.get_dependency_data(source, task)
            self.latents = package["latents"]
            _check_latents(self.latents, self.dag.by_name[source], self.runtime.device)

    def complete(self, task):
        if task["args"]["task_type"] == "VAE":
            start = time.perf_counter()
            ranks = tuple(task["gpus"])
            latents = self.shard
            if len(ranks) > 1:
                # Stack temporal slices in rank order, including the encoder's padded final shard.
                shard = latents.movedim(2, 0).contiguous()
                merged = shard.new_empty((len(ranks) * shard.size(0), *shard.shape[1:]))
                self.dist.all_gather_into_tensor(merged, shard, group=self.groups[ranks])
                latents = merged.movedim(0, 2).contiguous()
                if self.runtime.device.type == "cuda":
                    self.torch.cuda.current_stream(self.runtime.device).synchronize()
            self.gather_ms += (time.perf_counter() - start) * 1000
            self.runtime.publish_task(task["name"], {"latents": latents})
            self.shard = None
        else:
            self.latents = None
        self.order.complete(task)

    def drain(self):
        self.order.drain()


def _replay(args, replay, config, pairs, logger, torch, dist, gloo, nv, handle, writer, dev):
    from arachne_d46_models import build
    from arachne_runtime_broker_r102 import MultiBrokerRuntime

    api = replay.api
    rank, world = dist.get_rank(), args.world_size
    model = config["arms"]["native"]["space"]["model"]
    geometry = d.r9.MODELS[model]
    heads, dim = geometry[1:]
    groups = _groups(pairs, heads, dev, rank, torch, dist, gloo)
    if world == 16:
        sys.path.insert(0, str(HERE.parent / "atc48"))
        with _legacy_imports(nv):
            from rtx5090_n16_atc48_exec_ga_dags import _CpuGradAccumulator
    vae, mod, stock_dit, shape = build(model, world, dev, groups, args.save_on_cpu)
    d.require(shape == geometry, "D46 geometry drift")
    # Pinned builder exposes these only inside its random-input driver. Reuse
    # its exact group mapping and per-block timers without running that driver.
    helpers = inspect.getclosurevars(stock_dit).nonlocals
    context, comm = helpers["_sp_ctx"], helpers["_CommStats"]
    generator = torch.Generator(device=dev).manual_seed(2027)
    projection = torch.randn(
        (heads * dim, 48), device=dev, dtype=torch.bfloat16, generator=generator
    ) / math.sqrt(48)
    estimates, samples = {}, {arm: [] for arm in api.ARMS}
    replay._prepare(pairs)
    with ExitStack() as cleanup:
        if world == 16:
            grads = _CpuGradAccumulator(mod.parameters(), use_hooks=True)
            cleanup.callback(grads.close)
            reset, flush = grads.reset, grads.flush
        else:
            grads = d.v4._MicroGradBuffer(mod.parameters(), torch)
            reset, flush = grads.begin_iter, grads.flush_micro_grads
        runtime = MultiBrokerRuntime(dev, groups=groups, **args.transport)
        cleanup.callback(runtime.close)
        for row, arm, tasks, dvfs in api.schedule(pairs):
            logger.set_context(cell=config["stage"], arm=arm, iter=row["iter"])
            dag = d.v4._Dag(tasks, world)
            phases = api.phases(dag, rank, world, dvfs, estimates, args.switch_ms)
            runtime.begin_iteration(dag.ordered)
            deps = _Dependencies(dag, phases, runtime, groups, torch, dist, gloo)
            work = 0.0
            comm.reset()
            start = len(writer.audit)
            first = phases[0][1] if phases else dict(target_mhz=0, phase="idle")
            writer.submit(first["target_mhz"], first["phase"])
            setup = writer.wait()
            torch.cuda.synchronize(dev)
            dist.barrier(group=gloo)
            meter = replay.engine.Telemetry(nv, handle)

            def compute(task, deps=deps):
                nonlocal work
                ranks = task["gpus"]
                if task["args"]["task_type"] == "VAE":
                    b, frames, h, w = _layout(task)
                    with torch.no_grad():
                        x = (
                            torch.randn(
                                (b, 12, math.ceil(frames / len(ranks)), h // 8, w // 8),
                                dtype=torch.bfloat16,
                                device=dev,
                            )
                            * 0.02
                        )
                        deps.shard = vae(x)
                else:
                    tokens = latent_tokens(deps.latents, task, rank, projection)
                    _dit(model, mod, tokens, context(ranks, heads, rank), args.save_on_cpu)
                    flush()
                    work += d.v4._rank_flops(task, *shape)

            def sync(meter=meter):
                torch.cuda.current_stream(dev).synchronize()
                meter.sample()

            with meter.measure():
                reset()
                mod.zero_grad(set_to_none=True)
                d.v4._run_phases(phases, deps, writer, compute, sync)
                mod.zero_grad(set_to_none=True)
                transport = runtime.end_iteration()
                transport["vae_gather_ms"] = deps.gather_ms
                dist.barrier(group=gloo)
            rows = [p for _, p in phases]
            transitions = writer.audit[start:]
            if arm in ("Native", "L1"):
                d.require(
                    all(p["target_mhz"] == 0 for p in rows)
                    and all(t["operation"] == "-rgc" for t in transitions),
                    "Boost-only arm locked",
                )
            active = sum(p["active_ms"] for p in rows) / 1000
            comm_s = (comm.a2a_ms + comm.ring_ms) / 1000
            record = dict(
                rank=rank,
                local_rank=dev.index,
                attn_flops=work,
                transport=transport,
                t_comm_s=comm_s,
                t_comp_s=max(0, active - comm_s),
                t_wait_s=max(0, meter.duration - active),
                phases=rows,
                transitions=transitions,
                setup_wait_ms=setup,
                **meter.summary(rows),
            )
            gathered = [None] * world
            dist.all_gather_object(gathered, record, group=gloo)
            sample = api.observation(row, gathered, world)
            sample["code_path"] = "exec_arachne_upstream_flow_r102._replay"
            if rank == 0:
                logger.record(cell=config["stage"], arm=arm, iter=row["iter"], **r75.observed_metrics(sample))
            if row["phase"] == "measure":
                samples[arm].append(sample)
            elif not dvfs:
                for item in gathered:
                    for p in item["phases"]:
                        key = d.v4._phase_key(dag.by_name[p["phase"]])
                        estimates[key] = min(estimates.get(key, math.inf), p["active_ms"])
    return samples


def _nvml():
    """Keep the site's binding when installed, otherwise use the driver's C ABI."""
    try:
        import pynvml

        return pynvml
    except ModuleNotFoundError as exc:
        if exc.name != "pynvml":
            raise
    import ctypes as c
    from types import ModuleType

    lib = c.CDLL("libnvidia-ml.so.1")
    nv = ModuleType("pynvml")
    nv.NVML_CLOCK_SM = 1

    class Unsupported(RuntimeError):
        pass

    nv.NVMLError_NotSupported = Unsupported

    def bind(symbol, args, result=None):
        fn = getattr(lib, symbol)
        fn.argtypes = args + ([c.POINTER(result)] if result else [])
        fn.restype = c.c_int

        def call(*values):
            if result:
                out = result()
                values = (*values, c.byref(out))
            status = fn(*values)
            if status == 3:  # NVML_ERROR_NOT_SUPPORTED
                raise Unsupported(symbol)
            if status:
                raise RuntimeError(f"{symbol} failed with NVML status {status}")
            if result:
                return out.value

        return call

    handle, uint = c.c_void_p, c.c_uint
    nv.nvmlInit = bind("nvmlInit_v2", [])
    nv.nvmlShutdown = bind("nvmlShutdown", [])
    uuid_handle = bind("nvmlDeviceGetHandleByUUID", [c.c_char_p], handle)
    nv.nvmlDeviceGetHandleByUUID = lambda uuid: uuid_handle(uuid.encode("ascii"))
    for field in ("Index", "PowerUsage", "EnforcedPowerLimit"):
        name = "nvmlDeviceGet" + field
        setattr(nv, name, bind(name, [handle], uint))
    nv.nvmlDeviceGetClockInfo = bind("nvmlDeviceGetClockInfo", [handle, uint], uint)
    nv.nvmlDeviceGetTotalEnergyConsumption = bind(
        "nvmlDeviceGetTotalEnergyConsumption", [handle], c.c_ulonglong
    )
    nv.nvmlDeviceGetCurrentClocksThrottleReasons = bind(
        "nvmlDeviceGetCurrentClocksThrottleReasons", [handle], c.c_ulonglong
    )
    nv.nvmlDeviceResetGpuLockedClocks = bind("nvmlDeviceResetGpuLockedClocks", [handle])
    nv.nvmlDeviceSetGpuLockedClocks = bind("nvmlDeviceSetGpuLockedClocks", [handle, uint, uint])
    return nv


def _clock(family, index, nv, handle):
    if family == "5090":
        return worker.clock_device(16, index, nv, handle)
    sys.path.insert(0, str(H100_COMMON))
    import clockstrider_h100_common as common

    d.require(Path(common.__file__).resolve().parent == H100_COMMON, "unexpected daemon client")
    client = common.ClockDaemonClient()

    def apply(target):
        d.v4._clock_target(target)
        if target == 0:
            client.rpc({"op": "apply_delta", "plan": {str(index): 0}})
        else:
            client.set_clocks({index: target})

    return apply


def _execute(args, bundle, config, pairs, replay, proof, logger):
    rank, local, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), args.world_size
    d.require(
        int(os.environ["WORLD_SIZE"]) == world
        and int(os.environ["LOCAL_WORLD_SIZE"]) == 8
        and rank % 8 == local,
        "expected eight device workers per node",
    )
    import torch
    import torch.distributed as dist

    nv = _nvml()
    dev = torch.device("cuda", local)
    torch.cuda.set_device(dev)
    d.require(args.device_family in torch.cuda.get_device_name(dev).lower(), "wrong device family")
    with ExitStack() as cleanup:
        dist.init_process_group("nccl", device_id=dev, timeout=timedelta(minutes=10))
        cleanup.callback(dist.destroy_process_group)
        gloo = dist.new_group(backend="gloo", timeout=timedelta(minutes=10))
        ids = [None] * world
        policy = d.r9.digest([proof, args.switch_ms, args.save_on_cpu, replay.api.ARMS])
        dist.all_gather_object(ids, policy, group=gloo)
        d.require(len(set(ids)) == 1, "mismatched plans, arms or policies")
        nv.nvmlInit()
        cleanup.callback(nv.nvmlShutdown)
        uuid = str(torch.cuda.get_device_properties(dev).uuid)
        handle = nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else "GPU-" + uuid)
        write = _clock(args.device_family, nv.nvmlDeviceGetIndex(handle), nv, handle)
        writer = worker.ClockWriter(write, world)
        try:
            samples = _replay(args, replay, config, pairs, logger, torch, dist, gloo, nv, handle, writer, dev)
        finally:
            writer.close()
        dist.barrier(group=gloo)
        if rank == 0:
            result = replay.api.result(bundle, config, pairs, samples)
            result.update(
                device=args.device_family,
                world_size=world,
                switch_ms=args.switch_ms,
                save_on_cpu=args.save_on_cpu,
                worker=Path(__file__).name,
                fingerprint=PIN,
                plans_sha256=proof["plans_sha256"],
                allow_ring_fallback=args.allow_ring_fallback,
                transport=args.transport,
                fence="MultiBrokerRuntime + ordering-only edges",
                interconnect="one node" if world == 8 else "two nodes",
            )
            d.save(args.out, result)


def _package(args, proof):
    files, argv, _, digest = r75.package(
        args.plans, args.world_size, args.closed_loop_l2, 10, 50, args.switch_ms, args.save_on_cpu
    )
    d.require(digest == proof["plans_sha256"], "plan changed during staging")
    argv[0] = r75.PREFIX + "atc47/" + Path(__file__).name
    argv.extend(["--device-family", args.device_family])
    for flag in ("allow-ring-fallback", "disable-prefetch", "disable-parallel-h2d", "disable-multi-broker"):
        if getattr(args, flag.replace("-", "_")):
            argv.append("--" + flag)
    files[argv[0]] = Path(__file__).read_bytes()
    runtime = "arachne_runtime_broker_r102.py"
    files[r75.PREFIX + "common/" + runtime] = (COMMON / runtime).read_bytes()
    files["transport.json"] = json.dumps(args.transport, sort_keys=True).encode()
    argv.extend(["--transport-sha256", hashlib.sha256(files["transport.json"]).hexdigest()])
    files["argv.json"] = (json.dumps(argv) + "\n").encode()
    files.pop("SHA256SUMS")
    files["SHA256SUMS"] = "".join(
        f"{hashlib.sha256(v).hexdigest()}  {n}\n" for n, v in sorted(files.items())
    ).encode()
    return files, argv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--world-size", type=int, choices=(8, 16), default=8)
    parser.add_argument("--device-family", choices=("h100", "5090"))
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--meas-iters", type=int, default=50)
    parser.add_argument("--switch-ms", type=float, default=15.0)
    for name in (
        "closed-loop-l2",
        "save-on-cpu",
        "allow-ring-fallback",
        "disable-multi-broker",
        "disable-parallel-h2d",
        "disable-prefetch",
    ):
        parser.add_argument("--" + name, action="store_true")
    for path in ("out", "out-dir", "stage-dir", "output-parent"):
        parser.add_argument("--" + path, type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--transport-sha256")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", "--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args(argv)
    for path in (args.plans, args.out, args.out_dir, args.output_parent, args.stage_dir):
        if path:
            d.require(PROTECTED.isdisjoint(path.resolve().parts), "protected live directory")
    args.device_family = args.device_family or d.DEVICES[args.world_size].lower()
    d.require(args.world_size == 16 or args.device_family == "h100", "unsupported 8-device site")
    args.transport = _options(args)
    if args.transport_sha256:
        raw = args.plans.with_name("transport.json").read_bytes()
        d.require(hashlib.sha256(raw).hexdigest() == args.transport_sha256, "transport policy drift")
        args.transport = json.loads(raw)
    bundle, config, pairs, replay, proof = _validate(args)
    if args.execute or args.run:
        d.require(bundle.get("status", "READY") == "READY", "blocked forecast bundle")
    if args.execute:
        args.out = args.out or (args.out_dir / RESULT if args.out_dir else None)
        d.require(args.out and not args.out.exists(), "provide fresh --out or --out-dir")
        with IterProgressLogger(
            args.out.parent / "iter_progress.jsonl",
            rank=int(os.environ["RANK"]),
            suite="arachne",
            world_size=args.world_size,
            warmup_iters=10,
            measured_iters=50,
        ) as logger:
            try:
                _execute(args, bundle, config, pairs, replay, proof, logger)
            except BaseException as exc:
                logger.error_preserving_exception(exc)
                raise
        return 0
    if args.run or args.stage_dir:
        files, worker_argv = _package(args, proof)
        if args.stage_dir:
            r75.stage(args.stage_dir, files)
    if not args.run:
        print(json.dumps(dict(proof, staged=bool(args.stage_dir)), allow_nan=False))
        return 0
    site = r75._site()
    d.require(
        len(site.HOSTS[args.device_family]) * 8 == args.world_size,
        "no matching R53 site, use a provisioned torchrun --execute",
    )
    folder = (args.output_parent or Path.cwd()).resolve() / ("r102-arachne-" + secrets.token_hex(8))
    r75.stage(folder / "stage", files)
    try:
        site.launch(args.device_family, folder, files, worker_argv, [RESULT])
        for node in range(args.world_size // 8):
            site.idle((folder / f"post_reset_{node}.csv").read_text(), args.device_family)
    finally:
        r75.pull_progress(folder, args.world_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

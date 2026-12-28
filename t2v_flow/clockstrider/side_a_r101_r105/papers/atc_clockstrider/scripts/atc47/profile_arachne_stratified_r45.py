#!/usr/bin/env python3
"""R45 full-depth R37 knot microprofiles. CPU plan by default, torchrun --execute only.

The pilot is a set of matched slices through the grid. No interpolation, fitted
power, depth scaling or export to the R37 exact-price namespace occurs here.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import timedelta
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data'
R37 = DATA / 'arachne_d46_hunyuan_aligned_r37'
PLATFORMS = {'h100_8g': 8, 'rtx5090_16g': 16}
# R37 ordered dimensions are part of the price key. In particular 720p is portrait.
STAGES = {
    '360p': ('Stage1_360p', (352, 656), (13, 33, 65, 97, 129)),
    '720p': ('Stage2_720p', (1280, 720), (5, 25, 49, 81, 105, 129)),
    '1080p': ('Stage3_1080p_F57', (1072, 1936), (5, 17, 33, 45, 57)),
}
MODELS = ('cogvideox_5b', 'wan22_5b', 'wan21_1_3b', 'hunyuan_60l')
STAGE_NAMES = {stage: res for res, (stage, _, _) in STAGES.items()}
ARMS = ('Native', 'L1', 'L2', 'L1+L2')
KEY = ('model', 'resolution', 'h', 'w', 'op', 'b', 'f', 'sp', 'mhz')
WINDOW_MS = 500


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_file(root, manifest, name):
    data = (root / name).read_bytes()
    require(sha(data) == manifest['files'][name], f'R37 digest mismatch: {name}')
    return json.loads(data)


def validate_hw(stage, h, w):
    require((h, w) == STAGES[stage][1], f'{stage}: unexpected ordered H,W = {(h, w)}')


def mode_tags(mode, op, activation_offload=False):
    require(mode['depth'] == 'full' and mode['precision'] == 'bf16' and
            mode['recompute'] == 'non_reentrant_per_block' and mode['save_on_cpu'] is False and
            mode['vae_pass'] == 'eval_no_grad' and mode['gradient_policy'] == 'R16',
            'unexpected R37 mode')
    dit = op == 'DIT'
    return dict(recompute=mode['recompute'] if dit else 'none',
                vae_mode=mode['vae_model'] + ':' + mode['vae_pass'],
                cpu_offload=dit and activation_offload, precision='bf16', depth='full',
                gradient_policy='R16' if dit else 'none')


@dataclass(frozen=True)
class Knot:
    model: str
    resolution: str
    h: int
    w: int
    op: str
    b: int
    f: int
    sp: int
    mhz: int

    def __post_init__(self):
        validate_hw(self.resolution, self.h, self.w)
        require(self.f in STAGES[self.resolution][2], 'frame outside R45 knots')

    @property
    def frames(self):
        return (self.f + 3) // 4

    @property
    def local_tokens(self):
        return math.ceil(self.frames * (self.h // 16) * (self.w // 16) / self.sp)

    @property
    def vae_shape(self):
        return self.b, 12, math.ceil(self.frames / self.sp), self.h // 8, self.w // 8


def cell_keys(root, manifest, missing, platform, model, res, design):
    stage, _, frames = STAGES[res]
    cell = '__'.join((platform, model, stage))
    spec = manifest['cells'][cell]
    request = missing['cells'][cell]
    trace = checked_file(root, manifest, spec['trace'])
    device = manifest['devices'][platform]
    widths = manifest['calibration']['common_sps'][model]
    require(spec['arm_sps'] == {arm: widths for arm in ARMS} and
            trace['sps'] == spec['sps'] == widths == sorted(set(widths)) and
            1 <= min(widths) <= max(widths) <= 8 and
            (8 not in widths or model == 'hunyuan_60l'), 'T35: mismatched SP domain')
    require(trace['stage'] == model + '__' + stage and
            trace['world_size'] == spec['world'] == request['world'] == PLATFORMS[platform],
            'wrong model, stage or world')
    batches = defaultdict(set)
    for row in trace['iters']:
        validate_hw(res, row['h'], row['w'])
        for b, f in row['clips']:
            batches[f].add(b)
    require(all(batches[f] for f in frames), 'missing R37 frame knot')
    available = set()
    for row in request['keys']:
        validate_hw(res, row['h'], row['w'])
        for mhz in row['missing_mhz']:
            available.add(tuple(row[k] for k in KEY[:-1]) + (mhz,))
    require(len(available) == request['missing'] == spec['missing'], 'bad R37 inventory')
    primary = 3 if model == 'cogvideox_5b' else 4
    anchor = frames[(len(frames) - 1) // 2]
    for op in ('DIT', 'VAE'):
        grid = device[op.lower() + '_mhz']
        for f in frames:
            for b in sorted(batches[f]):
                for sp in widths:
                    for mhz in (grid[0], grid[-1]):
                        if design == 'pilot':
                            # A length slice, a width slice and a matched clock pair.
                            if f != anchor and sp != primary:
                                continue
                            if mhz != grid[0] and (f != anchor or sp != primary):
                                continue
                        key = (model, res, *STAGES[res][1], op, b, f, sp, mhz)
                        require(key in available, f'not an exact R37 missing key: {key}')
                        yield Knot(*key)


def lanes(world, sp):
    # SP groups never straddle the two RTX hosts.
    return [tuple(range(base + i, base + i + sp)) for base in range(0, world, 8)
            for i in range(0, 9 - sp, sp)]


def schedule(keys, world):
    # All concurrent lanes use the same builder, op, width and clock. Block by
    # model and rung to amortize full-depth construction and clock transitions.
    buckets = defaultdict(list)
    for k in keys:
        buckets[k.model, k.mhz, k.op, k.sp].append(k)
    for (_, _, _, sp), rows in sorted(buckets.items()):
        groups = lanes(world, sp)
        for start in range(0, len(rows), len(groups)):
            yield list(zip(groups, rows[start:start + len(groups)]))


def gradient_offload(world, model):
    # R16 RTX post-accumulate hooks, or the >8B H100 threshold on this shortlist.
    return world == 16 or model == 'hunyuan_60l'


def estimate(rounds, world, basis):
    seconds = basis['seconds_per_call'][str(world)]
    counts = Counter(batch[0][1].op for batch in rounds)
    cost = 0.0
    for op, n in counts.items():
        per_call = seconds[op]
        samples = math.ceil(WINDOW_MS / 1000 / per_call)
        cost += n * (basis['clock_and_dispatch_seconds'] + (1 + samples) * per_call)
    add_rounds = sum(batch[0][1].op == 'DIT' and gradient_offload(world, batch[0][1].model)
                     for batch in rounds)
    cost += add_rounds * seconds['DIT']
    models = {batch[0][1].model for batch in rounds}
    minutes = len(models) * basis['startup_minutes'] + cost * basis['overhead'] / 60
    return dict(knots=sum(map(len, rounds)), rounds=dict(counts), extra_add_rounds=add_rounds,
                estimated_minutes=round(minutes, 2), estimated_gpu_minutes=round(minutes * world, 2),
                basis=basis, assumption='concurrent intra-node lanes, one model load per model')


def plan(platform, models, stages, design='pilot', activation_offload=False, root=R37):
    raw = (root / 'manifest.json').read_bytes()
    manifest = json.loads(raw)
    missing = checked_file(root, manifest, 'missing_cal_keys.json')
    require(manifest['schema'] == 'arachne-r37-v1' and missing['schema'] == 'r37-exact-keys-v1'
            and manifest['contract_sha256'] == missing['contract_sha256'], 'wrong R37 contract')
    require(design in ('pilot', 'grid') and set(models) <= set(MODELS), 'unsupported design or model')
    world = PLATFORMS[platform]
    device = manifest['devices'][platform]
    require(device['dit_mhz'] == ([1980, 1650, 1500, 1350] if world == 8 else [0, 2100, 1800, 1650])
            and device['vae_mhz'] == [device['dit_mhz'][0], 1650], 'wrong R37 rungs')
    require(device['mode']['vae_model'] == ('atc47_v4._VAE' if world == 8 else 'DefaultWan22VAEEncoder'),
            'VAE mismatch')
    keys = [key for model in models for stage in stages
            for key in cell_keys(root, manifest, missing, platform, model, stage, design)]
    require(keys and len(keys) == len(set(keys)), 'empty or duplicate plan')
    rounds = list(schedule(keys, world))
    meta = dict(schema='arachne-r45-v1', hardware=platform, world=world, design=design,
                manifest_sha256=sha(raw), contract_sha256=manifest['contract_sha256'],
                script_sha256=sha(Path(__file__).read_bytes()), arm_sps={m: manifest['calibration']['common_sps'][m]
                for m in models}, arms=list(ARMS), gradient_policy='R16',
                replay_blocked_models=['wan21_1_3b'] if world == 16 and 'wan21_1_3b' in models else [],
                tags={op: mode_tags(device['mode'], op, activation_offload) for op in ('DIT', 'VAE')},
                budget=estimate(rounds, world, missing['estimate']))
    return meta, rounds


def describe(meta, index, batch):
    for ranks, key in batch:
        yield dict(**asdict(key), **meta['tags'][key.op], round=index, ranks=list(ranks),
                   gradient_offload=key.op == 'DIT' and gradient_offload(meta['world'], key.model),
                   gradient_mode=('post_accumulate_hooks' if meta['world'] == 16 else 'micro_grad_buffer')
                   if key.op == 'DIT' else 'none',
                   hardware=meta['hardware'], world=meta['world'],
                   target_mhz=0 if meta['world'] == 8 and key.mhz == 1980 else key.mhz,
                   concurrent_lanes=len(batch))


def select(items, allowed, aliases=None):
    values = [v for item in items for v in item.split(',')]
    normalized = [(aliases or {}).get(x, x) for x in values]
    require(normalized and len(set(normalized)) == len(normalized) and set(normalized) <= set(allowed),
            f'choose distinct exact names from {list(allowed)}')
    return normalized


class Transfers:
    """Blocking-copy wall times include any producer wait. Never add them to total time."""
    def __init__(self):
        self.stats = defaultdict(Counter)

    def timed(self, name, tensor, fn):
        size = tensor.numel() * tensor.element_size()
        start = time.perf_counter_ns()
        result = fn()
        elapsed = time.perf_counter_ns() - start
        self.stats[name].update(ns=elapsed, bytes=size, calls=1)
        return result

    def report(self, activation, gradients):
        result = {}
        for name, enabled in [('activation_d2h', activation), ('activation_h2d', activation),
                              ('gradient_d2h', gradients), ('cpu_add', gradients)]:
            stats = self.stats[name]
            result[name] = (dict(ms=stats['ns'] / 1e6, bytes=stats['bytes'], calls=stats['calls'])
                            if enabled else None)
        return result

    def activation_hooks(self, torch):
        # Equivalent to blocking save_on_cpu(pin_memory=True) with separate
        # direction counters. No synthetic payload or nominal link bandwidth.
        def pack(x):
            if not x.is_cuda or not x.numel():
                return x.device, x
            host = torch.empty_like(x, device='cpu', pin_memory=True)
            self.timed('activation_d2h', x, lambda: host.copy_(x, non_blocking=False))
            return x.device, host

        def unpack(saved):
            device, x = saved
            if device == x.device:
                return x
            return self.timed('activation_h2d', x, lambda: x.to(device, non_blocking=False))
        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def gradient_buffer(torch, worker, world, module, meter):
    # Instrument only the actual R16 flush/hook. In particular GPU<>GPU
    # collectives and parameter construction must never enter these counters.
    from torch.utils._python_dispatch import TorchDispatchMode

    class HostTransfers(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            def call():
                return func(*args, **(kwargs or {}))
            if func == torch.ops.aten.copy_.default and not args[0].is_cuda and args[1].is_cuda:
                return meter.timed('gradient_d2h', args[1], call)
            if func == torch.ops.aten.add_.Tensor and not args[0].is_cuda:
                return meter.timed('cpu_add', args[1], call)
            return call()

    if world == 8:
        buf = worker.v4._MicroGradBuffer(module.parameters(), torch)

        def flush():
            with HostTransfers():
                buf.flush_micro_grads()
        return buf.begin_iter, flush, buf.offload_micro_grads

    from rtx5090_n16_atc48_exec_ga_dags import _CpuGradAccumulator

    class TimedAccumulator(_CpuGradAccumulator):
        def _accumulate(self, i, param):
            if param.grad is not None:
                with HostTransfers():
                    super()._accumulate(i, param)

    buf = TimedAccumulator(module.parameters(), use_hooks=True)
    return buf.reset, buf.flush, True


class Runner:
    def __init__(self, torch, worker, world, model, dev, groups):
        from arachne_d46_models import build
        self.torch, self.dev, self.model = torch, dev, model
        # The opt-in diagnostic installs measured saved-tensor hooks around the
        # same builder instead of stacking a second unobservable save_on_cpu.
        self.vae, self.mod, self.dit, geometry = build(model, world, dev, groups, False)
        require(geometry == worker.d.r9.MODELS[model], 'wrong full-depth builder')
        self.vae.eval()
        self.meter = Transfers()
        self.reset, self.flush, self.offload = gradient_buffer(torch, worker, world, self.mod, self.meter)
        self.props = torch.cuda.get_device_properties(dev)

    def call(self, key, ranks, rank, activation, accumulate=False):
        torch = self.torch
        if key.op == 'VAE':
            with torch.no_grad():
                x = torch.randn(key.vae_shape, device=self.dev, dtype=torch.bfloat16) * .02
                self.vae(x)
        else:
            if not accumulate:
                self.reset()
            context = self.meter.activation_hooks(torch) if activation else nullcontext()
            with context:
                self.dit(key.b, key.local_tokens, list(ranks), rank)
            self.flush()
        torch.cuda.synchronize(self.dev)

    def close(self):
        owner = self.reset.__self__
        if hasattr(owner, 'close'):
            owner.close()
        self.mod.zero_grad(set_to_none=True)


def capture_oom(torch, dev, fn):
    try:
        result = fn()
    except torch.cuda.OutOfMemoryError as exc:
        result = dict(status='oom', oom=True, reason=str(exc)[:500])
    # Byte counts since the reset include model residency and warmup. NVML
    # snapshots are not peaks. Do not substitute a free-memory estimate here.
    result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(dev),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(dev),
                  capacity_bytes=torch.cuda.get_device_properties(dev).total_memory)
    return result


def sample(runner, key, ranks, rank, activation, nv, handle, repeat):
    grad = key.op == 'DIT' and runner.offload
    runner.meter.stats.clear()
    # The first measured call resets accumulation. Its gradients are the first
    # contribution for the subsequent add window. Warmup primed pinned storage.
    from arachne_d46_worker import Telemetry
    window = Telemetry(nv, handle)
    with window.measure():
        for _ in range(repeat or 1):
            runner.call(key, ranks, rank, activation, accumulate=bool(repeat and grad))
    transfers = runner.meter.report(activation, grad)
    for direction, stats in transfers.items():
        if stats is not None and (direction != 'cpu_add' or repeat):
            require(stats['bytes'] > 0, f'missing transfer evidence: {direction}')
    return dict(status='ok', oom=False, window_ms=window.duration * 1000,
                energy_mj=window.energy * 1000, energy_source=window.energy_source, samples=repeat or 1,
                pcie=transfers, gradient_offload=grad,
                observed_mhz=nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM),
                nvml_used_snapshot_bytes=nv.nvmlDeviceGetMemoryInfo(handle).used)


def receipt(row, records):
    """Only full, valid windows get a price. Preserve failing ranks verbatim."""
    require([r['rank'] for r in records] == row['ranks'], 'missing rank')
    result = dict(row, rank_records=records, kind='failed_knot',
                  oom=any(r['status'] == 'oom' for r in records))
    for field in ('peak_allocated_bytes', 'peak_reserved_bytes'):
        result[field] = max((r[field] for r in records if field in r), default=None)
    if result['oom'] or any(r['status'] != 'ok' for r in records):
        result['status'] = 'oom' if result['oom'] else 'error'
        return result
    n = records[0]['samples']
    require(n > 0 and all(r['samples'] == n for r in records), 'sample count mismatch')
    ready = all(r['window_ms'] >= WINDOW_MS and r['energy_mj'] > 0 and r['clock_ack'] and
                r['peak_allocated_bytes'] > 0 and r['peak_reserved_bytes'] >= r['peak_allocated_bytes']
                for r in records)
    if not ready:
        result['status'] = 'invalid_window'
        return result
    result.update(kind='measured_knot', status='ok', samples=n,
                  ms=max(r['window_ms'] for r in records) / n,
                  energy_j=sum(r['energy_mj'] for r in records) / 1000 / n,
                  within_memory_guard=all(max(r['peak_reserved_bytes'], r['nvml_used_snapshot_bytes'])
                                          <= .95 * r['capacity_bytes'] for r in records))
    return result


def gather(dist, world, value):
    rows = [None] * world
    dist.all_gather_object(rows, value)
    return rows


def save_line(stream, row):
    stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + '\n')
    stream.flush()


def run_rounds(meta, rounds, torch, dist, nv, handle, dev, worker, write, stream):
    rank, world = dist.get_rank(), meta['world']
    groups = {}
    for ranks in sorted({ranks for batch in rounds for ranks, _ in batch if len(ranks) > 1}):
        groups[ranks] = dist.new_group(list(ranks), backend='nccl', timeout=timedelta(seconds=90))
    current = None
    runner = None
    complete = True
    for i, batch in enumerate(rounds):
        rows = list(describe(meta, i, batch))
        job = next(((ranks, key) for ranks, key in batch if rank in ranks), None)
        model = batch[0][1].model
        if model != current:
            if runner is not None:
                runner.close()
                runner = None
                gc.collect()
                torch.cuda.empty_cache()
            current = model
        record = dict(rank=rank, status='idle')
        if job:
            ranks, key = job
            activation = meta['tags'][key.op]['cpu_offload']

        def prepare():
            nonlocal runner
            if runner is None:
                runner = Runner(torch, worker, world, model, dev, groups)
            require(runner.offload == gradient_offload(world, model), 'gradient policy drift')
            write(rows[0]['target_mhz'])
            runner.reset()
            torch.cuda.synchronize(dev)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            return dict(status='ready')

        def phase(fn):
            if not job:
                return dict(rank=rank, status='idle')
            try:
                return dict(capture_oom(torch, dev, fn), rank=rank, clock_ack=True)
            except Exception as exc:
                # A peer of the OOM rank may see an aborted NCCL communicator.
                return dict(rank=rank, status='error', reason=f'{type(exc).__name__}: {exc}'[:500])

        if job:
            torch.cuda.reset_peak_memory_stats(dev)
        if world == 8 and rows[0]['target_mhz'] == 0 and hasattr(write, 'reset_all'):
            dist.barrier()
            if rank == 0:
                write.reset_all()
            dist.barrier()
        records = gather(dist, world, phase(prepare))
        if all(r['status'] in ('ready', 'idle') for r in records):
            def warm():
                runner.reset()
                runner.call(key, ranks, rank, activation)
                return dict(status='warmed')
            records = gather(dist, world, phase(warm))
        if all(r['status'] in ('warmed', 'idle') for r in records):
            records = gather(dist, world, phase(lambda: sample(runner, key, ranks, rank, activation, nv, handle, 0)))
        if all(r['status'] in ('ok', 'idle') for r in records):
            # Agree the count across all ranks of a lane outside the timed window.
            if job:
                first = records[rank]
                min_ms = min(records[r]['window_ms'] for r in ranks)
                goal_ms = WINDOW_MS * 3.0 if min_ms < WINDOW_MS else WINDOW_MS
                repeat = max(1, math.ceil(goal_ms / min_ms))
                if first['gradient_offload'] or repeat > 1:
                    def again():
                        result = sample(runner, key, ranks, rank, activation, nv, handle, repeat)
                        result['first_call'] = {k: first[k] for k in ('pcie', 'energy_mj', 'window_ms')}
                        return result
                    record = phase(again)
                else:
                    record = first
            records = gather(dist, world, record)
        for row in rows:
            outcome = receipt(row, [records[r] for r in row['ranks']])
            if outcome['status'] != 'ok':
                complete = False
            if rank == 0:
                save_line(stream, outcome)
        if any(r['status'] not in ('ok', 'idle') for r in records):
            complete = False
            # Only local operations can safely continue after allocator failure.
            # A failed collective may leave a poisoned communicator.
            failed = {r['status'] for r in records} - {'ok', 'idle', 'warmed', 'ready'}
            if failed != {'oom'} or (batch[0][1].op == 'DIT' and batch[0][1].sp > 1):
                return False
            if runner is not None:
                runner.reset()
            gc.collect()
            torch.cuda.empty_cache()
    return complete


def execute(meta, rounds, path):
    world = meta['world']
    rank = int(os.environ['RANK'])
    local = int(os.environ['LOCAL_RANK'])
    require(int(os.environ['WORLD_SIZE']) == world and int(os.environ['LOCAL_WORLD_SIZE']) == 8
            and rank % 8 == local, 'torchrun requires eight ranks per host')
    require(path.parent.is_dir() and not path.exists() and
            not any(path.resolve().is_relative_to(p.resolve()) for p in (R37, DATA / 'arachne_d46_plans_r31')),
            'choose a fresh JSONL outside R31/R37 with an existing parent')
    sys.path.insert(0, str(HERE))
    import generate_hunyuan_aligned_arachne_d46_r37 as g
    import arachne_d46_worker as worker
    require(g.fingerprint() == meta['contract_sha256'], 'R37 replay code drift')
    import torch
    import torch.distributed as dist
    import pynvml as nv

    torch.cuda.set_device(local)
    dev = torch.device('cuda', local)
    require(worker.d.DEVICES[world] in torch.cuda.get_device_name(dev), 'wrong hardware family')
    # Control must still work after a CUDA allocation fails. Only SP groups use NCCL.
    dist.init_process_group('gloo', timeout=timedelta(minutes=10))
    try:
        identity = worker.d.r9.digest([meta, [[asdict(k) for _, k in batch] for batch in rounds], str(path)])
        require(len(set(gather(dist, world, identity))) == 1, 'different plans or output paths across hosts')
        nv.nvmlInit()
        try:
            uuid = str(torch.cuda.get_device_properties(dev).uuid)
            handle = nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith('GPU-') else 'GPU-' + uuid)
            raw_write = worker.clock_device(world, nv.nvmlDeviceGetIndex(handle), nv, handle)
            if world == 8:
                _client = raw_write.client
                def write(target_mhz):
                    if target_mhz != 0:
                        raw_write(target_mhz)
                write.reset_all = lambda: _client.reset_all(also_smi=False)
            else:
                write = raw_write
                write.reset_all = lambda: write(0)
            stream = None
            if rank == 0:
                stream = path.open('x', encoding='utf-8')
            try:
                if stream:
                    save_line(stream, dict(meta, kind='run_header', torch_version=torch.__version__,
                                           cuda_version=torch.version.cuda, device=torch.cuda.get_device_name(dev)))
                dist.barrier()
                try:
                    complete = run_rounds(meta, rounds, torch, dist, nv, handle, dev, worker, write, stream)
                finally:
                    if world == 8:
                        if rank == 0:
                            write.reset_all()
                    else:
                        write(0)
                dist.barrier()
                if stream:
                    save_line(stream, dict(kind='run_end', complete=complete, reset_ack=True))
            finally:
                if stream:
                    stream.close()
        finally:
            nv.nvmlShutdown()
    finally:
        dist.destroy_process_group()
    return 0 if complete else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--platform', choices=PLATFORMS, default='h100_8g')
    parser.add_argument('--models', nargs='+', default=list(MODELS), help='exact names, comma or space separated')
    parser.add_argument('--stages', nargs='+', default=list(STAGES), help='360p 720p 1080p or R37 stage IDs')
    parser.add_argument('--design', choices=('pilot', 'grid'), default='pilot')
    parser.add_argument('--cpu-offload', action='store_true', help='separate activation save/reload diagnostic')
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--dry-run', action='store_true', help='print all scheduled keys on CPU (default)')
    action.add_argument('--execute', action='store_true', help='allocated torchrun workers only')
    parser.add_argument('--estimate-minutes', action='store_true', help='CPU budget summary, combine with --dry-run for keys')
    parser.add_argument('--out', type=Path, help='new JSONL for --execute only')
    args = parser.parse_args(argv)
    if args.execute and (args.estimate_minutes or args.out is None):
        parser.error('--execute requires --out and excludes --estimate-minutes')
    if args.out and not args.execute:
        parser.error('--out is reserved for --execute')
    try:
        models = select(args.models, MODELS)
        stages = select(args.stages, STAGES, STAGE_NAMES)
        meta, rounds = plan(args.platform, models, stages, args.design, args.cpu_offload)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.execute:
        return execute(meta, rounds, args.out)
    doc = dict(meta, kind='plan', gpu_executed=False)
    if args.dry_run or not args.estimate_minutes:
        doc['requests'] = [row for i, batch in enumerate(rounds) for row in describe(meta, i, batch)]
    print(json.dumps(doc, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

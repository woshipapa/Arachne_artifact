"""Explicit torchrun-only D46 worker. Keep device imports out of CPU audit paths."""
from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
import sys
import statistics
import threading
import time

import arachne_d46 as d

v4 = d.v4


class ClockWriter(v4._ClockWriter):
    """Retain the v4 serialized writer and reset-on-close, with per-device rungs."""
    def __init__(self, write, world):
        super().__init__(write)
        self.world = world

    def submit(self, freq, phase, *, cleanup=False):
        mhz = d.target(self.world, freq)
        if not cleanup and self.target == mhz:
            return
        row = dict(phase=phase, target_mhz=mhz, operation='-rgc' if mhz == 0 else '-lgc', ack=False)
        self.audit.append(row)
        self.target = mhz
        self.pending = self.pool.submit(self._transition, row, time.perf_counter(), cleanup)


def clock_device(world, local_rank, nv, handle):
    if world == 8:
        from h100_common_f1 import ClockDaemonClient
        return v4._ClockDevice(ClockDaemonClient(), local_rank, nv, handle)

    def write(freq):
        if d.target(world, freq) == 0:
            nv.nvmlDeviceResetGpuLockedClocks(handle)
        else:
            nv.nvmlDeviceSetGpuLockedClocks(handle, freq, freq)
    return write


class Telemetry:
    """Sample each sensor independently. Preserve unsupported readings and propagate faults."""
    def __init__(self, nv, handle):
        self.nv, self.handle = nv, handle
        self.absent = {}
        self.rows = []
        self.error = None
        self.stop = threading.Event()

    def read(self, key, fn, *args):
        if key in self.absent:
            return d.UNKNOWN
        try:
            return fn(self.handle, *args)
        except self.nv.NVMLError_NotSupported:
            self.absent[key] = 'NVML_ERROR_NOT_SUPPORTED'
            return d.UNKNOWN

    def sample(self):
        nv = self.nv
        mhz = self.read('sm_mhz', nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM)
        watts = self.read('power_w', nv.nvmlDeviceGetPowerUsage)
        reasons = getattr(nv, 'nvmlDeviceGetCurrentClocksEventReasons', None)
        status = self.read('c4_frac', reasons or nv.nvmlDeviceGetCurrentClocksThrottleReasons)
        self.rows.append((time.perf_counter(), mhz, watts / 1000 if watts != d.UNKNOWN else d.UNKNOWN,
                          int(bool(status & 4)) if status != d.UNKNOWN else d.UNKNOWN))

    def loop(self):
        try:
            while not self.stop.wait(0.025):
                self.sample()
        except Exception as exc:
            self.error = exc

    @contextmanager
    def measure(self):
        self.power_limit = self.read('power_limit', self.nv.nvmlDeviceGetEnforcedPowerLimit)
        self.sample()
        thread = threading.Thread(target=self.loop, daemon=True)
        thread.start()
        e0 = self.read('energy_j', self.nv.nvmlDeviceGetTotalEnergyConsumption)
        start = time.perf_counter()
        try:
            yield
        finally:
            self.duration = time.perf_counter() - start
            self.stop.set()
            thread.join()
        e1 = self.read('energy_j', self.nv.nvmlDeviceGetTotalEnergyConsumption)
        if self.error:
            raise self.error
        self.sample()
        self.rows.sort(key=lambda row: row[0])
        if e0 == d.UNKNOWN or e1 == d.UNKNOWN:
            d.require('power_w' not in self.absent, 'neither energy nor power available')
            self.energy = sum((b[0] - a[0]) * (a[2] + b[2]) / 2 for a, b in zip(self.rows, self.rows[1:], strict=False))
            self.energy_source = 'integrated_nvml_power'
        else:
            self.energy = (e1 - e0) / 1000.0
            self.energy_source = 'nvml_total_energy'

    def summary(self, phases):
        def average(values):
            if not values or d.UNKNOWN in values:
                return d.UNKNOWN
            return statistics.mean(values)

        for phase in phases:
            start, end = phase.pop('start_s'), phase.pop('end_s')
            readings = [mhz for ts, mhz, _, _ in self.rows if start <= ts <= end]
            delivered = average(readings)
            target = phase['target_mhz']
            phase.update(delivered_mhz=delivered, samples=len(readings),
                         g_f=delivered / target if target and delivered != d.UNKNOWN else None,
                         theta=phase['active_ms'] / phase['t_switch_ms'])
        return dict(time_s=self.duration, energy_j=self.energy, energy_source=self.energy_source,
                    sm_mhz=average([v[1] for v in self.rows]), power_w=average([v[2] for v in self.rows]),
                    c4_frac=average([v[3] for v in self.rows]), nvml_samples=len(self.rows),
                    power_limit_w=self.power_limit / 1000 if self.power_limit != d.UNKNOWN else d.UNKNOWN,
                    unsupported=self.absent)


def groups(pairs, heads):
    keys = set()
    for _, record in pairs:
        for receipt in record['arms'].values():
            for task in receipt['tasks']:
                if task['args']['task_type'] != 'DIT':
                    continue
                ranks = task['gpus']
                u = math.gcd(heads, len(ranks))
                for i in range(0, len(ranks), u):
                    keys.add(tuple(ranks[i:i + u]))
                for i in range(u):
                    keys.add(tuple(ranks[i::u]))
    return sorted(k for k in keys if len(k) > 1)


def replay(world, config, pairs, args, nv, torch, dist, gloo, handle, writer, dev):
    from arachne_d46_models import build
    rank = dist.get_rank()
    model = config['arms']['native']['space']['model']
    geometry = d.r9.MODELS[model]
    cache = {key: dist.new_group(list(key)) for key in groups(pairs, geometry[1])}
    vae, mod, run_dit, shape = build(model, world, dev, cache, args.save_on_cpu)
    d.require(shape == geometry, 'builder geometry differs from R9')
    if world == 16:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'atc48'))
        from rtx5090_n16_atc48_exec_ga_dags import _CpuGradAccumulator
        grads = _CpuGradAccumulator(mod.parameters(), use_hooks=True)
        reset, flush = grads.reset, grads.flush
    else:
        grads = v4._MicroGradBuffer(mod.parameters(), torch)
        reset, flush = grads.begin_iter, grads.flush_micro_grads
    estimates = {}
    samples = {arm: [] for arm in d.ARMS}

    def compute(task):
        nonlocal work, comm_s
        b, f, w, h = map(int, task['name'].split('_')[:4])
        ranks = task['gpus']
        sp = len(ranks)
        frames = (f + 3) // 4
        if task['args']['task_type'] == 'VAE':
            x = torch.randn((b, 12, math.ceil(frames / sp), h // 8, w // 8),
                            device=dev, dtype=torch.bfloat16) * 0.02
            with torch.no_grad():
                vae(x)
        else:
            tokens = frames * (h // 16) * (w // 16)
            comm_s += run_dit(b, math.ceil(tokens / sp), ranks, rank)
            flush()
            work += v4._rank_flops(task, *shape)

    for row, arm, tasks, dvfs in d.schedule(pairs):
        dag = v4._Dag(tasks, world)
        phases = d.phases(dag, rank, world, dvfs, estimates, args.switch_ms)
        fence = v4._DirectFence(dag, rank, torch, dist, gloo)
        work = 0.0
        comm_s = 0.0
        start = len(writer.audit)
        first = phases[0][1] if phases else dict(target_mhz=0, phase='idle')
        writer.submit(first['target_mhz'], first['phase'])
        setup = writer.wait()
        torch.cuda.synchronize()
        dist.barrier(group=gloo)
        meter = Telemetry(nv, handle)

        def sync_and_sample(meter=meter):
            torch.cuda.synchronize()
            # Even a phase shorter than one polling period gets a boundary reading.
            meter.sample()

        with meter.measure():
            reset()
            mod.zero_grad(set_to_none=True)
            v4._run_phases(phases, fence, writer, compute, sync_and_sample)
            mod.zero_grad(set_to_none=True)
            dist.barrier(group=gloo)
        phase_rows = [p for _, p in phases]
        active_s = sum(p['active_ms'] for p in phase_rows) / 1000
        record = dict(rank=rank, local_rank=int(os.environ['LOCAL_RANK']), attn_flops=work,
                      t_comm_s=comm_s, t_comp_s=max(0, active_s - comm_s),
                      t_wait_s=max(0, meter.duration - active_s),
                      phases=phase_rows, transitions=writer.audit[start:], setup_wait_ms=setup,
                      **meter.summary(phase_rows))
        gathered = [None] * world
        dist.all_gather_object(gathered, record, group=gloo)
        sample = d.observation(row, gathered, world)
        if row['phase'] == 'warmup':
            if not dvfs:
                for item in gathered:
                    for phase in item['phases']:
                        key = v4._phase_key(dag.by_name[phase['phase']])
                        estimates[key] = min(estimates.get(key, math.inf), phase['active_ms'])
        else:
            samples[arm].append(sample)
    if world == 16:
        grads.close()
    return samples


def execute(world, config, pairs, bundle, args):
    rank, local_rank = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    d.require(int(os.environ['WORLD_SIZE']) == world and int(os.environ['LOCAL_WORLD_SIZE']) == 8
              and rank % 8 == local_rank, 'expected eight device workers per node')
    import torch
    import torch.distributed as dist
    import pynvml as nv

    torch.cuda.set_device(local_rank)
    dev = torch.device('cuda', local_rank)
    d.require(d.DEVICES[world] in torch.cuda.get_device_name(dev), 'wrong device family')
    dist.init_process_group(backend='nccl', device_id=dev)
    try:
        gloo = dist.new_group(backend='gloo')
        ids = [None] * world
        dist.all_gather_object(ids, (d.r9.digest(bundle), args.switch_ms, args.save_on_cpu), group=gloo)
        d.require(len(set(ids)) == 1, 'workers received different plans or execution policies')
        nv.nvmlInit()
        try:
            uuid = torch.cuda.get_device_properties(dev).uuid
            uuid = str(uuid)
            handle = nv.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith('GPU-') else 'GPU-' + uuid)
            index = nv.nvmlDeviceGetIndex(handle)
            writer = ClockWriter(clock_device(world, index, nv, handle), world)
            try:
                samples = replay(world, config, pairs, args, nv, torch, dist, gloo, handle, writer, dev)
            finally:
                writer.close()
            dist.barrier(group=gloo)
            if rank == 0:
                doc = d.result(bundle, config, pairs, samples)
                doc.update(device=d.DEVICES[world], world_size=world, switch_ms=args.switch_ms,
                           save_on_cpu=args.save_on_cpu, worker='arachne_d46_worker.replay',
                           fence='v4._DirectFence', interconnect='one node' if world == 8 else 'two nodes')
                d.save(args.out, doc)
        finally:
            nv.nvmlShutdown()
    finally:
        dist.destroy_process_group()

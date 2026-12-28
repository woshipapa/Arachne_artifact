#!/usr/bin/env python3
"""h100_atc47_exec_ga_dags_v4.py (8xH100 80GB HBM3, NVLink4, privileged real -lgc):
Executes REAL unmodified upstream Arachne GA DAG YAMLs across ALL 4 matched arms per D34:
  - Main Baseline : Native_Arachne_GA_Unl  (upstream DitPredictor/VaeSystemPredictor GA DAG, Boost)
  - Main L1+L2    : CS_FreqAware_GA_DVFS   (offline 8xH100 freq-aware GA DAG + per-task -lgc DVFS)
  - Ablation L1   : CS_FreqAware_GA_Unl    (offline freq-aware GA DAG at Boost)
  - Ablation L2   : Native_Arachne_GA_DVFS (original upstream GA DAG + per-task -lgc DVFS)

Strict D31 / D33 / D34 / T28 guarantees:
  - TRUE per-layer Ulysses all_to_all_single + Ring-KV 2D-USP (batch B NEVER flattened!).
  - Automated ISO-FLOP assertion: sum_ranks(attn_flops) == B*4*nh*L_single^2*hd*n_layers on EVERY arm.
  - ABBA post-warmup measurement + delta-only D30 -lgc/-rgc, shared by all four arms.
  - Symmetric BF16 pinned-CPU micro-gradient offload above 8B trainable parameters.
Saves /mnt/nvme_pool/yp/clockstrider_h100_curves_atc11/out/h100_atc47_real_ga_dag_8g_v4.json.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time
import yaml


class _NvmlSampler:
    """25 ms in-iter NVML telemetry sampler: exposes true active SM clock, power, and 0x4 droop."""

    def __init__(self, nv_handle, pynvml_mod, interval_s: float = 0.025) -> None:
        self._h = nv_handle
        self._nv = pynvml_mod
        self._dt = interval_s
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None
        self.sm_samples: list[tuple[float, float]] = []
        self.sms: list[float] = []
        self.pws: list[float] = []
        self.c4s: list[float] = []

    def start(self) -> None:
        self.sm_samples.clear()
        self._stop.clear(); self.sms.clear(); self.pws.clear(); self.c4s.clear()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                sm = float(self._nv.nvmlDeviceGetClockInfo(self._h, self._nv.NVML_CLOCK_SM))
                measured_at = time.perf_counter()
                pw = float(self._nv.nvmlDeviceGetPowerUsage(self._h)) / 1000.0
                c4 = 1.0 if (int(self._nv.nvmlDeviceGetCurrentClocksEventReasons(self._h)) & 0x4) else 0.0
                # Audit 1 P0.5: atomic 3-tuple append prevents unequal array lengths on partial NVML errors
                self.sm_samples.append((measured_at, sm))
                self.sms.append(sm)
                self.pws.append(pw)
                self.c4s.append(c4)
            except Exception:
                pass
            self._stop.wait(self._dt)

    def attach_phase_samples(self, rows):
        # Command acknowledgment is not frequency settlement. Reuse only
        # samples inside the synchronized compute interval, never invent one.
        for row in rows:
            if 'start_s' not in row:
                continue
            start, end = row.pop('start_s'), row.pop('end_s')
            samples = [mhz for ts, mhz in self.sm_samples if start <= ts <= end]
            row['sm_samples'] = len(samples)
            row['observed_sm_mhz'] = statistics.mean(samples) if samples else None

    def stop_summary(self) -> tuple[float, float, float, float]:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=1.0)
        if not self.sms:
            try:
                sm = float(self._nv.nvmlDeviceGetClockInfo(self._h, self._nv.NVML_CLOCK_SM))
                pw = float(self._nv.nvmlDeviceGetPowerUsage(self._h)) / 1000.0
                c4 = 1.0 if (int(self._nv.nvmlDeviceGetCurrentClocksEventReasons(self._h)) & 0x4) else 0.0
                return sm, sm, pw, c4
            except Exception:
                return 0.0, 0.0, 0.0, 0.0
        return (sum(self.sms) / len(self.sms), min(self.sms), sum(self.pws) / len(self.pws), sum(self.c4s) / len(self.c4s))

BASE = "/mnt/nvme_pool/yp/clockstrider_h100_curves_atc11"
for p in (BASE, f"{BASE}/common"):
    if p not in sys.path:
        sys.path.insert(0, p)

N_EXEC_ITERS = 4  # consecutive real upstream iterations per (model, stage)


class _MicroGradBuffer:
    """Keep accumulated BF16 micro-task gradients off GPU for >8B models.

    The executor discards gradients at each DAG boundary, as before. Within a
    DAG, blocking pinned-CPU copies preserve BF16 accumulation across DiT tasks.
    """

    def __init__(self, model_params, torch_mod, offload_micro_grads: bool = False):
        self.params = [p for p in model_params if p.requires_grad]
        self._torch = torch_mod
        self.offload_micro_grads = offload_micro_grads or sum(p.numel() for p in self.params) > 8e9
        self._micro_grad_staging = (
            torch_mod.empty(max(p.numel() for p in self.params), device="cpu", dtype=torch_mod.bfloat16, pin_memory=True)
            if self.offload_micro_grads and self.params else None
        )
        self.shards = [{"p": p, "n": p.numel(), "micro_grad": None, "has_micro_grad": False} for p in self.params]

    def begin_iter(self):
        for s in self.shards:
            s["has_micro_grad"] = False
            s["p"].grad = None

    def flush_micro_grads(self):
        if not self.offload_micro_grads:
            return
        with self._torch.no_grad():
            for s in self.shards:
                p = s["p"]
                if p.grad is not None:
                    if s["micro_grad"] is None:
                        s["micro_grad"] = self._torch.empty(s["n"], device="cpu", dtype=self._torch.bfloat16, pin_memory=True)
                    if s["has_micro_grad"]:
                        staging = self._micro_grad_staging[:s["n"]]
                        staging.copy_(p.grad.reshape(-1), non_blocking=False)
                        s["micro_grad"].add_(staging)
                    else:
                        s["micro_grad"].copy_(p.grad.reshape(-1), non_blocking=False)
                        s["has_micro_grad"] = True
                p.grad = None


class _Dag:
    """Resolve the entire YAML before execution. A source need not precede its user."""

    def __init__(self, tasks, world_size):
        by_name = {t['name']: t for t in tasks}
        if not tasks or len(by_name) != len(tasks):
            raise ValueError('empty DAG or duplicate task name')
        self.parents = {}
        self.destinations = {name: set() for name in by_name}
        for name, task in by_name.items():
            ranks = task['gpus']
            if not ranks or len(set(ranks)) != len(ranks) or not set(ranks) <= set(range(world_size)):
                raise ValueError(f'invalid ranks for {name}: {ranks}')
            args = task['args']
            if args['task_type'].upper() not in ('VAE', 'DIT'):
                raise ValueError(f'unsupported task {name}')
            deps = list(task.get('dependencies') or [])
            source = args.get('data_source_task')
            if source:
                deps.append(source)
            self.parents[name] = tuple(dict.fromkeys(deps))
            for dep in self.parents[name]:
                if dep not in by_name:
                    raise ValueError(f'missing producer {dep} for {name}')
                self.destinations[dep].update(ranks)
        # Preserve upstream order when topological. Skip blocked rows otherwise;
        # never introduce a dependency just because two rows were adjacent.
        self.ordered = []
        self.tags = {}
        while len(self.ordered) < len(tasks):
            for name, task in by_name.items():
                if name not in self.tags and all(p in self.tags for p in self.parents[name]):
                    self.tags[name] = len(self.ordered)
                    self.ordered.append(task)
                    break
            else:
                raise ValueError('cycle in GA dependencies/data sources')
        self.by_name = by_name


class _DirectFence:
    """One Gloo completion token per (producer, participant, consuming rank).

    Same-rank edges use synchronous local completion. Partial overlap still
    needs tokens from *every other* producer. No leader or row barrier.
    """

    def __init__(self, dag, rank, torch, dist, group):
        self.dag, self.rank, self.torch, self.dist, self.group = dag, rank, torch, dist, group
        self.sends = []
        self.ready = set()
        self.local_done = set()

    def before(self, task):
        for dep in self.dag.parents[task['name']]:
            if dep in self.ready:
                continue
            for src in self.dag.by_name[dep]['gpus']:
                if src == self.rank:
                    if dep not in self.local_done:
                        raise RuntimeError(f'local producer {dep} not complete')
                else:
                    buf = self.torch.empty(1, dtype=self.torch.int32, device='cpu')
                    self.dist.recv(buf, src=src, group=self.group, tag=self.dag.tags[dep])
            self.ready.add(dep)

    def complete(self, task):
        # Caller has synchronized device work (including other CUDA streams).
        name = task['name']
        self.local_done.add(name)
        for dst in sorted(self.dag.destinations[name] - {self.rank}):
            buf = self.torch.ones(1, dtype=self.torch.int32, device='cpu')
            req = self.dist.isend(buf, dst=dst, group=self.group, tag=self.dag.tags[name])
            self.sends.append((buf, req))  # retain storage until completion

    def drain(self):
        for _, req in self.sends:
            req.wait()
        self.sends.clear()


def _clock_target(freq):
    # The upstream GA cost table uses its maximum rung as the Boost reference.
    freq = int(freq)
    if freq in (0, 1980):
        return 0
    if not 900 <= freq < 1980:
        raise ValueError(f'invalid H100 clock {freq}')
    return freq


def admit_phase(phase_ms, t_switch_ms):
    if not math.isfinite(t_switch_ms) or t_switch_ms <= 0:
        raise ValueError('t_switch_ms must be finite and positive')
    return math.isfinite(phase_ms) and phase_ms >= 10.0 * t_switch_ms


class _ClockDevice:
    """Only this rank's GPU. A daemon delta of zero may be a no-op, not -rgc."""

    def __init__(self, client, rank, nvml, handle):
        self.client, self.rank, self.nvml, self.handle = client, rank, nvml, handle

    def __call__(self, target):
        if target == 0:
            # Never reset_all: peers can be executing another phase. Fail loudly
            # if rank-local reset is not permitted, rather than claiming Boost.
            self.nvml.nvmlDeviceResetGpuLockedClocks(self.handle)
        else:
            self.client.set_clocks({self.rank: target})


class _ClockWriter:
    """One persistent writer per GPU. The caller owns the requested tail;
    only the writer updates acknowledged state. Never dedup against stale A
    while B is in flight, even when the next request is A again.
    """

    def __init__(self, write):
        self.write = write
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='dvfs')
        self.applied = self.target = self.pending = None
        self.error = None
        self.audit = []

    def _transition(self, row, queued, cleanup):
        if self.error is not None and not cleanup:
            raise RuntimeError('previous clock transition failed') from self.error
        # Drop unstarted, superseded requests. An already-started write is
        # always followed by the newest target on this same worker.
        if row is not self.audit[-1] or row['target_mhz'] == self.applied:
            row['skipped'] = 'superseded' if row is not self.audit[-1] else 'unchanged'
            return
        start = time.perf_counter()
        row['from_mhz'] = self.applied
        try:
            self.write(row['target_mhz'])
            self.applied = row['target_mhz']
            row['ack'] = True
        except Exception as exc:
            self.applied = None
            self.error = exc
            row['error'] = repr(exc)
            raise
        finally:
            end = time.perf_counter()
            row['write_ms'] = (end - start) * 1000
            row['request_to_ack_ms'] = (end - queued) * 1000

    def submit(self, freq, phase, *, cleanup=False):
        target = _clock_target(freq)
        if not cleanup and target == self.target:
            return
        row = dict(phase=phase, target_mhz=target, operation='-rgc' if target == 0 else '-lgc', ack=False)
        self.audit.append(row)
        self.target = target
        self.pending = self.pool.submit(self._transition, row, time.perf_counter(), cleanup)

    def wait(self):
        if self.pending is None:
            return 0.0
        start = time.perf_counter()
        self.pending.result()  # propagate daemon errors before launching work
        elapsed_ms = (time.perf_counter() - start) * 1000
        self.pending = None
        return elapsed_ms

    def close(self):
        try:
            self.wait()
        finally:
            try:
                if self.applied != 0:
                    self.submit(0, 'cleanup', cleanup=True)
                    self.wait()
            finally:
                self.pool.shutdown(wait=True)


def _dit_work(task):
    """Exact unpadded B*L² attention work; groups split heads, never tokens."""
    b, f, w, h = map(int, task['name'].split('_')[:4])
    return b * (((f - 1) // 4 + 1) * (h // 16) * (w // 16)) ** 2


def _rank_flops(task, n_layers, nh, hd):
    return n_layers * 4.0 * (nh / len(task['gpus'])) * _dit_work(task) * hd


def _phase_key(task):
    # Warmup data are reusable only for the same op, B/F/W/H and SP in this cell.
    return (task['args']['task_type'].upper(), *map(int, task['name'].split('_')[:4]), len(task['gpus']))


def _phase_plan(dag, rank, dvfs, estimates, switch_ms, park=False, tail_ms=0.0):
    phases = []
    for task in dag.ordered:
        if rank not in task['gpus']:
            continue
        args = task['args']
        phase_ms = float(args.get('phase_ms', estimates.get(_phase_key(task), 0.0)))
        phases.append((task, task['name'], int(args.get('target_sm_mhz', 0)), phase_ms))
    if park:
        phases.append((None, 'tail_park', 900, tail_ms))
    out = []
    for task, name, requested, ms in phases:
        admitted = dvfs and admit_phase(ms, switch_ms)
        target = _clock_target(requested) if admitted else 0
        out.append((task, dict(phase=name, phase_ms=ms, requested_mhz=requested, target_mhz=target,
                               admitted=admitted, t_switch_ms=switch_ms)))
    return out


def _run_phases(phases, fence, writer, compute, synchronize):
    """First clock was acknowledged before timing. Overlap later writes with
    token transfer, but fence the exact requested clock before launching work.
    """
    for i, (task, row) in enumerate(phases):
        if task is not None:
            fence.before(task)
        row['cw_wait_ms'] = writer.wait()
        row['ack_mhz'] = writer.applied
        if writer.applied != row['target_mhz']:
            raise RuntimeError(f'clock not acknowledged for {row}')
        if task is None:
            break
        start = time.perf_counter()
        compute(task)
        synchronize()
        end = time.perf_counter()
        row.update(active_ms=(end - start) * 1000, start_s=start, end_s=end)
        if i + 1 < len(phases):
            nxt = phases[i + 1][1]
            writer.submit(nxt['target_mhz'], nxt['phase'])
        fence.complete(task)
    fence.drain()


def _native_l2_tasks(native_tasks, cs_tasks, knee_freqs, vae_freq: int = 1650):
    """Apply the same calibrated policy at Native SP, with Boost for unknown SP."""
    matched = {}
    for t in cs_tasks:
        tid = int(t["name"].split("_r")[1].split("_")[0])
        matched[(tid, t["args"]["task_type"].upper(), len(t["gpus"]))] = int(t["args"].get("target_sm_mhz", 0))
    out = []
    for t in native_tasks:
        tid = int(t["name"].split("_r")[1].split("_")[0])
        sp, op = len(t["gpus"]), t["args"]["task_type"].upper()
        if knee_freqs:
            freq = knee_freqs.get(f"r{tid}_sp{sp}", 0) if op == "DIT" else vae_freq
        else:
            freq = matched.get((tid, op, sp), 0)
        out.append({**t, "args": {**t["args"], "target_sm_mhz": _clock_target(freq)}})
    return out


def _worker() -> None:
    import pynvml
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint as ckpt_fn
    from h100_common_f1 import ClockDaemonClient

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    ws = int(os.environ["WORLD_SIZE"])
    assert ws == 8 and rank == local_rank, "v4 requires one worker per GPU on one node"
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=dev)
    gloo = dist.new_group(backend="gloo")
    pynvml.nvmlInit()
    nv_h = pynvml.nvmlDeviceGetHandleByIndex(local_rank)
    clk = ClockDaemonClient()
    switch_ms = float(os.environ.get("ATC47_T_SWITCH_MS", "15.0"))
    admit_phase(0.0, switch_ms)  # reject invalid calibration before warmup

    save_on_cpu = os.environ.get("ATC47_SAVE_ON_CPU", "0") == "1"
    idle_park = os.environ.get("ATC47_IDLE_PARK", "0") == "1"
    out_name = os.environ.get("ATC47_OUT_NAME", "h100_atc47_real_ga_dag_8g_v4.json")
    yaml_dir_name = os.environ.get("ATC47_YAML_DIR", "atc47_ga_yamls")
    summary_name = os.environ.get("ATC47_SUMMARY_NAME", "ga_replan_summary_8g.json")
    yd = Path(f"{BASE}/{yaml_dir_name}")
    out_path = Path(f"{BASE}/out/{out_name}")
    if out_path.exists():
        raise FileExistsError(f"refuse to overwrite existing results: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    replan_sum = json.loads((yd / summary_name).read_text())
    if idle_park:
        assert replan_sum.get("v2_slack_dvfs"), f"Fail-closed: ATC47_IDLE_PARK=1 requires v2 summary, got {summary_name}"

    # ---- True per-layer Ulysses + Ring-KV 2D-USP primitives (ZERO T28!) ----
    class _CommStats:
        a2a_ms = 0.0; ring_ms = 0.0
        @classmethod
        def reset(cls): cls.a2a_ms = 0.0; cls.ring_ms = 0.0

    class _UlyssesA2A(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, pg):
            ctx.pg = pg
            if pg is None or dist.get_world_size(pg) <= 1: return x
            xc = x.contiguous(); out = torch.empty_like(xc)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); dist.all_to_all_single(out, xc, group=pg); e1.record()
            torch.cuda.current_stream().synchronize()
            _CommStats.a2a_ms += float(e0.elapsed_time(e1))
            return out
        @staticmethod
        def backward(ctx, go):
            if ctx.pg is None or dist.get_world_size(ctx.pg) <= 1: return go, None
            goc = go.contiguous(); gi = torch.empty_like(goc)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); dist.all_to_all_single(gi, goc, group=ctx.pg); e1.record()
            torch.cuda.current_stream().synchronize()
            _CommStats.a2a_ms += float(e0.elapsed_time(e1))
            return gi, None

    class _RingExchange(torch.autograd.Function):
        @staticmethod
        def forward(ctx, kv, sr, rr, pg):
            ctx.sr, ctx.rr, ctx.pg = rr, sr, pg
            kvc = kv.contiguous(); out = torch.empty_like(kvc)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for req in dist.batch_isend_irecv([dist.P2POp(dist.isend, kvc, sr, group=pg), dist.P2POp(dist.irecv, out, rr, group=pg)]):
                req.wait()
            e1.record(); torch.cuda.current_stream().synchronize()
            _CommStats.ring_ms += float(e0.elapsed_time(e1))
            return out
        @staticmethod
        def backward(ctx, go):
            goc = go.contiguous(); gi = torch.empty_like(goc)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for req in dist.batch_isend_irecv([dist.P2POp(dist.isend, goc, ctx.sr, group=ctx.pg), dist.P2POp(dist.irecv, gi, ctx.rr, group=ctx.pg)]):
                req.wait()
            e1.record(); torch.cuda.current_stream().synchronize()
            _CommStats.ring_ms += float(e0.elapsed_time(e1))
            return gi, None, None, None

    def _u2d_sdpa(q, k, v, sp_ctx):
        u, r, u_pg, r_pg = sp_ctx["u"], sp_ctx["r"], sp_ctx["u_pg"], sp_ctx["r_pg"]
        B, Sl, nh, hd = q.shape; nhl = nh // u
        if u > 1:
            qkv = torch.stack([q, k, v], dim=0).view(3, B, Sl, u, nhl, hd).permute(3, 0, 1, 4, 2, 5).contiguous()
            qkv = _UlyssesA2A.apply(qkv, u_pg).permute(1, 2, 3, 0, 4, 5).reshape(3, B, nhl, u * Sl, hd)
            qu, ku, vu = qkv[0], qkv[1], qkv[2]
        else:
            qu, ku, vu = q.transpose(1, 2).contiguous(), k.transpose(1, 2).contiguous(), v.transpose(1, 2).contiguous()
        if r == 1:
            ou = F.scaled_dot_product_attention(qu, ku, vu)
        else:
            kvc = torch.stack([ku, vu], dim=0)
            acc = F.scaled_dot_product_attention(qu, kvc[0], kvc[1])
            for _ in range(r - 1):
                kvc = _RingExchange.apply(kvc, sp_ctx["ring_send"], sp_ctx["ring_recv"], r_pg)
                acc = acc + F.scaled_dot_product_attention(qu, kvc[0], kvc[1])
            ou = acc * (1.0 / r)
        if u > 1:
            op = ou.view(B, nhl, u, Sl, hd).permute(2, 0, 3, 1, 4).contiguous()
            return _UlyssesA2A.apply(op, u_pg).permute(1, 2, 0, 3, 4).reshape(B, Sl, nh, hd)
        return ou.transpose(1, 2).contiguous()

    class _RMSNorm(nn.Module):
        def __init__(self, d, eps=1e-6):
            super().__init__(); self.eps = eps; self.weight = nn.Parameter(torch.ones(d))
        def forward(self, x): return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight

    class _VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv3d(12, 96, 3, padding=1); self.n0 = nn.GroupNorm(16, 96); self.c0 = nn.Conv3d(96, 96, 3, padding=1)
            self.d0 = nn.Conv3d(96, 192, (1,3,3), (1,2,2), (0,1,1)); self.n1 = nn.GroupNorm(16, 192); self.c1 = nn.Conv3d(192, 192, 3, padding=1)
            self.d1 = nn.Conv3d(192, 192, (1,3,3), (1,2,2), (0,1,1)); self.dt = nn.Conv3d(192, 192, (3,1,1), (2,1,1), (1,0,0))
            self.n2 = nn.GroupNorm(16, 192); self.c2 = nn.Conv3d(192, 384, 3, padding=1); self.d2 = nn.Conv3d(384, 384, (1,3,3), (1,2,2), (0,1,1))
            self.head = nn.Conv3d(384, 48, 1)
        def forward(self, x):
            h = F.silu(self.n0(self.stem(x))); h = h + F.silu(self.c0(h)); h = self.d0(h)
            h = F.silu(self.n1(h)); h = h + F.silu(self.c1(h)); h = self.d1(h)
            if h.shape[2] >= 3: h = self.dt(h)
            return self.head(self.d2(self.c2(F.silu(self.n2(h)))))

    class _W22(nn.Module):
        def __init__(self, d=3072, nh=24, ffn=14336):
            super().__init__(); self.nh, self.hd = nh, d // nh
            self.n1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6); self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.sqkv = nn.Linear(d, 3*d, bias=False); self.so = nn.Linear(d, d, bias=False)
            self.cq = nn.Linear(d, d, bias=False); self.ckv = nn.Linear(d, 2*d, bias=False); self.co = nn.Linear(d, d, bias=False)
            self.f0 = nn.Linear(d, ffn, bias=False); self.f2 = nn.Linear(ffn, d, bias=False)
        def forward(self, x, ctx, sp_ctx):
            B, S, D = x.shape; qkv = self.sqkv(self.n1(x)).view(B, S, 3, self.nh, self.hd)
            x = x + self.so(_u2d_sdpa(qkv[:,:,0], qkv[:,:,1], qkv[:,:,2], sp_ctx).reshape(B, S, D))
            cq = self.cq(x).view(B, S, self.nh, self.hd).transpose(1, 2)
            ckv = self.ckv(ctx).view(B, ctx.shape[1], 2, self.nh, self.hd)
            x = x + self.co(F.scaled_dot_product_attention(cq, ckv[:,:,0].transpose(1,2), ckv[:,:,1].transpose(1,2)).transpose(1,2).reshape(B, S, D))
            return x + self.f2(F.gelu(self.f0(self.n2(x)), approximate="tanh"))

    class _Cog(nn.Module):
        def __init__(self, d=3072, nh=48, ffn=12288):
            super().__init__(); self.nh, self.hd = nh, d // nh
            self.n1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6); self.n2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
            self.qkv = nn.Linear(d, 3*d, bias=False); self.proj = nn.Linear(d, d, bias=False)
            self.f0 = nn.Linear(d, ffn, bias=False); self.f2 = nn.Linear(ffn, d, bias=False)
        def forward(self, x, sp_ctx):
            B, S, D = x.shape; qkv = self.qkv(self.n1(x)).view(B, S, 3, self.nh, self.hd)
            x = x + self.proj(_u2d_sdpa(qkv[:,:,0], qkv[:,:,1], qkv[:,:,2], sp_ctx).reshape(B, S, D))
            return x + self.f2(F.gelu(self.f0(self.n2(x)), approximate="tanh"))

    class _HyD(nn.Module):
        def __init__(self, d=3072, nh=24, ffn=12288):
            super().__init__(); self.nh, self.hd = nh, d // nh
            self.in1, self.in2, self.tn1, self.tn2 = _RMSNorm(d), _RMSNorm(d), _RMSNorm(d), _RMSNorm(d)
            self.iqkv = nn.Linear(d, 3*d, bias=False); self.io = nn.Linear(d, d, bias=False)
            self.tqkv = nn.Linear(d, 3*d, bias=False); self.txt_out = nn.Linear(d, d, bias=False)
            self.if1, self.if2 = nn.Linear(d, ffn, bias=False), nn.Linear(ffn, d, bias=False)
            self.tf1, self.tf2 = nn.Linear(d, ffn, bias=False), nn.Linear(ffn, d, bias=False)
        def forward(self, img, txt, sp_ctx):
            B, Li, D = img.shape; Lt = txt.shape[1]
            iqkv = self.iqkv(self.in1(img)).view(B, Li, 3, self.nh, self.hd)
            tqkv = self.tqkv(self.tn1(txt)).view(B, Lt, 3, self.nh, self.hd)
            img = img + self.io(_u2d_sdpa(iqkv[:,:,0], iqkv[:,:,1], iqkv[:,:,2], sp_ctx).reshape(B, Li, D))
            txt = txt + self.txt_out(F.scaled_dot_product_attention(tqkv[:,:,0].transpose(1,2), tqkv[:,:,1].transpose(1,2), tqkv[:,:,2].transpose(1,2)).transpose(1,2).reshape(B, Lt, D))
            return img + self.if2(F.gelu(self.if1(self.in2(img)), approximate="tanh")), txt + self.tf2(F.gelu(self.tf1(self.tn2(txt)), approximate="tanh"))

    class _HyS(nn.Module):
        def __init__(self, d=3072, nh=24, ffn=12288):
            super().__init__(); self.nh, self.hd = nh, d // nh; self.n = _RMSNorm(d)
            self.qkv = nn.Linear(d, 3*d, bias=False); self.f1 = nn.Linear(d, ffn, bias=False); self.o = nn.Linear(d+ffn, d, bias=False)
        def forward(self, x, sp_ctx):
            B, S, D = x.shape; h = self.n(x); qkv = self.qkv(h).view(B, S, 3, self.nh, self.hd)
            ao = _u2d_sdpa(qkv[:,:,0], qkv[:,:,1], qkv[:,:,2], sp_ctx).reshape(B, S, D)
            return x + self.o(torch.cat([ao, F.gelu(self.f1(h), approximate="tanh")], dim=-1))

    # Collect all multi-iter specs & pre-create every needed Ulysses/Ring PG across all YAMLs
    only_env = os.environ.get("ATC47_ONLY_CELLS", "").strip()
    allow_set = {x.strip() for x in only_env.split(",") if x.strip()}
    stage_runs = []
    iter_policies = {}
    uniq_pg: set[tuple[int, ...]] = set()
    for sk_full, info in replan_sum["stages"].items():
        if only_env and sk_full not in allow_set:
            continue
        mk, sk = sk_full.split("__", 1)
        pairs = []
        for ir in info["iters"][:N_EXEC_ITERS]:
            it = ir["iter"]
            nat_p = yd / sk_full / "native_ga_8g" / f"schedule_{it}.yaml"
            nat_l2_p = yd / sk_full / "native_ga_8g_l2" / f"schedule_{it}.yaml"
            cs_p = yd / sk_full / "cs_freqaware_8g" / f"schedule_{it}.yaml"
            if not (nat_p.exists() and cs_p.exists()):
                if idle_park:
                    raise FileNotFoundError(f"Fail-closed: missing YAML pair for {sk_full}/it{it}")
                continue
            if idle_park and not nat_l2_p.exists():
                raise FileNotFoundError(f"Fail-closed: missing native_ga_8g_l2 YAML for {sk_full}/it{it}")
            pairs.append((it, ir["h"], ir["w"], ir["clips"], nat_p, cs_p, nat_l2_p if nat_l2_p.exists() else None))
            iter_policies[(sk_full, it)] = ir.get("cs_knee_freqs", {})
            for yp in ([nat_p, cs_p] + ([nat_l2_p] if nat_l2_p.exists() else [])):
                for t in _Dag(yaml.safe_load(yp.read_text())["tasks"], ws).ordered:
                    gs = sorted(t["gpus"]); sp = len(gs)
                    for nh in (12, 24, 40, 48):
                        u = math.gcd(nh, sp); r = sp // u
                        for ri in range(r):
                            if u > 1: uniq_pg.add(tuple(sorted(gs[ri*u:(ri+1)*u])))
                        for ui in range(u):
                            if r > 1: uniq_pg.add(tuple(sorted(gs[ui::u])))
        if pairs:
            stage_runs.append((mk, sk, sk_full, pairs))
    pg_cache = {gk: dist.new_group(list(gk)) for gk in sorted(uniq_pg)}
    if rank == 0:
        print(f"[H100-EXEC-INIT] Pre-created {len(pg_cache)} 2D-USP PGs for {len(stage_runs)} stages x {N_EXEC_ITERS} iters.", flush=True)

    def _sp_ctx(gpus, nh, my_r):
        gs = list(gpus); sp = len(gs); u = math.gcd(nh, sp); r = sp // u
        li = gs.index(my_r); ui, ri = li % u, li // u
        u_r = tuple(sorted(gs[ri*u:(ri+1)*u])); r_r = tuple(sorted(gs[ui::u]))
        return {
            "sp": sp, "u": u, "r": r,
            "u_pg": pg_cache.get(u_r) if u > 1 else None,
            "r_pg": pg_cache.get(r_r) if r > 1 else None,
            "ring_send": r_r[(r_r.index(my_r) + 1) % r] if r > 1 else -1,
            "ring_recv": r_r[(r_r.index(my_r) - 1) % r] if r > 1 else -1,
        }

    torch.manual_seed(2027)
    vae = _VAE().to(dev, dtype=torch.bfloat16).eval()
    for p in vae.parameters(): p.requires_grad_(False)

    def _fwd_ctx():
        return torch.autograd.graph.save_on_cpu(pin_memory=True) if save_on_cpu else contextlib.nullcontext()

    def _build(mk):
        torch.manual_seed(2027)
        if mk == "wan22_5b":
            ml = nn.ModuleList([_W22() for _ in range(30)]).to(dev, dtype=torch.bfloat16).train()
            def _run(B, pl, sc):
                tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
                ctx = torch.randn((B, 64, 3072), device=dev, dtype=torch.bfloat16)*0.02
                x = tk
                with _fwd_ctx():
                    for blk in ml: x = ckpt_fn(blk, x, ctx, sc, use_reentrant=False)
                x.float().pow(2).mean().backward()
            return ml, _run, 24, 30, 128
        if mk == "cogvideox_5b":
            ml = nn.ModuleList([_Cog() for _ in range(42)]).to(dev, dtype=torch.bfloat16).train()
            def _run(B, pl, sc):
                tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
                x = tk
                with _fwd_ctx():
                    for blk in ml: x = ckpt_fn(blk, x, sc, use_reentrant=False)
                x.float().pow(2).mean().backward()
            return ml, _run, 48, 42, 64
        hd = nn.ModuleList([_HyD() for _ in range(20)]).to(dev, dtype=torch.bfloat16).train()
        hs = nn.ModuleList([_HyS() for _ in range(40)]).to(dev, dtype=torch.bfloat16).train()
        ml = nn.ModuleList([hd, hs])
        def _run(B, pl, sc):
            tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
            t0_ = torch.randn((B, 64, 3072), device=dev, dtype=torch.bfloat16)*0.02
            img, tx = tk, t0_
            with _fwd_ctx():
                for blk in hd: img, tx = ckpt_fn(blk, img, tx, sc, use_reentrant=False)
                x = img
                for blk in hs: x = ckpt_fn(blk, x, sc, use_reentrant=False)
            x.float().pow(2).mean().backward()
        return ml, _run, 24, 60, 128

    def _build_wan21_1_3b():
        """Authentic upstream Arachne trained_models/wan == Wan2.1-T2V-1.3B: 30L, d=1536, nh=12, hd=128, ffn=8960."""
        torch.manual_seed(2027)
        ml = nn.ModuleList([_W22(1536, 12, 8960) for _ in range(30)]).to(dev, dtype=torch.bfloat16).train()
        def _run(B, pl, sc):
            tk = (torch.randn((B, pl, 1536), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
            ctx = torch.randn((B, 64, 1536), device=dev, dtype=torch.bfloat16)*0.02
            x = tk
            with _fwd_ctx():
                for blk in ml: x = ckpt_fn(blk, x, ctx, sc, use_reentrant=False)
            x.float().pow(2).mean().backward()
        return ml, _run, 12, 30, 128

    def _build_wan21():
        """Wan2.1-T2V-14B: 40L, d=5120, nh=40, hd=128, ffn=13824."""
        torch.manual_seed(2027)
        ml = nn.ModuleList([_W22(5120, 40, 13824) for _ in range(40)]).to(dev, dtype=torch.bfloat16).train()
        def _run(B, pl, sc):
            tk = (torch.randn((B, pl, 5120), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
            ctx = torch.randn((B, 64, 5120), device=dev, dtype=torch.bfloat16)*0.02
            x = tk
            with _fwd_ctx():
                for blk in ml: x = ckpt_fn(blk, x, ctx, sc, use_reentrant=False)
            x.float().pow(2).mean().backward()
        return ml, _run, 40, 40, 128

    builders = {
        "hunyuan_60l": lambda: _build("hunyuan_60l"),
        "wan21_1_3b": _build_wan21_1_3b,
        "wan21_14b": _build_wan21,
        "wan22_5b": lambda: _build("wan22_5b"),
        "cogvideox_5b": lambda: _build("cogvideox_5b"),
    }

    def _prepare_dag_clock(tasks, dvfs, estimates, doc=None):
        dag = _Dag(tasks, ws)
        doc = doc or {}
        park = idle_park and rank in doc.get('tail_park_ranks', [])
        tail_ms = 1000.0 * float(doc.get('tail_wait_s', {}).get(str(rank), 0.0))
        phases = _phase_plan(dag, rank, dvfs, estimates, switch_ms, park, tail_ms)
        first = phases[0][1] if phases else {'phase': 'idle', 'target_mhz': 0}
        start = len(dclk.audit)
        dclk.submit(first['target_mhz'], first['phase'])
        setup_ms = dclk.wait()
        dist.barrier(group=gloo)
        return dag, phases, start, setup_ms

    def _exec_dag(prepared, mod, run_dit, nh, n_layers, hd, micro_grads):
        dag, phases, start, setup_ms = prepared
        fence = _DirectFence(dag, rank, torch, dist, gloo)
        my_flops = 0.0; my_comm_s = 0.0
        micro_grads.begin_iter()
        mod.zero_grad(set_to_none=True)

        def compute(t):
            nonlocal my_flops, my_comm_s
            gs = list(t["gpus"]); sp = len(gs); op = t["args"]["task_type"].upper()
            ps = t["name"].split("_"); b, f, w, hh = int(ps[0]), int(ps[1]), int(ps[2]), int(ps[3])
            if op == "VAE":
                lt_t = max(1, (f - 1) // 4 + 1); sub_t = max(1, (lt_t + sp - 1) // sp)
                vx = torch.randn((b, 12, sub_t, hh//8, w//8), device=dev, dtype=torch.bfloat16)*0.02
                with torch.no_grad(): _ = vae(vx)
                del vx
            else:
                l_s = ((f - 1) // 4 + 1) * (hh // 16) * (w // 16)
                pad_lt = (l_s + sp - 1) // sp
                _CommStats.reset()
                run_dit(b, pad_lt, _sp_ctx(gs, nh, rank))
                micro_grads.flush_micro_grads()
                torch.cuda.empty_cache()
                my_comm_s += (_CommStats.a2a_ms + _CommStats.ring_ms) / 1000.0
                my_flops += _rank_flops(t, n_layers, nh, hd)
        _run_phases(phases, fence, dclk, compute, torch.cuda.synchronize)
        dist.barrier(group=gloo)
        mod.zero_grad(set_to_none=True)
        rows = [row for _, row in phases]
        transitions = dclk.audit[start:]
        cw_wait_ms = sum(row['cw_wait_ms'] for row in rows)
        active_s = sum(row.get('active_ms', 0.0) for row in rows) / 1000.0
        audit = dict(rank=rank, setup_wait_ms=setup_ms, cw_wait_ms=cw_wait_ms,
                     transitions=transitions, phases=rows)
        return my_flops, my_comm_s, active_s, sum(r["ack"] for r in transitions), cw_wait_ms, audit

    dclk = _ClockWriter(_ClockDevice(clk, local_rank, pynvml, nv_h))
    results = {
        "executor_version": 4, "t_switch_ms": switch_ms, "phase_threshold_ms": 10.0 * switch_ms,
        "boost_target_mhz": 0, "dependency_fence": "direct_producer_tokens",
        "suite": "atc47_v4_direct_fence_dvfs_8g",
        "v2_slack_dvfs": bool(replan_sum.get("v2_slack_dvfs", False)),
        "lookahead_async_cascade_dvfs": True,
        "idle_park_enabled": idle_park,
        "yaml_dir": yd.name,
        "t28_fixed": True,
        "uses_real_upstream_ga_dags": True,
        "save_on_cpu_activations": save_on_cpu,
        "n_exec_iters_per_stage": N_EXEC_ITERS,
        "d34_reporting": {
            "main_baseline": "Native_Arachne_GA_Unl",
            "main_l1_plus_l2": "CS_FreqAware_GA_DVFS",
            "ablation_l1_only": "CS_FreqAware_GA_Unl",
            "ablation_l2_only": "Native_Arachne_GA_DVFS",
        },
        "d36_breakdown_buckets": ["t_comp_s", "t_comm_s", "t_wait_s", "energy_j", "sm_mhz", "c4"],
        "cells": {},
    }

    try:
        for mk in ("hunyuan_60l", "wan21_1_3b", "wan21_14b", "wan22_5b", "cogvideox_5b"):
            m_runs = [x for x in stage_runs if x[0] == mk]
            if not m_runs: continue
            mod, run_dit, nh, n_layers, hd = builders[mk]()
            micro_grads = _MicroGradBuffer(mod.parameters(), torch)
            results.setdefault("gradient_offload", {})[mk] = {
                "enabled": micro_grads.offload_micro_grads,
                "trainable_params": sum(p.numel() for p in micro_grads.params),
                "policy": "BF16 pinned-CPU micro-task accumulation for >8B parameters; identical on all four arms",
            }
            for _, sk, cid, pairs in m_runs:
                names = ["Native_Arachne_GA_Unl", "CS_FreqAware_GA_Unl", "Native_Arachne_GA_DVFS", "CS_FreqAware_GA_DVFS"]
                acc = {n: {"ts": [], "es": [], "comms": [], "flops": [], "sms": [], "min_sms": [], "pws": [], "c4s": [], "cws": [], "nws": [], "audit": []} for n in names}
                pr_acc = {n: [{"tc": 0.0, "tm": 0.0, "tw": 0.0, "ej": 0.0, "sm": 0.0, "min_sm": 0.0, "pw": 0.0, "c4": 0.0, "n": 0} for _ in range(ws)] for n in names}
                sampler = _NvmlSampler(nv_h, pynvml, interval_s=0.025)
                # Legacy YAML has slack but no phase durations. Use the minimum
                # unlocked warmup per shape across participants, never total DAG
                # time or slack. Unknown shapes fail closed (no frequency lock).
                estimates = {}
                for path in dict.fromkeys(pairs[0][4:6]):
                    warm_tasks = yaml.safe_load(path.read_text())["tasks"]
                    prep = _prepare_dag_clock(warm_tasks, False, {})
                    warm = _exec_dag(prep, mod, run_dit, nh, n_layers, hd, micro_grads)[-1]
                    for row in warm['phases']:
                        key = _phase_key(prep[0].by_name[row['phase']])
                        estimates[key] = min(estimates.get(key, math.inf), row['active_ms'])
                gathered = [None] * ws
                dist.all_gather_object(gathered, estimates, group=gloo)
                for timings in gathered:
                    for key, ms in timings.items():
                        estimates[key] = min(estimates.get(key, math.inf), ms)
                for idx, (it, hh, w, clips, nat_p, cs_p, nat_l2_p) in enumerate(pairs):
                    nat_doc = yaml.safe_load(nat_p.read_text())
                    cs_doc = yaml.safe_load(cs_p.read_text())
                    nat_tasks = nat_doc["tasks"]
                    cs_tasks = cs_doc["tasks"]
                    if nat_l2_p is not None and nat_l2_p.exists():
                        nat_l2_doc = yaml.safe_load(nat_l2_p.read_text())
                        native_l2 = nat_l2_doc["tasks"]
                    else:
                        native_l2 = _native_l2_tasks(nat_tasks, cs_tasks, iter_policies[(cid, it)], replan_sum.get("vae_cs_freq_mhz", 1650))
                        nat_l2_doc = {}
                    exp_fl = n_layers * 4 * nh * hd * sum(
                        _dit_work(t) for t in nat_tasks if t['args']['task_type'].upper() == 'DIT')
                    arm_cfg = [
                        ("Native_Arachne_GA_Unl", nat_tasks, False, nat_doc),
                        ("CS_FreqAware_GA_Unl", cs_tasks, False, cs_doc),
                        ("Native_Arachne_GA_DVFS", native_l2, True, nat_l2_doc),
                        ("CS_FreqAware_GA_DVFS", cs_tasks, True, cs_doc),
                    ]
                    if idx % 2 == 1:
                        arm_cfg = list(reversed(arm_cfg))
                    for aname, ts, dv, doc in arm_cfg:
                        # First component lock is set once outside the measured window.
                        prep = _prepare_dag_clock(ts, dv, estimates, doc)
                        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(nv_h)
                        sampler.start()
                        t0 = time.monotonic()
                        mf, mc, ma, ncw, cw_ms, audit = _exec_dag(prep, mod, run_dit, nh, n_layers, hd, micro_grads)
                        sm_r, min_sm_r, pw_r, c4_r = sampler.stop_summary()
                        de = max(0, pynvml.nvmlDeviceGetTotalEnergyConsumption(nv_h) - e0) / 1000.0
                        dt = time.monotonic() - t0
                        sampler.attach_phase_samples(audit["phases"])
                        rec = [None] * ws
                        dist.all_gather_object(rec, (mf, mc, ma, de, sm_r, min_sm_r, pw_r, c4_r, ncw, cw_ms, audit), group=gloo)
                        fr = math.fsum(x[0] for x in rec) / exp_fl
                        if not math.isclose(fr, 1.0, rel_tol=1e-12):
                            raise RuntimeError(f"FLOP FAIL {cid}/it{it}/{aname}: {fr}")
                        if rank == 0:
                            acc[aname]["ts"].append(dt)
                            acc[aname]["es"].append(sum(x[3] for x in rec))
                            acc[aname]["comms"].append(max(x[1] for x in rec))
                            acc[aname]["flops"].append(math.fsum(x[0] for x in rec))
                            acc[aname]["sms"].append(sum(x[4] for x in rec) / ws)
                            acc[aname]["min_sms"].append(min(x[5] for x in rec))
                            acc[aname]["pws"].append(sum(x[6] for x in rec))
                            acc[aname]["c4s"].append(sum(x[7] for x in rec) / ws)
                            acc[aname]["nws"].append(sum(x[8] for x in rec))
                            acc[aname]["cws"].append(max(x[9] for x in rec))
                            acc[aname]['audit'].append({'iter': it, 'ranks': [x[10] for x in rec]})
                            for g, (_, cm_s, act_s, ej, smv, ms_v, pwv, c4v, _, _, _) in enumerate(rec):
                                pr = pr_acc[aname][g]
                                pr["tc"] += max(0.0, act_s - cm_s); pr["tm"] += cm_s; pr["tw"] += max(0.0, dt - act_s)
                                pr["ej"] += ej; pr["sm"] += smv; pr["min_sm"] += ms_v; pr["pw"] += pwv; pr["c4"] += c4v; pr["n"] += 1
                if rank == 0:
                    arms_out = {}
                    for n in names:
                        da = acc[n]
                        rstats = [{"rank": g, "t_comp_s": round(pr["tc"]/max(1,pr["n"]), 5), "t_comm_s": round(pr["tm"]/max(1,pr["n"]), 5),
                                   "t_wait_s": round(pr["tw"]/max(1,pr["n"]), 5), "energy_j": round(pr["ej"]/max(1,pr["n"]), 3),
                                   "sm_mhz": round(pr["sm"]/max(1,pr["n"]), 1), "min_sm_mhz": round(pr["min_sm"]/max(1,pr["n"]), 1),
                                   "power_w": round(pr["pw"]/max(1,pr["n"]), 1), "c4": round(pr["c4"]/max(1,pr["n"]), 3)}
                                  for g, pr in enumerate(pr_acc[n])]
                        arms_out[n] = {
                            "mean_s": round(statistics.mean(da["ts"]), 4),
                            "std_s": round(statistics.pstdev(da["ts"]), 4),
                            "mean_j": round(statistics.mean(da["es"]), 2),
                            "comm_s_mean": round(statistics.mean(da["comms"]), 4),
                            "sm_mhz_mean": round(statistics.mean(da["sms"]), 1),
                            "min_sm_mhz_mean": round(statistics.mean(da["min_sms"]), 1),
                            "power_w_all8": round(statistics.mean(da["pws"]), 1),
                            "c4_frac": round(statistics.mean(da["c4s"]), 3),
                            "cw_wait_ms_max": round(max(da["cws"]), 3),
                            "n_clk_writes_total": int(sum(da["nws"])),
                            "clock_audit": da["audit"],
                            "attn_tflops": round(statistics.mean(da["flops"]) / 1e12, 3),
                            "rank_stats": rstats,
                        }
                    bt, be, bf = arms_out["Native_Arachne_GA_Unl"]["mean_s"], arms_out["Native_Arachne_GA_Unl"]["mean_j"], arms_out["Native_Arachne_GA_Unl"]["attn_tflops"]
                    for n, v in arms_out.items():
                        v["attn_flops_ratio_vs_nat"] = round(v["attn_tflops"] / max(1e-9, bf), 6)
                        v["delta_t_pct"] = round((v["mean_s"] / bt - 1.0) * 100.0, 2)
                        v["delta_e_pct"] = round((v["mean_j"] / be - 1.0) * 100.0, 2)
                        v["edp_ratio"] = round((v["mean_s"] * v["mean_j"]) / (bt * be), 4)
                        v["is_dual_win"] = (v["delta_t_pct"] < 0.0 and v["delta_e_pct"] < 0.0)
                    results["cells"][cid] = {"n_iters": len(pairs), "arms": arms_out}
                    out_path.write_text(json.dumps(results, indent=2))
                    nat = arms_out["Native_Arachne_GA_Unl"]; csf = arms_out["CS_FreqAware_GA_DVFS"]
                    l1 = arms_out["CS_FreqAware_GA_Unl"]; l2 = arms_out["Native_Arachne_GA_DVFS"]
                    print(
                        f"[M] {cid:28s} FLOP_r={csf['attn_flops_ratio_vs_nat']:.4f} | "
                        f"MAIN Nat={nat['mean_s']:.2f}s/{nat['mean_j']:.0f}J -> L1+L2={csf['mean_s']:.2f}s({csf['delta_t_pct']:+.2f}%T/{csf['delta_e_pct']:+.2f}%E) | "
                        f"ABL L1={l1['delta_t_pct']:+.2f}%T/{l1['delta_e_pct']:+.2f}%E, L2={l2['delta_t_pct']:+.2f}%T/{l2['delta_e_pct']:+.2f}%E",
                        flush=True,
                    )
            del mod, run_dit, micro_grads
            gc.collect(); torch.cuda.empty_cache()
        if rank == 0:
            print(f"\n[DONE] Saved {out_path}", flush=True)
    finally:
        try:
            dclk.close()
        finally:
            pynvml.nvmlShutdown()
            dist.destroy_process_group()


def main() -> None:
    if os.environ.get("ATC47_EXEC_WORKER") == "1":
        _worker(); return
    env = dict(os.environ, ATC47_EXEC_WORKER="1", PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    rc = subprocess.call(
        [sys.executable, "-m", "torch.distributed.run", "--nproc_per_node=8", "--master_port=29633", __file__],
        env=env,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()

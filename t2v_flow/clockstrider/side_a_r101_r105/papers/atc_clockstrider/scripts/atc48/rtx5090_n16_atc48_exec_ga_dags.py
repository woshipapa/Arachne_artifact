#!/usr/bin/env python3
"""rtx5090_n16_atc48_exec_ga_dags.py (16xRTX 5090 32GB GDDR7, Dual-400G RoCEv2 RDMA):
Executes multi-iteration REAL upstream Arachne GA DAG YAMLs (from atc48_step2_fit_predictor_and_ga_dags.py)
across ALL 4 matched arms per D34:
  - Main Baseline : Native_5090_GA_Unl   (freq-blind 5090 predictor GA DAG, Boost)
  - Main L1+L2    : CS_5090_GA_DVFS      (freq-aware 5090 predictor GA DAG + real per-task -lgc DVFS)
  - Ablation L1   : CS_5090_GA_Unl       (freq-aware GA DAG at Boost)
  - Ablation L2   : Native_5090_GA_DVFS  (baseline GA DAG + real per-task -lgc DVFS)
Strict D31 / D33 / D34 / T28 guarantees:
  - TRUE per-layer Ulysses all_to_all_single + Ring-KV 2D-USP (batch B NEVER flattened!).
  - Automated ISO-FLOP assertion: sum_ranks(attn_flops) == B*4*nh*L_single^2*hd*n_layers on EVERY arm.
  - Real per-GPU nvidia-smi -lgc/-rgc DVFS on 2-node 16x5090 RDMA; saves 5090_n16_atc48_real_ga_dag.json.
"""
from __future__ import annotations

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
        self.sms: list[float] = []
        self.pws: list[float] = []
        self.c4s: list[float] = []

    def start(self) -> None:
        self._stop.clear(); self.sms.clear(); self.pws.clear(); self.c4s.clear()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.sms.append(float(self._nv.nvmlDeviceGetClockInfo(self._h, self._nv.NVML_CLOCK_SM)))
                self.pws.append(float(self._nv.nvmlDeviceGetPowerUsage(self._h)) / 1000.0)
                self.c4s.append(1.0 if (int(self._nv.nvmlDeviceGetCurrentClocksEventReasons(self._h)) & 0x4) else 0.0)
            except Exception:
                pass
            self._stop.wait(self._dt)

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

import pynvml
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as ckpt_fn

ROOT = Path("/datapool/clockstrider_curves_atc11")
sys.path.insert(0, str(ROOT))
import rtx5090_n16_atc48_step1_profile_costs as a48  # noqa: E402

N_EXEC_ITERS = 4  # consecutive real upstream iterations per (model, stage)


class _CpuGradAccumulator:
    """Accumulate BF16 leaf gradients on CPU as each layer finishes backward.

    Blocking D2H copies into reusable pinned buffers finish before CPU addition,
    staging reuse, or releasing .grad; no GPU copy of the gradient is allocated.
    First contributions are copied, subsequent microbatches/tasks are added in
    parameter dtype, and only DAG boundaries reset the sums. Clearing .grad is
    safe in a post-accumulate hook (unlike a pre-accumulation Tensor hook).

    There is no DDP/ZeRO parameter reducer or optimizer in this executor: USP
    collectives act on activation gradients, and parameter sums are discarded at
    DAG end. A future reducer/optimizer must consume iter_grads() explicitly.
    """

    def __init__(self, params, *, use_hooks: bool = True) -> None:
        self.params = [p for p in params if p.requires_grad]
        self.buffers = [None] * len(self.params)
        self._has_grad = [False] * len(self.params)
        self._staging = None
        self._max_numel = max((p.numel() for p in self.params), default=0)
        self._hooks = []
        try:
            if use_hooks:
                for i, p in enumerate(self.params):
                    self._hooks.append(p.register_post_accumulate_grad_hook(
                        lambda param, i=i: self._accumulate(i, param)))
        except Exception:
            self.close()
            raise

    def reset(self) -> None:
        for i, p in enumerate(self.params):
            p.grad = None
            self._has_grad[i] = False

    @torch.no_grad()
    def _accumulate(self, i, p) -> None:
        if p.grad is None:
            return
        grad = p.grad.detach()
        if self.buffers[i] is None:
            self.buffers[i] = torch.empty_like(grad, device="cpu", pin_memory=grad.is_cuda)
        if self._has_grad[i]:
            if self._staging is None or self._staging.dtype != grad.dtype:
                self._staging = torch.empty(self._max_numel, device="cpu", dtype=grad.dtype, pin_memory=grad.is_cuda)
            staging = self._staging[:grad.numel()].view_as(grad)
            staging.copy_(grad, non_blocking=False)
            self.buffers[i].add_(staging)
        else:
            self.buffers[i].copy_(grad, non_blocking=False)
            self._has_grad[i] = True
        p.grad = None

    def flush(self) -> None:
        # Hooked parameters are already clear: no double accumulation. With
        # hooks disabled this retains the original post-task offload policy.
        for i, p in enumerate(self.params):
            self._accumulate(i, p)

    def iter_grads(self):
        for p, buf, has_grad in zip(self.params, self.buffers, self._has_grad):
            if has_grad:
                yield p, buf

    def close(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()
        self.reset()
        self.buffers.clear()
        self._has_grad.clear()
        self._staging = None
        self.params.clear()


def _topo_order(tasks):
    indeg = {t["name"]: 0 for t in tasks}; succ = {t["name"]: [] for t in tasks}
    by_n = {t["name"]: t for t in tasks}
    for t in tasks:
        for d in t.get("dependencies", []):
            if d in by_n: succ[d].append(t["name"]); indeg[t["name"]] += 1
    q = [t["name"] for t in tasks if indeg[t["name"]] == 0]
    out = []
    while q:
        u = q.pop(0); out.append(by_n[u])
        for v in succ[u]:
            indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    return out


def main() -> None:
    # One policy for warmup and ALL Nat/CS arms, models, stages and DAG nodes.
    # Set to 0 only to reproduce the original post-task offload memory envelope.
    hook_env = os.environ.get("ATC48_CPU_GRAD_HOOKS", "1").strip()
    if hook_env not in ("0", "1"):
        raise ValueError("ATC48_CPU_GRAD_HOOKS must be 0 or 1")
    cpu_grad_hooks = hook_env == "1"
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    ws = int(os.environ["WORLD_SIZE"])
    assert ws == 16
    torch.cuda.set_device(local_rank)
    dev = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", device_id=dev)
    gloo = dist.new_group(backend="gloo")
    pynvml.nvmlInit()
    nv_h = pynvml.nvmlDeviceGetHandleByIndex(local_rank)

    yd = ROOT / "atc48_ga_yamls"
    out_path = ROOT / "out" / "5090_n16_atc48_real_ga_dag.json"
    replan = json.loads((yd / "atc48_5090_ga_summary.json").read_text())

    # Collect all needed Ulysses/Ring PGs across all YAML iterations
    only_env = os.environ.get("ATC48_ONLY_CELLS", "").strip()
    allow_set = {x.strip() for x in only_env.split(",") if x.strip()}
    uniq_pg: set[tuple[int, ...]] = set()
    stage_runs = []
    for sk_full, info in replan["stages"].items():
        if only_env and sk_full not in allow_set:
            continue
        mk, sk = sk_full.split("__", 1)
        it_list = info["iters"][:N_EXEC_ITERS]
        pair_list = []
        for ir in it_list:
            it = ir["iter"]
            np_ = yd / sk_full / "native_5090_ga" / f"schedule_{it}.yaml"
            cp_ = yd / sk_full / "cs_5090_freqaware_ga" / f"schedule_{it}.yaml"
            if not (np_.exists() and cp_.exists()): continue
            pair_list.append((it, np_, cp_))
            for yp in (np_, cp_):
                for t in yaml.safe_load(yp.read_text())["tasks"]:
                    gs = sorted(t["gpus"]); sp = len(gs)
                    for nh in (24, 40, 48):
                        u = math.gcd(nh, sp); r = sp // u
                        for ri in range(r):
                            if u > 1: uniq_pg.add(tuple(sorted(gs[ri*u:(ri+1)*u])))
                        for ui in range(u):
                            if r > 1: uniq_pg.add(tuple(sorted(gs[ui::u])))
        if pair_list:
            stage_runs.append((mk, sk, sk_full, pair_list))
    pg_cache = {gk: dist.new_group(list(gk)) for gk in sorted(uniq_pg)}
    if rank == 0:
        print(f"[5090-EXEC-INIT] Pre-created {len(pg_cache)} 2D-USP PGs for {len(stage_runs)} stages x {N_EXEC_ITERS} iters.", flush=True)

    def _sp_ctx(gpus, nh, my_r):
        sp = len(gpus); u = math.gcd(nh, sp); r = sp // u
        li = gpus.index(my_r); ui, ri = li % u, li // u
        u_r = tuple(sorted(gpus[ri*u:(ri+1)*u])); r_r = tuple(sorted(gpus[ui::u]))
        return {
            "sp": sp, "u": u, "r": r,
            "u_pg": pg_cache.get(u_r) if u > 1 else None,
            "r_pg": pg_cache.get(r_r) if r > 1 else None,
            "ring_send": r_r[(r_r.index(my_r) + 1) % r] if r > 1 else -1,
            "ring_recv": r_r[(r_r.index(my_r) - 1) % r] if r > 1 else -1,
        }

    torch.manual_seed(2027)
    vae = a48._VAE().to(dev, dtype=torch.bfloat16).eval()
    for p in vae.parameters(): p.requires_grad_(False)

    def _build(mk):
        torch.manual_seed(2027)
        if mk == "wan22_5b":
            ml = nn.ModuleList([a48._W22() for _ in range(30)]).to(dev, dtype=torch.bfloat16).train()
            def _run(B, pl, sc):
                tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
                ctx = torch.randn((B, 64, 3072), device=dev, dtype=torch.bfloat16)*0.02
                x = tk
                for blk in ml: x = ckpt_fn(blk, x, ctx, sc, use_reentrant=False)
                x.float().pow(2).mean().backward()
            return ml, _run, 24, 30, 128
        if mk == "cogvideox_5b":
            ml = nn.ModuleList([a48._Cog() for _ in range(42)]).to(dev, dtype=torch.bfloat16).train()
            def _run(B, pl, sc):
                tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
                x = tk
                for blk in ml: x = ckpt_fn(blk, x, sc, use_reentrant=False)
                x.float().pow(2).mean().backward()
            return ml, _run, 48, 42, 64
        hd = nn.ModuleList([a48._HyD() for _ in range(20)]).to(dev, dtype=torch.bfloat16).train()
        hs = nn.ModuleList([a48._HyS() for _ in range(40)]).to(dev, dtype=torch.bfloat16).train()
        ml = nn.ModuleList([hd, hs])
        def _run(B, pl, sc):
            tk = (torch.randn((B, pl, 3072), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
            t0_ = torch.randn((B, 64, 3072), device=dev, dtype=torch.bfloat16)*0.02
            img, tx = tk, t0_
            for blk in hd: img, tx = ckpt_fn(blk, img, tx, sc, use_reentrant=False)
            x = img
            for blk in hs: x = ckpt_fn(blk, x, sc, use_reentrant=False)
            x.float().pow(2).mean().backward()
        return ml, _run, 24, 60, 128

    def _build_wan21():
        """Wan2.1-T2V-14B: 40L, d=5120, nh=40, hd=128, ffn=13824."""
        torch.manual_seed(2027)
        ml = nn.ModuleList([a48._W22(5120, 40, 13824) for _ in range(40)]).to(dev, dtype=torch.bfloat16).train()
        def _run(B, pl, sc):
            tk = (torch.randn((B, pl, 5120), device=dev, dtype=torch.bfloat16)*0.02).requires_grad_(True)
            ctx = torch.randn((B, 64, 5120), device=dev, dtype=torch.bfloat16)*0.02
            x = tk
            for blk in ml: x = ckpt_fn(blk, x, ctx, sc, use_reentrant=False)
            x.float().pow(2).mean().backward()
        return ml, _run, 40, 40, 128

    builders = {
        "hunyuan_60l": lambda: _build("hunyuan_60l"),
        "wan21_14b": _build_wan21,
        "wan22_5b": lambda: _build("wan22_5b"),
        "cogvideox_5b": lambda: _build("cogvideox_5b"),
    }

    def _exec_dag(tasks, mod, grad_acc, run_dit, nh, n_layers, hd, use_dvfs: bool, default_dit_f: int = 1800):
        # Truly concurrent per-rank DAG execution: ZERO global barrier between independent tasks!
        # Cross-GPU DAG dependencies use non-blocking gloo isend / blocking recv 1-int32 tokens.
        ordered = _topo_order(tasks)
        t_idx = {t["name"]: i for i, t in enumerate(ordered)}
        by_n = {t["name"]: t for t in ordered}
        succ_map: dict[str, list[dict]] = {t["name"]: [] for t in ordered}
        for t in ordered:
            for d in t.get("dependencies", []):
                if d in succ_map:
                    succ_map[d].append(t)
        my_tasks = [t for t in ordered if rank in t["gpus"]]
        my_flops = 0.0; my_comm_s = 0.0; my_active_s = 0.0
        cur_f = 0
        send_reqs = []
        seen_dep_recvs: set[str] = set()
        grad_acc.reset()
        dist.barrier(group=gloo)
        if use_dvfs and not my_tasks:
            a48._set_local_clock(local_rank, 1650); cur_f = 1650
        for t in my_tasks:
            gs = list(t["gpus"]); sp = len(gs); op = t["args"]["task_type"].upper()
            ps = t["name"].split("_"); b, f, w, hh = int(ps[0]), int(ps[1]), int(ps[2]), int(ps[3])
            # Wait ONLY for cross-GPU dependencies that this rank did not run itself
            for d_name in t.get("dependencies", []):
                d = by_n.get(d_name)
                if d is not None and rank not in d["gpus"] and d_name not in seen_dep_recvs:
                    seen_dep_recvs.add(d_name)
                    tok = torch.zeros(1, dtype=torch.int32)
                    dist.recv(tok, src=d["gpus"][0], group=gloo, tag=t_idx[d_name] * 32 + rank)
            if use_dvfs:
                tf = int(t["args"].get("target_sm_mhz", 1650 if op == "VAE" else default_dit_f))
                if tf != cur_f:
                    a48._set_local_clock(local_rank, tf); cur_f = tf
            ta0 = time.monotonic()
            if op == "VAE":
                lt_t = max(1, (f - 1) // 4 + 1); sub_t = max(1, (lt_t + sp - 1) // sp)
                vx = torch.randn((b, 12, sub_t, hh//8, w//8), device=dev, dtype=torch.bfloat16)*0.02
                with torch.no_grad(): vae_out = vae(vx)
                del vx, vae_out
            else:
                l_s = ((f - 1) // 4 + 1) * (hh // 16) * (w // 16)
                pad_lt = (l_s + sp - 1) // sp
                a48._CommStats.reset()
                run_dit(b, pad_lt, _sp_ctx(gs, nh, rank))
                # Hooks offload during backward on every arm, inside timing;
                # flush is a no-op for those grads and a fallback if hooks are off.
                grad_acc.flush()
                my_comm_s += (a48._CommStats.a2a_ms + a48._CommStats.ring_ms) / 1000.0
                my_flops += n_layers * b * 4.0 * (nh / sp) * (float(l_s) ** 2) * hd
            torch.cuda.synchronize()
            my_active_s += time.monotonic() - ta0
            # Notify downstream consumer ranks not in this task's GPU set (non-blocking)
            if rank == gs[0]:
                sent_dsts = set()
                for c in succ_map[t["name"]]:
                    for cr in c["gpus"]:
                        if cr not in gs and cr not in sent_dsts:
                            sent_dsts.add(cr)
                            buf = torch.ones(1, dtype=torch.int32)
                            send_reqs.append((buf, dist.isend(buf, dst=cr, group=gloo, tag=t_idx[t["name"]] * 32 + cr)))
        if use_dvfs and cur_f != 1650:
            a48._set_local_clock(local_rank, 1650); cur_f = 1650
        for _, rq in send_reqs:
            rq.wait()
        dist.barrier(group=gloo)
        grad_acc.reset()
        return my_flops, my_comm_s, my_active_s

    results = {
        "suite": "rtx5090_16gpu_atc48_real_ga_dag_d34_4arms",
        "t28_fixed": True,
        "uses_real_upstream_ga_dags": True,
        "cpu_grad_post_accumulate_hooks": cpu_grad_hooks,
        "n_exec_iters_per_stage": N_EXEC_ITERS,
        "d34_reporting": {
            "main_baseline": "Native_5090_GA_Unl",
            "main_l1_plus_l2": "CS_5090_GA_DVFS",
            "ablation_l1_only": "CS_5090_GA_Unl",
            "ablation_l2_only": "Native_5090_GA_DVFS",
        },
        "d36_breakdown_buckets": ["t_comp_s", "t_comm_s", "t_wait_s", "energy_j", "sm_mhz", "c4"],
        "stages": {},
    }

    grad_acc = None
    try:
        for mk in ("hunyuan_60l", "wan21_14b", "wan22_5b", "cogvideox_5b"):
            m_runs = [x for x in stage_runs if x[0] == mk]
            if not m_runs: continue
            mod, run_dit, nh, n_layers, hd = builders[mk]()
            grad_acc = _CpuGradAccumulator(mod.parameters(), use_hooks=cpu_grad_hooks)
            for _, sk, sk_full, pairs in m_runs:
                arm_names = ["Native_5090_GA_Unl", "CS_5090_GA_Unl", "Native_5090_GA_DVFS", "CS_5090_GA_DVFS"]
                acc = {n: {"ts": [], "es": [], "comms": [], "flops": [], "sms": [], "min_sms": [], "pws": [], "c4s": []} for n in arm_names}
                pr_acc = {n: [{"tc": 0.0, "tm": 0.0, "tw": 0.0, "ej": 0.0, "sm": 0.0, "min_sm": 0.0, "pw": 0.0, "c4": 0.0, "n": 0} for _ in range(ws)] for n in arm_names}
                sampler = _NvmlSampler(nv_h, pynvml, interval_s=0.025)
                # Warmup first iteration outside timer
                wt0 = yaml.safe_load(pairs[0][1].read_text())["tasks"]
                _exec_dag(wt0, mod, grad_acc, run_dit, nh, n_layers, hd, False)
                for p_idx, (it, np_, cp_) in enumerate(pairs):
                    nat_t = yaml.safe_load(np_.read_text())["tasks"]
                    cs_t = yaml.safe_load(cp_.read_text())["tasks"]
                    exp_fl = 0.0
                    for t in nat_t:
                        if t["args"]["task_type"].upper() == "DIT":
                            ps = t["name"].split("_"); b, f, w, hh = int(ps[0]), int(ps[1]), int(ps[2]), int(ps[3])
                            exp_fl += n_layers * b * 4.0 * nh * (float(((f-1)//4+1)*(hh//16)*(w//16))**2) * hd
                    arm_cfg = [
                        ("Native_5090_GA_Unl", nat_t, False),
                        ("CS_5090_GA_Unl", cs_t, False),
                        ("Native_5090_GA_DVFS", nat_t, True),
                        ("CS_5090_GA_DVFS", cs_t, True),
                    ]
                    if p_idx % 2 == 1:
                        arm_cfg = list(reversed(arm_cfg))
                    for aname, ts, dv in arm_cfg:
                        if not dv:
                            a48._set_local_clock(local_rank, 0)
                        dist.barrier(group=gloo)
                        e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(nv_h)
                        sampler.start()
                        t0 = time.monotonic()
                        mf, mc, ma = _exec_dag(ts, mod, grad_acc, run_dit, nh, n_layers, hd, dv)
                        sm_r, min_sm_r, pw_r, c4_r = sampler.stop_summary()
                        de = max(0, pynvml.nvmlDeviceGetTotalEnergyConsumption(nv_h) - e0) / 1000.0
                        dt = time.monotonic() - t0
                        rec = [None] * ws
                        dist.all_gather_object(rec, (mf, mc, ma, de, sm_r, min_sm_r, pw_r, c4_r), group=gloo)
                        fr = sum(x[0] for x in rec) / max(1e-9, exp_fl)
                        assert abs(fr - 1.0) < 1e-4, f"FLOP FAIL {sk_full}/it{it}/{aname}: {fr}"
                        if rank == 0:
                            acc[aname]["ts"].append(dt); acc[aname]["es"].append(sum(x[3] for x in rec))
                            acc[aname]["comms"].append(max(x[1] for x in rec)); acc[aname]["flops"].append(sum(x[0] for x in rec))
                            acc[aname]["sms"].append(sum(x[4] for x in rec) / ws); acc[aname]["min_sms"].append(min(x[5] for x in rec))
                            acc[aname]["pws"].append(sum(x[6] for x in rec)); acc[aname]["c4s"].append(sum(x[7] for x in rec) / ws)
                            for g, (_, cm_s, act_s, ej, smv, ms_v, pwv, c4v) in enumerate(rec):
                                pr = pr_acc[aname][g]
                                pr["tc"] += max(0.0, act_s - cm_s); pr["tm"] += cm_s; pr["tw"] += max(0.0, dt - act_s)
                                pr["ej"] += ej; pr["sm"] += smv; pr["min_sm"] += ms_v; pr["pw"] += pwv; pr["c4"] += c4v; pr["n"] += 1
                a48._set_local_clock(local_rank, 0)
                if rank == 0:
                    ao = {}
                    for n in arm_names:
                        da = acc[n]
                        rstats = [{"rank": g, "t_comp_s": round(pr["tc"]/max(1,pr["n"]), 5), "t_comm_s": round(pr["tm"]/max(1,pr["n"]), 5),
                                   "t_wait_s": round(pr["tw"]/max(1,pr["n"]), 5), "energy_j": round(pr["ej"]/max(1,pr["n"]), 3),
                                   "sm_mhz": round(pr["sm"]/max(1,pr["n"]), 1), "min_sm_mhz": round(pr["min_sm"]/max(1,pr["n"]), 1),
                                   "power_w": round(pr["pw"]/max(1,pr["n"]), 1), "c4": round(pr["c4"]/max(1,pr["n"]), 3)}
                                  for g, pr in enumerate(pr_acc[n])]
                        ao[n] = {"mean_s": round(statistics.mean(da["ts"]), 4), "std_s": round(statistics.pstdev(da["ts"]), 4),
                                 "mean_j": round(statistics.mean(da["es"]), 2), "comm_s_mean": round(statistics.mean(da["comms"]), 4),
                                 "sm_mhz_mean": round(statistics.mean(da["sms"]), 1), "min_sm_mhz_mean": round(statistics.mean(da["min_sms"]), 1),
                                 "power_w_all16": round(statistics.mean(da["pws"]), 1), "c4_frac": round(statistics.mean(da["c4s"]), 3),
                                 "attn_tflops": round(statistics.mean(da["flops"]) / 1e12, 3), "rank_stats": rstats}
                    bt, be, bf = ao["Native_5090_GA_Unl"]["mean_s"], ao["Native_5090_GA_Unl"]["mean_j"], ao["Native_5090_GA_Unl"]["attn_tflops"]
                    for n, v in ao.items():
                        v["attn_flops_ratio_vs_nat"] = round(v["attn_tflops"] / max(1e-9, bf), 6)
                        v["delta_t_pct"] = round((v["mean_s"] / bt - 1.0) * 100.0, 2)
                        v["delta_e_pct"] = round((v["mean_j"] / be - 1.0) * 100.0, 2)
                        v["edp_ratio"] = round((v["mean_s"] * v["mean_j"]) / (bt * be), 4)
                        v["is_dual_win"] = (v["delta_t_pct"] < 0.0 and v["delta_e_pct"] < 0.0)
                    results["stages"][sk_full] = {"n_iters": len(pairs), "arms": ao}
                    out_path.write_text(json.dumps(results, indent=2))
                    nat = ao["Native_5090_GA_Unl"]; csf = ao["CS_5090_GA_DVFS"]
                    l1 = ao["CS_5090_GA_Unl"]; l2 = ao["Native_5090_GA_DVFS"]
                    print(f"[M-5090] {sk_full:28s} FLOP_r={csf['attn_flops_ratio_vs_nat']:.4f} | MAIN Nat={nat['mean_s']:.2f}s/{nat['mean_j']:.0f}J -> L1+L2={csf['mean_s']:.2f}s({csf['delta_t_pct']:+.2f}%T/{csf['delta_e_pct']:+.2f}%E) | ABL L1={l1['delta_t_pct']:+.2f}%T/{l1['delta_e_pct']:+.2f}%E, L2={l2['delta_t_pct']:+.2f}%T/{l2['delta_e_pct']:+.2f}%E", flush=True)
            grad_acc.close()
            grad_acc = None
            del run_dit, mod; gc.collect(); torch.cuda.empty_cache()
        if rank == 0:
            print(f"\n[DONE] Saved {out_path}", flush=True)
    finally:
        if grad_acc is not None:
            grad_acc.close()
        a48._set_local_clock(local_rank, 0)
        try: pynvml.nvmlShutdown()
        except Exception: pass
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

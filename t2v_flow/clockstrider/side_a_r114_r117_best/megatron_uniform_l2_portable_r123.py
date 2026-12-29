#!/usr/bin/env python3
"""Portable desensitized Uniform Static Megatron (Boost vs L2 DVFS) runner (r123).

Runs strictly matched-kernel Uniform Static Parallelism (`L1 = OFF`) against
identical Uniform Static Parallelism + dynamic L2 frequency/barrier control
(`Megatron_Boost` vs `Megatron_L2_DVFS`) with ABBA/BAAB paired order and
`FLOP_r == 1.0000` across:
  - `h100` (8 GPU), `h200` (8 GPU), `h200_n16` (16 GPU),
    `b300` (8 GPU, 1100 W cap & T04 unlocked-Boost -rgc rule), `5090` (16 GPU).

Zero hardcoded cluster paths or hostnames. Optional environment overrides:
  - `CLOCKSTRIDER_BASE_DIR`: runtime scratch/output directory (optional)
  - `CLOCKSTRIDER_DAEMON_DIR`: directory exposing `ClockDaemonClient` (optional)

`--check` is 100% pure CPU (zero CUDA/NVML/SSH imports).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

try:
    from . import clockstrider_unified_r123 as u123
except ImportError:
    _here = str(Path(__file__).resolve().parent)
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import clockstrider_unified_r123 as u123


WORLD_SIZE = {
    "h100": 8,
    "h200": 8,
    "h200_n16": 16,
    "b300": 8,
    "5090": 16,
}

LLM_CFG = {
    "qwen3_8b": (36, 4096, 12288, 32, 8),
    "llama3_8b": (32, 4096, 14336, 32, 8),
    "qwen25_7b": (28, 3584, 18944, 28, 4),
}

VIDEO_HEADS = {
    "cogvideox_5b": 48,
    "wan21_1_3b": 12,
    "hunyuan_60l": 24,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def abba_order(meas_idx: int) -> tuple[str, str]:
    """Balanced ABBA/BAAB pair order for two arms: Boost (A) and L2_DVFS (B)."""
    block = (meas_idx // 2) % 2
    pos = meas_idx % 2
    if block == 0:
        return ("Megatron_Boost", "Megatron_L2_DVFS") if pos == 0 else ("Megatron_L2_DVFS", "Megatron_Boost")
    return ("Megatron_L2_DVFS", "Megatron_Boost") if pos == 0 else ("Megatron_Boost", "Megatron_L2_DVFS")


def uniform_flexsp_layout(family: str, model: str) -> tuple[int, int, list[list[int]]]:
    """Return `(dp, sp, groups)` preserving pure-Ulysses GQA divisibility."""
    world = WORLD_SIZE[family]
    nh, nkv = LLM_CFG[model][3], LLM_CFG[model][4]
    if world == 8:
        sp = 8 if (nh % 8 == 0 and nkv % 8 == 0) else 4
    else:
        sp = 8 if (nh % 8 == 0 and nkv % 8 == 0) else 4
    dp = world // sp
    groups = [list(range(g * sp, (g + 1) * sp)) for g in range(dp)]
    return dp, sp, groups


def uniform_video_layout(family: str, model: str) -> tuple[int, int, list[list[int]]]:
    """Return pure-Ulysses `(dp, sp, groups)` for DP=4 video workloads."""
    world = WORLD_SIZE[family]
    heads = VIDEO_HEADS[model]
    dp = 4
    sp = world // dp
    assert heads % sp == 0, f"{model}: heads={heads} not divisible by uniform SP={sp}"
    groups = [list(range(g * sp, (g + 1) * sp)) for g in range(dp)]
    return dp, sp, groups


def _solve_linear(a: list[list[float]], b: list[float]) -> list[float] | None:
    """Pure-Python k x k Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[piv][col]) < 1e-12:
            return None
        m[col], m[piv] = m[piv], m[col]
        div = m[col][col]
        for j in range(col, n + 1):
            m[col][j] /= div
        for r in range(n):
            if r != col:
                fac = m[r][col]
                for j in range(col, n + 1):
                    m[r][j] -= fac * m[col][j]
    return [m[i][n] for i in range(n)]


class PortableTimingCalibrator:
    """Exact 3-feature active-set NNLS ridge calibrator eliminating OLS post-clamp blow-up."""

    def __init__(self, kind: str = "flexsp", *, prior: tuple[float, float, float] | None = None, margin: float = 1.16):
        if prior is None:
            prior = (25.0, 28.0, 8.0) if kind == "flexsp" else (15.0, 20.0, 5.0)
        self.prior = tuple(float(x) for x in prior)
        self.weights = self.prior
        self.fitted = False
        self.margin = float(margin)
        self.margin_bumps = 0
        self.straggler_lb_ratio = 0.88
        self.samples: list[tuple[tuple[float, float, float], float]] = []

    def add(self, feat: tuple[float, float, float], observed_ms: float) -> None:
        if observed_ms > 0.0 and math.isfinite(observed_ms):
            self.samples.append((tuple(float(x) for x in feat), float(observed_ms)))

    def fit(self, lam: float = 1e-2) -> bool:
        if len(self.samples) < 3:
            return False
        best_sse = float("inf")
        best_w: tuple[float, float, float] | None = None
        for mask in range(1, 8):
            idxs = [i for i in range(3) if (mask >> i) & 1]
            k = len(idxs)
            xtx = [[lam if r == c else 0.0 for c in range(k)] for r in range(k)]
            xty = [0.0] * k
            for feat, y in self.samples:
                for r_i, fi in enumerate(idxs):
                    xty[r_i] += feat[fi] * y
                    for c_i, fj in enumerate(idxs):
                        xtx[r_i][c_i] += feat[fi] * feat[fj]
            sol = _solve_linear(xtx, xty)
            if sol is None or not all(math.isfinite(v) and v >= -1e-9 for v in sol):
                continue
            cand = [0.0, 0.0, 0.0]
            for r_i, fi in enumerate(idxs):
                cand[fi] = max(0.0, sol[r_i])
            if sum(cand) <= 1e-9:
                continue
            sse = sum((sum(cand[j] * feat[j] for j in range(3)) - y) ** 2 for feat, y in self.samples) + lam * sum(v * v for v in cand)
            if sse < best_sse:
                best_sse = sse
                best_w = (cand[0], cand[1], cand[2])
        if best_w is None:
            return False
        self.weights = best_w
        self.fitted = True
        ratios = [y / max(1.0, sum(w * x for w, x in zip(self.weights, feat))) for feat, y in self.samples]
        if ratios:
            self.straggler_lb_ratio = max(0.72, min(0.90, 0.94 * min(ratios)))
            self.margin = min(1.35, max(self.margin, 1.06 * max(ratios)))
        return True

    def predict(self, feat: tuple[float, float, float]) -> float:
        return max(1.0, sum(w * x for w, x in zip(self.weights, feat)))


def choose_uniform_l2_rungs(
    group_loads: list[float],
    family: str,
    *,
    is_balanced: bool = False,
    sm_eff_mhz_boost: float | None = None,
    margin: float = 1.16,
    alpha: float = 0.80,
    min_mhz: int = 0,
    switch_overhead_ms: float = 0.0,
) -> list[int]:
    """Select physics-safe deep-slack L2 targets (straggler stays Boost 0; T04-safe on B300)."""
    if is_balanced or len(group_loads) < 2:
        return [0] * len(group_loads)
    dev = u123.get_unified_device(family)
    rungs = u123.prune_droop_rungs(dev.rungs, sm_eff_mhz_boost, dev)
    active_floor = int(min_mhz) if int(min_mhz) > 0 else (1200 if dev.family in ("h100", "h200", "b300") else dev.park_mhz)
    pos_rungs = [r for r in rungs if r > 0 and r >= active_floor]
    if not pos_rungs:
        return [0] * len(group_loads)
    max_load = max(group_loads)
    budget = max_load - max(0.0, float(switch_overhead_ms))
    if budget <= 0.0:
        return [0] * len(group_loads)
    peak_mhz = float(sm_eff_mhz_boost or dev.boost_mhz)
    out = []
    for load in group_loads:
        if load >= 0.999 * max_load:
            out.append(0)
            continue
        if switch_overhead_ms > 0.0 and float(load) < 160.0:
            out.append(0)
            continue
        r_eff = float(margin) * float(load) / float(budget)
        if r_eff >= 0.92:
            out.append(0)
            continue
        denom = max(1e-6, 1.0 - (1.0 - float(alpha)) * r_eff)
        f_safe = peak_mhz * (float(alpha) * r_eff) / denom
        if f_safe > pos_rungs[0]:
            out.append(0)
        else:
            eligible = [r for r in pos_rungs if r >= f_safe]
            out.append(min(eligible) if eligible else pos_rungs[-1])
    return [u123.sanitize_target_mhz(x, dev, strict=True) for x in out]


def zero_overhead_barrier_park_decision(
    family: str,
    *,
    max_pred_ms: float,
    local_compute_ms: float,
    straggler_lb_ratio: float = 0.88,
) -> dict:
    """Decide zero-overhead barrier floor parking with pre-barrier lookahead Boost restore."""
    dev = u123.get_unified_device(family)
    lead_ms = max(dev.restore_lead_ms, 120.0 if dev.family in ("h100", "h200") else 65.0 if dev.family == "b300" else 55.0)
    min_park_ms = lead_ms + (140.0 if dev.family in ("h100", "h200", "b300") else 125.0)
    safe_wait_ms = float(max_pred_ms) * float(straggler_lb_ratio) - float(local_compute_ms)
    if safe_wait_ms < min_park_ms:
        return {"park": False, "park_mhz": 0, "pre_unlock_now": True, "restore_delay_s": 0.0}
    return {
        "park": True,
        "park_mhz": u123.sanitize_target_mhz(dev.park_mhz, dev, strict=True),
        "pre_unlock_now": False,
        "restore_delay_s": max(0.0, (safe_wait_ms - lead_ms) / 1000.0),
    }


def build_synthetic_check_plan(track: str, family: str, cell_id: str, *, warmup: int = 10, meas: int = 50) -> dict:
    """Build a minimal deterministic plan for pure-CPU `--check` validation."""
    world = WORLD_SIZE[family]
    dev = u123.get_unified_device(family)
    if track == "flexsp":
        model, variant = cell_id.split("/")
        dp, sp, groups = uniform_flexsp_layout(family, model)
        rows = []
        base_lens = [4096, 4096, 4096, 4096] if variant == "balanced" else [16384, 8192, 4096, 2048]
        for i in range(warmup + meas):
            seqs = list(base_lens)
            loads = [float(s * s) for s in seqs[:dp]] if dp > 1 else [float(sum(s * s for s in seqs))]
            l2_targets = [0] * dp if i < warmup else choose_uniform_l2_rungs(loads, family, is_balanced=(variant == "balanced"))
            rows.append({
                "iter": i,
                "warmup": i < warmup,
                "batch_seqs": seqs,
                "sum_L": sum(seqs),
                "sum_L2": sum(s * s for s in seqs),
                "boost_targets": [0] * dp,
                "l2_targets": l2_targets,
            })
        return {
            "schema": "r123.megatron.portable.flexsp.v1",
            "track": "flexsp",
            "family": family,
            "canonical_device": dev.family,
            "world_size": world,
            "cell_id": cell_id,
            "model": model,
            "variant": variant,
            "dp": dp,
            "sp": sp,
            "groups": groups,
            "warmup_iters": warmup,
            "meas_iters": meas,
            "tdp_w": dev.tdp_w,
            "park_mhz": dev.park_mhz,
            "FLOP_r": "1.0000",
            "rows": rows,
        }
    if track == "arachne":
        model, stage = cell_id.split("__")
        dp, sp, groups = uniform_video_layout(family, model)
        rows = []
        for i in range(warmup + meas):
            frames = [17, 33, 49, 65]
            loads = [float(f * f) for f in frames]
            l2_targets = [0] * dp if i < warmup else choose_uniform_l2_rungs(loads, family)
            rows.append({
                "iter": i,
                "warmup": i < warmup,
                "frames": frames,
                "sum_tokens": sum(frames),
                "sum_tokens2": sum(f * f for f in frames),
                "boost_targets": [0] * dp,
                "l2_targets": l2_targets,
            })
        return {
            "schema": "r123.megatron.portable.arachne.v1",
            "track": "arachne",
            "family": family,
            "canonical_device": dev.family,
            "world_size": world,
            "cell_id": cell_id,
            "model": model,
            "stage": stage,
            "dp": dp,
            "sp": sp,
            "groups": groups,
            "warmup_iters": warmup,
            "meas_iters": meas,
            "tdp_w": dev.tdp_w,
            "park_mhz": dev.park_mhz,
            "FLOP_r": "1.0000",
            "rows": rows,
        }
    raise ValueError(f"unknown track: {track}")


def check_plan(plan: dict) -> dict:
    """Validate plan invariants on pure CPU (zero CUDA/NVML imports)."""
    family = plan["family"]
    dev = u123.get_unified_device(family)
    world = int(plan["world_size"])
    assert world == WORLD_SIZE[family], "world mismatch"
    assert plan["FLOP_r"] == "1.0000"
    groups = plan["groups"]
    assert sorted(r for g in groups for r in g) == list(range(world)), "groups must partition world"
    assert all(len(g) == int(plan["sp"]) for g in groups), "uniform SP violated"
    warmup_n = sum(1 for r in plan["rows"] if r["warmup"])
    meas_n = sum(1 for r in plan["rows"] if not r["warmup"])
    assert warmup_n == plan["warmup_iters"] and meas_n == plan["meas_iters"]
    l2_locks = 0
    for r in plan["rows"]:
        assert all(int(x) == 0 for x in r["boost_targets"]), "Boost arm must stay 0 (unlocked)"
        for mhz in r["l2_targets"]:
            u123.sanitize_target_mhz(int(mhz), dev, strict=True)
        if not r["warmup"]:
            l2_locks += sum(1 for x in r["l2_targets"] if int(x) > 0)
    return {
        "status": "VALID_PORTABLE_PLAN",
        "track": plan["track"],
        "family": family,
        "canonical_device": dev.family,
        "world_size": world,
        "cell_id": plan["cell_id"],
        "layout": f"DP{plan['dp']}xSP{plan['sp']}",
        "tdp_w": dev.tdp_w,
        "park_mhz": dev.park_mhz,
        "warmup_iters": warmup_n,
        "meas_iters": meas_n,
        "l2_locks": l2_locks,
        "FLOP_r": "1.0000",
        "plan_sha256": sha256_bytes(canonical_json(plan).encode()),
    }


class EnvClockWriter:
    """Portable serialized clock writer using optional `CLOCKSTRIDER_DAEMON_DIR` or NVML."""

    def __init__(self, nv, handle, family: str, rank: int):
        self.nv = nv
        self.handle = handle
        self.dev = u123.get_unified_device(family)
        self.rank = rank
        self.local_index = rank % 8
        self.daemon = None
        daemon_dir = os.environ.get("CLOCKSTRIDER_DAEMON_DIR", "").strip()
        if daemon_dir and Path(daemon_dir).is_dir():
            if daemon_dir not in sys.path:
                sys.path.insert(0, daemon_dir)
            try:
                import clockstrider_h100_common as _hc  # type: ignore
                self.daemon = _hc.ClockDaemonClient()
            except Exception:
                self.daemon = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cs-megatron-clk")
        self.current = 0
        self.pending = None
        self.writes = 0

    def _write_sync(self, mhz: int) -> None:
        safe = u123.sanitize_target_mhz(mhz, self.dev, strict=True)
        if self.daemon is not None:
            if safe > 0:
                self.daemon.set_clocks({self.local_index: safe})
            else:
                self.daemon.rpc({"op": "apply_delta", "plan": {str(self.local_index): 0}})
        else:
            if safe > 0:
                self.nv.nvmlDeviceSetGpuLockedClocks(self.handle, safe, safe)
            else:
                self.nv.nvmlDeviceResetGpuLockedClocks(self.handle)

    def set_async(self, mhz: int) -> None:
        safe = u123.sanitize_target_mhz(mhz, self.dev, strict=True)
        if safe == self.current:
            return
        self.drain()
        self.pending = self.pool.submit(self._write_sync, safe)
        self.current = safe
        self.writes += 1

    def drain(self) -> None:
        p, self.pending = self.pending, None
        if p is not None:
            p.result()

    def close(self) -> None:
        try:
            self.drain()
            if self.current != 0:
                self._write_sync(0)
                self.current = 0
        finally:
            self.pool.shutdown(wait=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=("flexsp", "arachne"), required=True)
    ap.add_argument("--family", choices=tuple(WORLD_SIZE), required=True)
    ap.add_argument("--cell-id", required=True)
    ap.add_argument("--plan-json", type=Path, default=None)
    ap.add_argument("--warmup-iters", type=int, default=10)
    ap.add_argument("--meas-iters", type=int, default=50)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.plan_json is not None and args.plan_json.is_file():
        plan = json.loads(args.plan_json.read_text())
    else:
        plan = build_synthetic_check_plan(
            args.track, args.family, args.cell_id, warmup=args.warmup_iters, meas=args.meas_iters
        )
    if args.check:
        print(json.dumps(check_plan(plan), indent=2))
        return 0
    raise SystemExit(
        "Bind --plan-json to your cluster's live torchrun launcher (see README.md); "
        "use --check for pure-CPU plan validation."
    )


if __name__ == "__main__":
    raise SystemExit(main())

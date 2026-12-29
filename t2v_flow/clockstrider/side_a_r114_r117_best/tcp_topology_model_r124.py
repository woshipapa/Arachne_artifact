#!/usr/bin/env python3
"""Paper-faithful TCP/RDMA TopologyModel calibration and Priority-1 split fairness (r124).

Fixes two dual-node evaluation pitfalls when running upstream Arachne on TCP clusters
(e.g., 16xH200 Gloo/TCP in #221 and 16xH100 25GbE TCP):

1. Symmetric Priority-1 within-node split enumeration (`{0: k}`, `{1: k}`):
   Upstream `_generate_split_plans` omits single-machine splits when >=2 machines have
   free GPUs (due to Python `-0 == 0` in `gpus[-0:]`). Both `Baseline` (`native`) and
   `ClockStrider` (`L1`/`joint`) MUST share `fair_priority1_split_plans` so `Baseline`
   is never forced into artificial cross-node splits.

2. Target-fabric calibrated `TopologyModel` (`1 + A_k * exp(-B_k * overlap)`):
   Upstream `TopologyModel.__init__` ignores `params_file` and hardcodes 400Gbps
   InfiniBand parameters `{'A': 0.211386, 'B': 1.479047}` (`1.048x-1.211x` penalty).
   On TCP Ethernet, leaving `A=0.2114` causes GA's beam search (`lookahead=20s`) to
   prefer immediate cross-node TCP splits over waiting 0.5-2.0s for a single node,
   inflating `Baseline` to 71.16 s/iter (`-83.5%` strawman speedup on 16xH200).
   This module calibrates `(A_k, B_k)` directly from pilot intra- vs cross-node
   timings in Arachne's exact exponential-overlap functional form.

Pure Python 3.10+ stdlib only; zero private hostnames or paths.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import math
import statistics
from typing import Any, Iterable


def fair_priority1_split_plans(
    k: int,
    machine_groups: dict[int, list[int]],
) -> list[dict[int, int]]:
    """Enumerate all feasible `{machine_id: count}` splits (`count > 0`, `sum == k`).

    Includes single-machine `{0: k}` and `{1: k}` candidates (Arachne Sec. 4.3
    Priority-1 within-node placement) without passing `count == 0` to upstream's
    `gpus[-count:]` slice.
    """
    if k <= 0:
        return []
    machines = sorted(machine_groups.keys())
    available = {m: len(machine_groups[m]) for m in machines}
    if sum(available.values()) < k:
        return []

    plans_out: list[dict[int, int]] = []

    def _rec(idx: int, rem: int, cur: dict[int, int]) -> None:
        if idx == len(machines):
            if rem == 0:
                nz = {m: v for m, v in cur.items() if v > 0}
                if nz:
                    plans_out.append(nz)
            return
        m_id = machines[idx]
        max_here = min(rem, available[m_id])
        cap_after = sum(available[machines[j]] for j in range(idx + 1, len(machines)))
        # Enumerate larger local takes first so single-node `{m_id: k}` comes first
        for take in range(max_here, -1, -1):
            if rem - take > cap_after:
                continue
            if take > 0:
                cur[m_id] = take
            _rec(idx + 1, rem - take, cur)
            if take > 0:
                del cur[m_id]

    _rec(0, k, {})
    return plans_out


UPSTREAM_ARACHNE_B: float = 1.479047


def fit_arachne_topology_params(
    pilot_observations: Iterable[dict[str, Any]],
    *,
    mode: str = "auto",
    inter_bw_gbps: float | None = None,
    machine_size: int = 8,
    default_b: float = 0.5,
    upstream_b: float = UPSTREAM_ARACHNE_B,
    min_excess: float = 0.048,
) -> dict[str, Any]:
    """Fit Arachne `TopologyModel` `(default_params, fit_params)` from pilot probes.

    Each item in `pilot_observations` is a dict with keys:
      - `op`: `"DIT"` or `"VAE"`
      - `sp`: int gang width (`2 <= sp <= machine_size` used for intra-vs-cross ratio)
      - `intra_ms`: float intra-node duration (ms) at Boost
      - `cross_aligned_ms`: float cross-node aligned (`overlap = 1.0`) duration (ms)
      - `cross_misaligned_ms` (optional): float cross-node misaligned (`overlap = 0.0`) duration (ms)

    Modes:
      - `"task_pooled"`: fits a single task-agnostic `(A_k, B_k)` table across all pilot
        `(VAE, DiT)` tasks preserving upstream Arachne's native multi-rail overlap-decay
        exponent `B_k = 1.479047` (`exp(-1.479047) = 0.2279`) and `A_k = excess` (the
        un-overlapped `overlap = 0` single-link excess `cross/intra - 1.0`). Avoids both
        uncalibrated IB (`A=0.2114` -> `-80%` strawman, T45) and over-penalized `A_k =
        excess * exp(B)` (`0%` TCP cross-node spills -> `TCP < RDMA` inversion, T46).
      - `"dit_only"`: fits `(A_k, B_k)` exclusively on `DiT` collective probe tasks with
        conservative `B_k = default_b` and `1 + A_k * exp(-B_k) == 1 + excess` at
        `overlap = 1.0` (for single-socket `< 1.0 GB/s` WAN/routed Gloo-TCP where no
        multi-rail overlap discount exists).
      - `"auto"`: uses `"dit_only"` on ultra-slow `< 1.0 GB/s` routed/WAN Gloo-TCP links
        (or when median DiT cross/intra slowdown exceeds `10x`, preventing catastrophic
        single-spill blow-ups like 71s vs 2.8s on 190 MB/s Gloo/TCP), and `"task_pooled"`
        on `>= 1.0 GB/s` LAN TCP / RDMA interconnects.
    """
    if mode not in ("auto", "task_pooled", "dit_only"):
        raise ValueError(f"Unsupported TopologyModel fit mode: {mode!r}")

    obs = [
        row
        for row in pilot_observations
        if 1 < int(row["sp"]) <= machine_size and float(row["intra_ms"]) > 0.0
    ]
    dit_ratios_all: list[float] = []
    by_sp_dit: dict[int, list[float]] = {}
    by_sp_pooled: dict[int, list[float]] = {}
    mis_ratios: list[float] = []
    aln_for_mis: list[float] = []

    for row in obs:
        op = str(row["op"]).upper()
        sp = int(row["sp"])
        intra = max(1e-3, float(row["intra_ms"]))
        cross_aln = max(intra, float(row["cross_aligned_ms"]))
        ratio = cross_aln / intra
        by_sp_pooled.setdefault(sp, []).append(ratio)
        if op == "DIT":
            dit_ratios_all.append(ratio)
            by_sp_dit.setdefault(sp, []).append(ratio)
            if row.get("cross_misaligned_ms") is not None and float(row["cross_misaligned_ms"]) > intra:
                mis_ratios.append(float(row["cross_misaligned_ms"]) / intra)
                aln_for_mis.append(ratio)

    median_dit_ratio = statistics.median(dit_ratios_all) if dit_ratios_all else 1.0
    if mode == "auto":
        if (inter_bw_gbps is not None and float(inter_bw_gbps) < 1.0) or median_dit_ratio > 10.0:
            resolved_mode = "dit_only"
        else:
            resolved_mode = "task_pooled"
    else:
        resolved_mode = mode

    target_by_sp = by_sp_dit if (resolved_mode == "dit_only" and by_sp_dit) else by_sp_pooled

    has_explicit_mis = bool(mis_ratios and aln_for_mis)
    if has_explicit_mis:
        g_mis = math.exp(statistics.fmean(math.log(r) for r in mis_ratios))
        g_aln = math.exp(statistics.fmean(math.log(r) for r in aln_for_mis))
        ex_mis = max(min_excess, g_mis - 1.0)
        ex_aln = max(1e-3, min(0.99 * ex_mis, g_aln - 1.0))
        b_val = max(0.05, -math.log(ex_aln / ex_mis))
    elif resolved_mode == "task_pooled":
        b_val = float(upstream_b)
    else:
        b_val = float(default_b)

    fit_params: dict[int, dict[str, float]] = {}
    a_list: list[float] = []
    aligned_penalties: dict[int, float] = {}
    unoverlapped_penalties: dict[int, float] = {}
    for sp in sorted(target_by_sp):
        rs = target_by_sp[sp]
        g_ratio = math.exp(statistics.fmean(math.log(max(1.0, r)) for r in rs))
        excess = max(min_excess, g_ratio - 1.0)
        if resolved_mode == "task_pooled" and not has_explicit_mis:
            # Upstream Arachne semantics: A_k is single-link un-overlapped excess (overlap = 0),
            # discounted optimistically by exp(-B_k * overlap) under multi-rail overlap.
            a_val = excess
        else:
            # Single-socket WAN/routed Gloo-TCP (or explicit two-point fit): preserve 1 + excess at overlap = 1.0
            a_val = excess * math.exp(b_val)
        a_list.append(a_val)
        fit_params[sp] = {"A": round(a_val, 6), "B": round(b_val, 6)}
        unoverlapped_penalties[sp] = round(1.0 + a_val, 4)
        aligned_penalties[sp] = round(1.0 + a_val * math.exp(-b_val), 4)

    mean_a = statistics.fmean(a_list) if a_list else min_excess
    default_params = {
        "A": round(mean_a, 6),
        "B": round(b_val, 6),
    }
    # Populate wide cross-node degrees (> machine_size) consistently with default_params
    for wide_sp in (10, 12, 16):
        if wide_sp > machine_size and wide_sp not in fit_params:
            fit_params[wide_sp] = dict(default_params)

    return {
        "resolved_mode": resolved_mode,
        "median_dit_cross_intra_ratio": round(median_dit_ratio, 4),
        "default_params": default_params,
        "fit_params": fit_params,
        "unoverlapped_penalty_by_sp": unoverlapped_penalties,
        "aligned_penalty_by_sp": aligned_penalties,
    }


def build_pilot_observations_from_h200_prices(
    pilot_fit_boost_rows: Iterable[dict[str, Any]],
    pair_prices_doc: dict[str, Any],
    *,
    num_layers: int = 42,
    temporal_compression: int = 4,
    ref_latent_frames: float = 4.0,
) -> list[dict[str, Any]]:
    """Build `pilot_observations` directly from `#221` pilot rows + `op123d/prices.json`."""
    delta_by_sp = {
        int(p["sp"]): float(p["measured_delta_ms"])
        for p in pair_prices_doc.get("pairs", ())
    }
    out: list[dict[str, Any]] = []
    for row in pilot_fit_boost_rows:
        if int(row.get("target", 0)) != 0:
            continue
        op = str(row["op"]).upper()
        sp = int(row["sp"])
        if sp <= 1:
            continue
        intra_ms = float(row["ms"])
        if op == "DIT" and sp in delta_by_sp:
            frames = int(row["shape"][1])
            lat_f = math.ceil(frames / max(1, temporal_compression))
            extra_ms = float(num_layers) * delta_by_sp[sp] * (float(lat_f) / float(ref_latent_frames))
            cross_ms = intra_ms + max(0.0, extra_ms)
        else:
            cross_ms = intra_ms
        out.append({
            "op": op,
            "sp": sp,
            "intra_ms": intra_ms,
            "cross_aligned_ms": cross_ms,
        })
    return out


def _clear_topology_caches(topo_cls: Any) -> None:
    for attr in ("predict_penalty", "score", "score_bitmask"):
        fn = getattr(topo_cls, attr, None)
        if fn is not None and hasattr(fn, "cache_clear"):
            fn.cache_clear()


@contextmanager
def calibrated_topology_session(
    scheduler: Any,
    topo_fit: dict[str, Any],
    *,
    enable_fair_splits: bool = True,
):
    """Install calibrated `TopologyModel` + Priority-1 split plans symmetrically across arms.

    Compatible with `d58/ga58.py` (`assert topology.fit_params == first[0].fit_params`)
    because every `TopologyModel` created inside the context receives identical `fit_params`.
    """
    topo_cls = scheduler.TopologyModel
    orig_init = topo_cls.__init__
    orig_splits = getattr(scheduler, "_generate_split_plans", None)
    dp = dict(topo_fit["default_params"])
    fp = {int(k): dict(v) for k, v in topo_fit["fit_params"].items()}

    def _patched_init(
        self: Any,
        params_file: str,
        machine_size: int = 8,
        enable_topology: bool = True,
    ) -> None:
        orig_init(self, params_file=params_file, machine_size=machine_size, enable_topology=enable_topology)
        self.default_params = dict(dp)
        self.fit_params = {int(k): dict(v) for k, v in fp.items()}

    _clear_topology_caches(topo_cls)
    topo_cls.__init__ = _patched_init
    if enable_fair_splits and orig_splits is not None:
        scheduler._generate_split_plans = fair_priority1_split_plans
    try:
        yield topo_fit
    finally:
        topo_cls.__init__ = orig_init
        if enable_fair_splits and orig_splits is not None:
            scheduler._generate_split_plans = orig_splits
        _clear_topology_caches(topo_cls)


def colocate_single_node_vae_to_dit(
    tasks: list[dict[str, Any]],
    *,
    machine_size: int = 8,
) -> list[dict[str, Any]]:
    """Co-locate single-node `VAE` onto its consumer `DiT`'s node when `sp_vae <= sp_dit`.

    Eliminates unnecessary cross-node `VAE -> DiT` latent handoffs while strictly
    preserving every task's `SP` width, dependencies, and `FLOP_r == 1.0000`.
    """
    out = copy.deepcopy(tasks)
    consumer_by_vae: dict[str, list[dict[str, Any]]] = {}
    for t in out:
        if str(t.get("args", {}).get("task_type", "")).upper() == "DIT":
            for dep in t.get("dependencies", ()):
                consumer_by_vae.setdefault(str(dep), []).append(t)

    for t in out:
        if str(t.get("args", {}).get("task_type", "")).upper() != "VAE":
            continue
        consumers = consumer_by_vae.get(str(t["name"]), ())
        if len(consumers) != 1:
            continue
        dt = consumers[0]
        v_gpus = [int(g) for g in t["gpus"]]
        d_gpus = sorted(int(g) for g in dt["gpus"])
        v_nodes = {g // machine_size for g in v_gpus}
        d_nodes = {g // machine_size for g in d_gpus}
        if len(v_nodes) == 1 and len(d_nodes) == 1 and v_nodes != d_nodes and len(v_gpus) <= len(d_gpus):
            t["gpus"] = d_gpus[: len(v_gpus)]
            if "args" in t and "sp" in t["args"]:
                assert int(t["args"]["sp"]) == len(t["gpus"])
    return out

#!/usr/bin/env python3
"""r122 Network- & Comm-Elasticity-Aware Arachne Plan Utilities (CPU-only).

Fixes the upstream dual-node split-generator bug (`scheduler.py:164-184` and
`explore_16h100_sp16_regimes_r82.py:120`) that dropped all single-node splits
(`k+0`, `0+k`), forcing 100% of multi-GPU gangs on 16xRTX 5090 across nodes.

Never mutates sealed r103/r108 bundles or pinned r78-r118 files. Provides:
  - `feasible_splits(width, free0, free1)` keeping local-only splits;
  - `FIXED_PERM_5090`: balanced 8+8 physical rank permutation found across all
    6,435 distinct partitions (cuts Hunyuan 720p/1080p cross-node payload proxy
    by 78.2% / 89.4% while keeping FLOP_r == 1.0000);
  - `remap_tasks_physical(tasks, perm)` & `cross_node_traffic_proxy(...)`;
  - `comm_inelastic_clock_choice(...)` separating compute (`sigma`) from
    communication (`1 - sigma`) elasticity with incremental switch cost.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Iterable, Sequence

# Balanced 8+8 logical->physical mapping:
# physical node 0 ({0..7}) hosts logical {0,1,2,3,8,9,10,11}
# physical node 1 ({8..15}) hosts logical {4,5,6,7,12,13,14,15}
FIXED_PERM_5090: tuple[int, ...] = (
    0, 1, 2, 3, 8, 9, 10, 11,
    4, 5, 6, 7, 12, 13, 14, 15,
)


def feasible_splits(width: int, free0: int, free1: int) -> list[tuple[int, int]]:
    """Enumerate ALL feasible (node0_gpus, node1_gpus) splits including local-only."""
    if width <= 0 or free0 < 0 or free1 < 0:
        raise ValueError("invalid split inputs")
    lo = max(0, width - free1)
    hi = min(width, free0)
    return [(left, width - left) for left in range(lo, hi + 1)]


def validate_permutation(perm: Sequence[int], world_size: int = 16) -> tuple[int, ...]:
    out = tuple(int(x) for x in perm)
    if len(out) != world_size or set(out) != set(range(world_size)):
        raise ValueError(f"permutation must be a bijection on 0..{world_size - 1}")
    return out


def invert_permutation(perm: Sequence[int]) -> dict[int, int]:
    """Map logical rank -> physical rank where physical p holds logical perm[p]."""
    p = validate_permutation(perm, len(perm))
    return {logical: physical for physical, logical in enumerate(p)}


def is_cross_node(ranks: Sequence[int], node_size: int = 8) -> bool:
    if not ranks:
        return False
    return len({int(r) // node_size for r in ranks}) > 1


def remap_tasks_physical(tasks: Sequence[dict], perm: Sequence[int]) -> list[dict]:
    """Apply a declared logical->physical bijection while preserving DAG work & deps."""
    l2p = invert_permutation(perm)
    out = deepcopy(list(tasks))
    for task in out:
        old_gpus = [int(g) for g in task["gpus"]]
        task["gpus"] = sorted(l2p[g] for g in old_gpus)
        if "sp" in task.get("args", {}):
            assert len(task["gpus"]) == int(task["args"]["sp"])
    return out


def _task_tokens(task: dict) -> tuple[int, int, int]:
    """Return (batch, seq_tokens, sp) from a sealed Arachne task record."""
    parts = task["name"].split("_")
    b, f, h, w = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
    tokens = math.ceil(f / 4) * (h // 16) * (w // 16)
    return b, tokens, len(task["gpus"])


def ulysses_cross_node_bytes(
    task: dict,
    *,
    n_layers: int,
    hidden_dim: int,
    dtype_bytes: int = 2,
    node_size: int = 8,
) -> float:
    """Modeled pure-Ulysses bidirectional cross-node payload (bytes) for one DiT gang."""
    if task.get("args", {}).get("task_type") != "DIT":
        return 0.0
    ranks = [int(r) for r in task["gpus"]]
    s = len(ranks)
    if s <= 1:
        return 0.0
    a = sum(1 for r in ranks if r < node_size)
    b = s - a
    if a == 0 or b == 0:
        return 0.0
    batch, tokens, _ = _task_tokens(task)
    local_tok = math.ceil(tokens / s)
    # Matches r100 proportional cross-node factor 2*a*b/s over QKV+O fwd+bwd (12 tensors/layer).
    return float(2 * n_layers * 12 * batch * local_tok * hidden_dim * dtype_bytes * (2 * a * b / s))


MODEL_DIMS: dict[str, tuple[int, int]] = {
    "cogvideox_5b": (42, 48 * 64),
    "hunyuan_60l": (60, 24 * 128),
    "wan21_1_3b": (30, 12 * 128),
}


def cross_node_traffic_summary(tasks: Sequence[dict], model: str, node_size: int = 8) -> dict:
    """Summarize cross-node gang counts and modeled Ulysses cross-node bytes."""
    n_layers, hidden_dim = MODEL_DIMS[model]
    dit_multi = [t for t in tasks if t.get("args", {}).get("task_type") == "DIT" and len(t["gpus"]) > 1]
    vae_multi = [t for t in tasks if t.get("args", {}).get("task_type") == "VAE" and len(t["gpus"]) > 1]
    dit_cross = sum(1 for t in dit_multi if is_cross_node(t["gpus"], node_size))
    vae_cross = sum(1 for t in vae_multi if is_cross_node(t["gpus"], node_size))
    total_bytes = math.fsum(
        ulysses_cross_node_bytes(t, n_layers=n_layers, hidden_dim=hidden_dim, node_size=node_size)
        for t in dit_multi
    )
    return dict(
        dit_multi=len(dit_multi),
        dit_cross=dit_cross,
        vae_multi=len(vae_multi),
        vae_cross=vae_cross,
        cross_node_gb=total_bytes / 1e9,
    )


def incremental_switch_cost(
    prev_mhz: int,
    old_mhz: int,
    new_mhz: int,
    next_mhz: int,
    *,
    per_transition_j: float,
    gpu_count: int,
) -> float:
    """Net transition-energy change (J) replacing old_mhz with new_mhz between prev/next."""
    old_edges = int(prev_mhz != old_mhz) + int(old_mhz != next_mhz)
    new_edges = int(prev_mhz != new_mhz) + int(new_mhz != next_mhz)
    return (new_edges - old_edges) * per_transition_j * gpu_count


def comm_inelastic_clock_choice(
    *,
    phase_ms: float,
    sigma_compute: float,
    slack_ms: float,
    rungs: Iterable[int],
    peak_mhz: int,
    watts_per_gpu: float,
    idle_w_per_gpu: float,
    gamma: float,
    gpu_count: int,
    alpha_comm: float = 0.05,
    switch_ms: float = 15.0,
    per_transition_j: float = 1.5,
    prev_mhz: int = 0,
    next_mhz: int = 0,
    admitted: bool = True,
) -> dict:
    """Pick the lowest-energy frequency rung respecting slack & partial comm inelasticity.

    Models stretch as `(sigma_compute + (1 - sigma_compute) * alpha_comm) * phase_ms * (peak/f - 1)`
    so communication-bound phases (low sigma) are not falsely over-penalized as compute stretch,
    and uses incremental transition accounting rather than double-charging shared locks.
    """
    if not (0.0 <= sigma_compute <= 1.0):
        raise ValueError("sigma_compute must be in [0, 1]")
    best = dict(mhz=0, extra_ms=0.0, saved_j=0.0, delta_edges=0)
    if not admitted or phase_ms < 10.0 * switch_ms:
        return best
    eff_alpha = sigma_compute + (1.0 - sigma_compute) * alpha_comm
    for mhz in rungs:
        if mhz <= 0 or mhz >= peak_mhz:
            continue
        ratio = mhz / peak_mhz
        extra = phase_ms * eff_alpha * (1.0 / ratio - 1.0)
        new_edges = int(prev_mhz != mhz) + int(mhz != next_mhz)
        old_edges = int(prev_mhz != 0) + int(0 != next_mhz)
        delta_edges = new_edges - old_edges
        sw_ms = max(0, delta_edges) * switch_ms
        if extra + sw_ms > slack_ms:
            continue
        low_w = max(idle_w_per_gpu, watts_per_gpu * (ratio ** gamma))
        active_saving = phase_ms * (watts_per_gpu - low_w) * sigma_compute
        # Communication time holds lower SM power without full compute stretch.
        comm_saving = phase_ms * (watts_per_gpu - low_w) * (1.0 - sigma_compute) * 0.85
        displaced_idle = extra * (low_w - idle_w_per_gpu)
        inc_sw_j = delta_edges * per_transition_j * gpu_count
        net_saved_j = (active_saving + comm_saving - displaced_idle) * gpu_count / 1000.0 - inc_sw_j
        if net_saved_j > best["saved_j"]:
            best = dict(mhz=int(mhz), extra_ms=extra + sw_ms, saved_j=net_saved_j, delta_edges=delta_edges)
    return best


def dominates_energy_cap(candidate_t_s: float, candidate_e_kj: float, ref_open_t_s: float, ref_open_e_kj: float, ref_l2_e_kj: float) -> bool:
    """True iff candidate beats or ties Open latency AND strictly beats min(Open, L2) energy."""
    return candidate_t_s <= ref_open_t_s and candidate_e_kj < min(ref_open_e_kj, ref_l2_e_kj)

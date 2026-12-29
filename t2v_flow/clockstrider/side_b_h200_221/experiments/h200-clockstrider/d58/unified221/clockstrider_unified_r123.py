#!/usr/bin/env python3
"""Portable unified ClockStrider L2 / topology co-design core (r123).

Pure-Python, zero-external-dependency module shared across FlexSP, Arachne,
Uniform Megatron, and RL (verl / RollPacker / RLinf) repositories.

Implements verified cross-hardware physics & control mechanisms:
  1. Device envelopes (H100 700W, H200 700W, B300 1100W with T04 guard banning
     any explicit >=1905 MHz lock, RTX 5090 575W) + droop-aware rung pruning.
  2. Communication-inelastic clock selection separating compute fraction sigma
     from communication fraction (1 - sigma) with incremental ramp switch energy.
  3. Critical-path lock guard (`path_slack_ms <= 2 * switch_ms` -> Boost 0) and
     minimum phase-duration (`Theta`) gate.
  4. `<50 ms` short-phase sandwich hold (`inherited_hold` / `extended_bridge`).
  5. Non-critical fence / DP-barrier / RL-tail floor parking with conservative
     arrival lower bounds and platform-calibrated restore lead.
  6. Zero-hook single-thread `PersistentUnlockTimer`.
  7. `PhaseAttributedClosedLoop` decoupling transferable `PhysicsKey` from
     `PlacementKey` and preventing cross-clip / cross-actor false vetoes.
  8. Dual-node `feasible_splits` & `FIXED_PERM_2X8` fixing the upstream
     `scheduler.py:164-184` `all(v > 0)` split bug (`FLOP_r == 1.0000`).
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Callable, Iterable, Mapping, Sequence


FIXED_PERM_2X8: tuple[int, ...] = (
    0, 1, 2, 3, 8, 9, 10, 11,
    4, 5, 6, 7, 12, 13, 14, 15,
)


@dataclass(frozen=True)
class UnifiedDeviceProfile:
    family: str
    tdp_w: float
    idle_w: float
    boost_mhz: int
    park_mhz: int
    park_w: float
    rungs: tuple[int, ...]
    switch_ms: float
    switch_j_per_gpu: float
    restore_lead_ms: float
    forbid_explicit_top_lock: bool = False
    clamp_reject_min_mhz: int = 0
    mem_mhz: int = 0
    min_settle_ms: float = 250.0


UNIFIED_DEVICES: dict[str, UnifiedDeviceProfile] = {
    "h100": UnifiedDeviceProfile(
        family="h100",
        tdp_w=700.0,
        idle_w=73.3,
        boost_mhz=1980,
        park_mhz=900,
        park_w=73.3,
        rungs=(0, 1650, 1500, 1350, 1200, 1050, 900),
        switch_ms=15.0,
        switch_j_per_gpu=1.5,
        restore_lead_ms=80.0,
        min_settle_ms=500.0,
    ),
    "h200": UnifiedDeviceProfile(
        family="h200",
        tdp_w=700.0,
        idle_w=80.0,
        boost_mhz=1980,
        park_mhz=900,
        park_w=80.0,
        rungs=(0, 1650, 1500, 1350, 1200, 1050, 900),
        switch_ms=15.0,
        switch_j_per_gpu=1.5,
        restore_lead_ms=80.0,
        min_settle_ms=500.0,
    ),
    "b300": UnifiedDeviceProfile(
        family="b300",
        tdp_w=1100.0,  # Measured SXM6 board cap (NOT 1400 W).
        idle_w=233.9,
        boost_mhz=2032,  # Strictly actuated as target 0 (-rgc unlocked Boost).
        park_mhz=1102,
        park_w=194.2,
        rungs=(0, 1650, 1500, 1350, 1200, 1102),
        switch_ms=18.0,
        switch_j_per_gpu=2.2,
        restore_lead_ms=50.0,
        forbid_explicit_top_lock=True,
        clamp_reject_min_mhz=1905,  # T04: explicit >=1905/1950/2032 clamps to 1905 MHz.
        mem_mhz=3996,
        min_settle_ms=500.0,
    ),
    "5090": UnifiedDeviceProfile(
        family="5090",
        tdp_w=575.0,
        idle_w=38.0,
        boost_mhz=2875,
        park_mhz=1650,
        park_w=60.0,
        rungs=(0, 2100, 1800, 1650),
        switch_ms=14.0,
        switch_j_per_gpu=1.2,
        restore_lead_ms=40.0,
        min_settle_ms=250.0,
    ),
}


def get_unified_device(family: str) -> UnifiedDeviceProfile:
    key = str(family).strip().lower()
    aliases = {"rtx5090": "5090", "h200_n16": "h200", "h100_n16": "h100", "5090_16g": "5090"}
    key = aliases.get(key, key)
    if key not in UNIFIED_DEVICES:
        raise KeyError(f"unknown device family {family!r}; expected one of {sorted(UNIFIED_DEVICES)}")
    return UNIFIED_DEVICES[key]


def sanitize_target_mhz(target_mhz: int, profile: UnifiedDeviceProfile | str, *, strict: bool = True) -> int:
    """Enforce hardware clock guardrails (notably B300 T04: never lock >=1905 MHz)."""
    dev = get_unified_device(profile) if isinstance(profile, str) else profile
    mhz = int(target_mhz)
    if mhz <= 0:
        return 0
    if dev.forbid_explicit_top_lock and dev.clamp_reject_min_mhz > 0 and mhz >= dev.clamp_reject_min_mhz:
        if strict:
            raise ValueError(
                f"{dev.family}: explicit lock {mhz} MHz rejected (T04 firmware clamp at {dev.clamp_reject_min_mhz} MHz); use 0 (unlocked Boost)"
            )
        return 0
    return mhz


def prune_droop_rungs(
    rungs: Sequence[int],
    sm_eff_mhz_boost: float | None,
    profile: UnifiedDeviceProfile | str,
) -> tuple[int, ...]:
    """Keep target 0 (unlocked Boost) plus valid positive rungs strictly below effective Boost."""
    dev = get_unified_device(profile) if isinstance(profile, str) else profile
    out = [0]
    for raw in rungs:
        mhz = sanitize_target_mhz(int(raw), dev, strict=False)
        if mhz <= 0:
            continue
        if sm_eff_mhz_boost is not None and float(mhz) >= float(sm_eff_mhz_boost):
            continue
        if mhz not in out:
            out.append(mhz)
    return tuple(sorted(out, key=lambda x: (0 if x == 0 else 1, -x)))


def compute_fraction_sigma(sm_ms: float, comm_ms: float) -> float:
    """Compute share sigma = T_sm / (T_sm + T_comm), bounded to [0, 1]."""
    s = max(0.0, float(sm_ms))
    c = max(0.0, float(comm_ms))
    total = s + c
    if total <= 1e-9:
        return 1.0
    return max(0.0, min(1.0, s / total))


def comm_inelastic_stretch(
    comp_stretch: float,
    sigma: float,
    *,
    comm_alpha: float = 0.05,
) -> float:
    """Scale duration keeping the (1 - sigma) communication fraction nearly clock-inelastic."""
    sig = max(0.0, min(1.0, float(sigma)))
    cs = max(0.1, float(comp_stretch))
    alpha = max(0.0, min(1.0, float(comm_alpha)))
    return sig * cs + (1.0 - sig) * (1.0 + alpha * (cs - 1.0))


def comm_inelastic_clock_choice(
    *,
    profile: UnifiedDeviceProfile | str,
    sm_ms: float,
    comm_ms: float,
    boost_power_w: float,
    rung_comp_stretch: Mapping[int, float],
    rung_power_w: Mapping[int, float],
    max_stretch_ms: float,
    n_gpus: int = 1,
    sm_eff_mhz_boost: float | None = None,
    comm_alpha: float = 0.05,
    switch_j_per_gpu: float | None = None,
) -> dict:
    """Select minimum-energy admissible clock rung using (1 - sigma) comm inelasticity.

    Charges incremental ramp switch energy (`n_gpus * switch_j_per_gpu`) rather than
    full TDP overcharge, and returns Boost 0 if no lower rung is strictly net-saving
    within the allowed slack budget.
    """
    dev = get_unified_device(profile) if isinstance(profile, str) else profile
    base_ms = max(0.0, float(sm_ms)) + max(0.0, float(comm_ms))
    sigma = compute_fraction_sigma(sm_ms, comm_ms)
    sw_j = (dev.switch_j_per_gpu if switch_j_per_gpu is None else float(switch_j_per_gpu)) * max(1, int(n_gpus))
    base_e_j = max(0.0, float(boost_power_w)) * max(1, int(n_gpus)) * (base_ms / 1000.0)
    allowed_ms = base_ms + max(0.0, float(max_stretch_ms))
    candidates = prune_droop_rungs(list(rung_power_w.keys()) or list(dev.rungs), sm_eff_mhz_boost, dev)

    best = {
        "chosen_mhz": 0,
        "sigma": sigma,
        "pred_ms": base_ms,
        "pred_e_j": base_e_j,
        "saved_j": 0.0,
        "switch_j": 0.0,
        "admissible": [(0, base_ms, base_e_j)],
    }
    admissible = [(0, base_ms, base_e_j)]
    for mhz in candidates:
        if mhz == 0:
            continue
        if mhz not in rung_power_w or mhz not in rung_comp_stretch:
            continue
        stretch = comm_inelastic_stretch(rung_comp_stretch[mhz], sigma, comm_alpha=comm_alpha)
        pred_ms = base_ms * stretch
        if pred_ms > allowed_ms:
            continue
        pw = max(0.0, float(rung_power_w[mhz]))
        pred_e_j = pw * max(1, int(n_gpus)) * (pred_ms / 1000.0) + sw_j
        admissible.append((mhz, pred_ms, pred_e_j))
        if pred_e_j < best["pred_e_j"]:
            best = {
                "chosen_mhz": mhz,
                "sigma": sigma,
                "pred_ms": pred_ms,
                "pred_e_j": pred_e_j,
                "saved_j": base_e_j - pred_e_j,
                "switch_j": sw_j,
                "admissible": admissible,
            }
    best["admissible"] = admissible
    return best


def critical_lock_guard(
    *,
    target_mhz: int,
    phase_ms: float,
    path_slack_ms: float,
    profile: UnifiedDeviceProfile | str,
    min_slack_ms: float | None = None,
    min_settle_ms: float | None = None,
) -> tuple[int, str]:
    """Return `(safe_mhz, reason)`. Protects critical-path & sub-threshold phases."""
    dev = get_unified_device(profile) if isinstance(profile, str) else profile
    mhz = sanitize_target_mhz(int(target_mhz), dev, strict=False)
    if mhz == 0:
        return (0, "boost_or_t04_guarded") if int(target_mhz) > 0 else (0, "already_boost")
    slack_floor = max(2.0 * dev.switch_ms, 0.0 if min_slack_ms is None else float(min_slack_ms))
    if float(path_slack_ms) <= slack_floor:
        return 0, "critical_path_protected"
    settle_floor = dev.min_settle_ms if min_settle_ms is None else float(min_settle_ms)
    if float(phase_ms) < settle_floor:
        return 0, "below_theta_settle_gate"
    return mhz, "ok"


def sandwich_hold_filter(
    phases: Sequence[dict],
    *,
    short_bridge_ms: float = 50.0,
) -> list[dict]:
    """Bridge `<short_bridge_ms` unlocked gaps between locked phases (`inherited_hold`).

    Each entry expects `mhz` (int) and `duration_ms` (float). Returns a new list with
    optional `bridge_action` annotations without mutating caller inputs.
    """
    out = [dict(p) for p in phases]
    n = len(out)
    for i in range(1, n - 1):
        prev_mhz = int(out[i - 1].get("mhz", 0))
        curr_mhz = int(out[i].get("mhz", 0))
        next_mhz = int(out[i + 1].get("mhz", 0))
        dur_ms = float(out[i].get("duration_ms", 0.0))
        if prev_mhz > 0 and next_mhz > 0 and curr_mhz == 0 and dur_ms < float(short_bridge_ms):
            hold_mhz = max(prev_mhz, next_mhz)
            out[i]["mhz"] = hold_mhz
            out[i]["bridge_action"] = "inherited_hold" if prev_mhz == next_mhz else "extended_bridge"
    return out


def noncritical_barrier_park_plan(
    *,
    profile: UnifiedDeviceProfile | str,
    predicted_wait_ms: float,
    wait_power_w: float,
    n_gpus: int = 1,
    next_mhz: int = 0,
    queue_quiescent: bool = True,
    arrival_safety_factor: float = 0.90,
    park_mhz: int | None = None,
    park_power_w: float | None = None,
    restore_lead_ms: float | None = None,
) -> dict:
    """Decide whether to park idle/waiting ranks at the legal platform floor."""
    dev = get_unified_device(profile) if isinstance(profile, str) else profile
    if not queue_quiescent:
        return {"park": False, "park_mhz": 0, "reason": "queue_not_quiescent", "net_saved_j": 0.0}
    if int(next_mhz) != 0:
        return {"park": False, "park_mhz": 0, "reason": "next_phase_locked", "net_saved_j": 0.0}
    lead = dev.restore_lead_ms if restore_lead_ms is None else float(restore_lead_ms)
    safe_wait_ms = float(predicted_wait_ms) * max(0.5, min(1.0, float(arrival_safety_factor)))
    effective_park_ms = safe_wait_ms - 2.0 * dev.switch_ms - lead
    if effective_park_ms <= 0.0:
        return {"park": False, "park_mhz": 0, "reason": "wait_too_short", "net_saved_j": 0.0}
    p_mhz = sanitize_target_mhz(dev.park_mhz if park_mhz is None else int(park_mhz), dev, strict=True)
    p_w = dev.park_w if park_power_w is None else float(park_power_w)
    delta_w = max(0.0, float(wait_power_w) - p_w)
    sw_j = max(1, int(n_gpus)) * dev.switch_j_per_gpu
    saved_j = max(1, int(n_gpus)) * delta_w * (effective_park_ms / 1000.0) - sw_j
    if saved_j <= 0.0:
        return {"park": False, "park_mhz": 0, "reason": "not_energy_positive", "net_saved_j": saved_j}
    return {
        "park": True,
        "park_mhz": p_mhz,
        "effective_park_ms": effective_park_ms,
        "restore_after_ms": max(0.0, safe_wait_ms - lead),
        "net_saved_j": saved_j,
        "switch_j": sw_j,
        "reason": "ok",
    }


def conservative_remaining_lower_bound_ms(
    remaining_tasks: Sequence[dict],
    predicted_ms_by_shape: Mapping[str, float],
) -> float:
    """Longest-path lower bound over remaining tasks; unseen shapes contribute 0.0."""
    if not remaining_tasks:
        return 0.0
    memo: dict[str, float] = {}
    by_name = {str(t["name"]): t for t in remaining_tasks}

    def finish(name: str) -> float:
        if name in memo:
            return memo[name]
        t = by_name[name]
        dur = float(predicted_ms_by_shape.get(str(t.get("shape_key", name)), 0.0))
        if dur < 0.0 or not math.isfinite(dur):
            dur = 0.0
        deps = [str(d) for d in t.get("dependencies", []) if str(d) in by_name]
        best = max((finish(d) for d in deps), default=0.0) + dur
        memo[name] = best
        return best

    return max(finish(name) for name in by_name)


class PersistentUnlockTimer:
    """Single daemon condition-variable timer thread (zero PyTorch hooks / CUDA events)."""

    def __init__(self, unlock_fn: Callable[[], None]):
        self._unlock_fn = unlock_fn
        self._cv = threading.Condition()
        self._deadline_s: float | None = None
        self._gen = 0
        self._stop = False
        self._fired = 0
        self._thread = threading.Thread(target=self._run, name="cs-unlock-timer", daemon=True)
        self._thread.start()

    def schedule(self, delay_s: float) -> int:
        with self._cv:
            self._gen += 1
            self._deadline_s = time.monotonic() + max(0.0, float(delay_s))
            gen = self._gen
            self._cv.notify()
            return gen

    def cancel(self) -> None:
        with self._cv:
            self._gen += 1
            self._deadline_s = None
            self._cv.notify()

    @property
    def fired_count(self) -> int:
        with self._cv:
            return self._fired

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._stop and self._deadline_s is None:
                    self._cv.wait()
                if self._stop:
                    return
                wait_s = self._deadline_s - time.monotonic()
                if wait_s > 0.0:
                    self._cv.wait(timeout=wait_s)
                    continue
                self._deadline_s = None
                self._fired += 1
            try:
                self._unlock_fn()
            except Exception:
                # Never crash daemon thread; caller verifies hardware reset on step exit.
                pass

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._deadline_s = None
            self._cv.notify()
        self._thread.join(timeout=2.0)


@dataclass(frozen=True)
class PhysicsKey:
    """Transferable workload-physics key decoupled from rank placement."""

    op_kind: str
    shape_bucket: str
    sp: int
    mhz: int


@dataclass
class _PhysicsStats:
    boost_ms_ema: float = 0.0
    sigma_ema: float = 1.0
    count: int = 0
    vetoes: int = 0
    cooldown_steps: int = 0


class PhaseAttributedClosedLoop:
    """Phase-attributed feedback avoiding cross-clip / cross-actor false vetoes."""

    def __init__(self, *, overshoot_ratio: float = 1.06, ema_alpha: float = 0.35, cooldown_steps: int = 2):
        self.overshoot_ratio = float(overshoot_ratio)
        self.ema_alpha = float(ema_alpha)
        self.cooldown_steps = int(cooldown_steps)
        self._stats: dict[PhysicsKey, _PhysicsStats] = {}
        self.applied_updates = 0
        self.phase_vetoes = 0
        self.unrelated_ignored = 0

    def observe_phase(
        self,
        *,
        physics_key: PhysicsKey,
        placement_key: tuple,
        phase_ms: float,
        predicted_ms: float,
        sm_ms: float | None = None,
        comm_ms: float | None = None,
        is_warmup: bool = False,
        unrelated_spike: bool = False,
    ) -> dict:
        """Update transferable physics stats; veto ONLY on phase-attributed overshoot."""
        del placement_key  # Deliberately decoupled from physics lookup.
        if is_warmup:
            return {"action": "warmup_skip"}
        st = self._stats.setdefault(physics_key, _PhysicsStats())
        ms = max(0.0, float(phase_ms))
        if physics_key.mhz == 0:
            st.boost_ms_ema = ms if st.count == 0 else (1.0 - self.ema_alpha) * st.boost_ms_ema + self.ema_alpha * ms
            if sm_ms is not None and comm_ms is not None:
                sig = compute_fraction_sigma(sm_ms, comm_ms)
                st.sigma_ema = sig if st.count == 0 else (1.0 - self.ema_alpha) * st.sigma_ema + self.ema_alpha * sig
            st.count += 1
            self.applied_updates += 1
            return {"action": "boost_updated", "boost_ms_ema": st.boost_ms_ema, "sigma_ema": st.sigma_ema}
        if st.cooldown_steps > 0:
            st.cooldown_steps -= 1
        if unrelated_spike:
            # Never veto a phase solely because a different clip/actor spiked wall time.
            self.unrelated_ignored += 1
            return {"action": "ignored_unrelated_spike"}
        pred = max(1e-6, float(predicted_ms))
        if ms > pred * self.overshoot_ratio:
            st.vetoes += 1
            st.cooldown_steps = self.cooldown_steps
            self.phase_vetoes += 1
            return {"action": "phase_veto", "ratio": ms / pred}
        st.count += 1
        return {"action": "ok", "ratio": ms / pred}

    def estimate_boost_ms(self, op_kind: str, shape_bucket: str, sp: int) -> float | None:
        st = self._stats.get(PhysicsKey(op_kind, shape_bucket, sp, 0))
        if st is None or st.count == 0:
            return None
        return st.boost_ms_ema

    def is_in_cooldown(self, physics_key: PhysicsKey) -> bool:
        st = self._stats.get(physics_key)
        return bool(st and st.cooldown_steps > 0)


def feasible_splits(width: int, free0: int, free1: int) -> list[tuple[int, int]]:
    """Enumerate ALL feasible (node0_gpus, node1_gpus) splits including local-only (k+0, 0+k)."""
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
    p = validate_permutation(perm, len(perm))
    return {logical: physical for physical, logical in enumerate(p)}


def remap_tasks_physical(tasks: Sequence[dict], perm: Sequence[int]) -> list[dict]:
    """Apply a declared logical->physical bijection while preserving DAG work & FLOP_r=1.0."""
    l2p = invert_permutation(perm)
    out = deepcopy(list(tasks))
    for task in out:
        old_gpus = [int(g) for g in task["gpus"]]
        task["gpus"] = sorted(l2p[g] for g in old_gpus)
        if "sp" in task.get("args", {}):
            assert len(task["gpus"]) == int(task["args"]["sp"])
    return out

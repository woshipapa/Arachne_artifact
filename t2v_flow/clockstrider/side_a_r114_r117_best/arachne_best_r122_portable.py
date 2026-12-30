#!/usr/bin/env python3
"""Portable desensitized Arachne unified policy wrapper (r122/r123).

Runs standalone (zero local hostnames, paths, or private daemon assumptions)
across H100, H200, B300 (1100 W cap, T04 unlocked-Boost -rgc rule), and RTX 5090
for both single-node (1x8) and dual-node (2x8) deployments.

Mirrors the verified mechanisms of `arachne_best_r122.py`:
  1. `lookahead_upshift` (only when `next_mhz == 0`)
  2. `fence_park` (forward DAG bound + broker quiescence + floor parking)
  3. `critical_lock_guard` (`path_slack <= 2 * switch_ms` stays Boost 0)
  4. `conservative_tail_park` (legal floor: 900 H100/H200, 1102 B300, 1650 5090)
  5. `online_duration_update` (post-warmup Boost EMA updates)
  6. `phase_attributed_feedback` (`PhysicsKey` decoupled from `PlacementKey`)
  7. `timer_pre_unlock` (single condition-variable thread, zero PyTorch hooks)
  8. `extended_bridge` (`<50 ms` sandwich hold)
  9. `physical_remap` (`feasible_splits` + `FIXED_PERM_2X8`, `FLOP_r == 1.0000`)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Mapping, Sequence

try:
    from . import clockstrider_unified_r123 as u123
except ImportError:
    _here = str(Path(__file__).resolve().parent)
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import clockstrider_unified_r123 as u123


@dataclass(frozen=True)
class ArachneUnifiedConfig:
    family: str = "h100"
    world_size: int = 8
    lookahead_upshift: bool = True
    fence_park: bool = True
    critical_lock_guard: bool = True
    conservative_tail_park: bool = True
    online_duration_update: bool = True
    phase_attributed_feedback: bool = True
    timer_pre_unlock: bool = True
    extended_bridge: bool = True
    same_card_dit_reuse_guard: bool = True
    physical_remap: bool = False
    short_bridge_ms: float = 50.0
    comm_alpha: float = 0.05
    arrival_safety_factor: float = 0.90

    def __post_init__(self) -> None:
        dev = u123.get_unified_device(self.family)
        if self.world_size not in (8, 16):
            raise ValueError(f"world_size must be 8 or 16, got {self.world_size}")
        if not (0.0 <= self.comm_alpha <= 1.0):
            raise ValueError("comm_alpha must be in [0, 1]")
        if not (0.5 <= self.arrival_safety_factor <= 1.0):
            raise ValueError("arrival_safety_factor must be in [0.5, 1.0]")
        object.__setattr__(self, "family", dev.family)

    @classmethod
    def default_for(cls, family: str, world_size: int = 8) -> "ArachneUnifiedConfig":
        dev = u123.get_unified_device(family)
        return cls(family=dev.family, world_size=world_size, physical_remap=(world_size == 16))


class ArachneUnifiedPolicy:
    """Stateless-plan + online-feedback controller for Arachne DAG execution."""

    def __init__(self, config: ArachneUnifiedConfig):
        self.cfg = config
        self.dev = u123.get_unified_device(config.family)
        self.closed_loop = u123.PhaseAttributedClosedLoop()
        self.lookahead_upshifts = 0
        self.fence_parks = 0
        self.tail_parks = 0
        self.critical_guards = 0
        self.dit_reuse_guards = 0

    @staticmethod
    def reused_dit_protected_tasks(tasks: Sequence[dict]) -> set[str]:
        """Return task names (and same-clip VAE/text ancestors) sharing GPUs with a second DiT (`T52`)."""
        dit_counts_by_gpu: dict[int, list[dict]] = {}
        for t in tasks:
            op = str(t.get("op", t.get("task_op", ""))).upper()
            if "DIT" in op or "DIT" in str(t.get("name", "")).upper():
                for g in t.get("gpus", ()):
                    dit_counts_by_gpu.setdefault(int(g), []).append(t)
        reused_gpus = {g for g, dlist in dit_counts_by_gpu.items() if len(dlist) >= 2}
        if not reused_gpus:
            return set()
        protected: set[str] = set()
        reused_clips: set[str] = set()
        for t in tasks:
            name = str(t.get("name", ""))
            gpus = {int(g) for g in t.get("gpus", ())}
            if gpus & reused_gpus:
                protected.add(name)
                if "_r" in name:
                    reused_clips.add(name.split("_VAE")[0].split("_DIT")[0].split("_TEXT")[0])
        for t in tasks:
            name = str(t.get("name", ""))
            if any(name.startswith(pref) for pref in reused_clips):
                protected.add(name)
        return protected

    def prepare_dag_tasks(self, tasks: Sequence[dict]) -> list[dict]:
        """Apply declared 8+8 physical rank permutation on 2x8 clusters (`FLOP_r == 1.0`)."""
        if self.cfg.physical_remap and self.cfg.world_size == 16:
            return u123.remap_tasks_physical(tasks, u123.FIXED_PERM_2X8)
        return [dict(t) for t in tasks]

    def decide_task_mhz(
        self,
        *,
        task_op: str,
        shape_bucket: str,
        sp: int,
        sm_ms: float,
        comm_ms: float,
        boost_power_w: float,
        path_slack_ms: float,
        rung_comp_stretch: Mapping[int, float],
        rung_power_w: Mapping[int, float],
        sm_eff_mhz_boost: float | None = None,
        is_warmup: bool = False,
        has_same_card_dit_reuse: bool = False,
    ) -> dict:
        if is_warmup:
            return {"mhz": 0, "reason": "warmup", "sigma": u123.compute_fraction_sigma(sm_ms, comm_ms)}
        if self.cfg.same_card_dit_reuse_guard and has_same_card_dit_reuse:
            self.dit_reuse_guards += 1
            return {
                "mhz": 0,
                "reason": "t52_same_card_dit_reuse_protected",
                "sigma": u123.compute_fraction_sigma(sm_ms, comm_ms),
                "saved_j": 0.0,
            }
        choice = u123.comm_inelastic_clock_choice(
            profile=self.dev,
            sm_ms=sm_ms,
            comm_ms=comm_ms,
            boost_power_w=boost_power_w,
            rung_comp_stretch=rung_comp_stretch,
            rung_power_w=rung_power_w,
            max_stretch_ms=max(0.0, float(path_slack_ms) - 2.0 * self.dev.switch_ms),
            n_gpus=sp,
            sm_eff_mhz_boost=sm_eff_mhz_boost,
            comm_alpha=self.cfg.comm_alpha,
        )
        mhz = choice["chosen_mhz"]
        reason = "ok"
        if self.cfg.critical_lock_guard:
            mhz, reason = u123.critical_lock_guard(
                target_mhz=mhz,
                phase_ms=float(sm_ms) + float(comm_ms),
                path_slack_ms=path_slack_ms,
                profile=self.dev,
            )
            if reason == "critical_path_protected":
                self.critical_guards += 1
        if mhz > 0 and self.cfg.phase_attributed_feedback:
            if self.closed_loop.is_in_cooldown(u123.PhysicsKey(task_op, shape_bucket, sp, mhz)):
                mhz = 0
                reason = "closed_loop_cooldown"
        return {
            "mhz": mhz,
            "reason": reason,
            "sigma": choice["sigma"],
            "saved_j": choice["saved_j"] if mhz > 0 else 0.0,
        }

    def should_lookahead_upshift(self, current_mhz: int, next_mhz: int) -> bool:
        if not self.cfg.lookahead_upshift:
            return False
        fire = int(current_mhz) > 0 and int(next_mhz) == 0
        if fire:
            self.lookahead_upshifts += 1
        return fire

    def plan_fence_park(
        self,
        *,
        predicted_wait_ms: float,
        wait_power_w: float,
        n_gpus: int,
        next_mhz: int,
        queue_quiescent: bool,
        has_same_card_dit_reuse: bool = False,
    ) -> dict:
        if not self.cfg.fence_park:
            return {"park": False, "park_mhz": 0, "reason": "disabled", "net_saved_j": 0.0}
        if self.cfg.same_card_dit_reuse_guard and has_same_card_dit_reuse:
            self.dit_reuse_guards += 1
            return {"park": False, "park_mhz": 0, "reason": "t52_same_card_dit_reuse_protected", "net_saved_j": 0.0}
        plan = u123.noncritical_barrier_park_plan(
            profile=self.dev,
            predicted_wait_ms=predicted_wait_ms,
            wait_power_w=wait_power_w,
            n_gpus=n_gpus,
            next_mhz=next_mhz,
            queue_quiescent=queue_quiescent,
            arrival_safety_factor=self.cfg.arrival_safety_factor,
        )
        if plan["park"]:
            self.fence_parks += 1
        return plan

    def plan_tail_park(
        self,
        *,
        remaining_tasks: Sequence[dict],
        predicted_ms_by_shape: Mapping[str, float],
        wait_power_w: float,
        n_gpus: int,
    ) -> dict:
        if not self.cfg.conservative_tail_park:
            return {"park": False, "park_mhz": 0, "reason": "disabled", "net_saved_j": 0.0}
        lb_ms = u123.conservative_remaining_lower_bound_ms(remaining_tasks, predicted_ms_by_shape)
        plan = u123.noncritical_barrier_park_plan(
            profile=self.dev,
            predicted_wait_ms=lb_ms,
            wait_power_w=wait_power_w,
            n_gpus=n_gpus,
            next_mhz=0,
            queue_quiescent=True,
            arrival_safety_factor=self.cfg.arrival_safety_factor,
        )
        plan["lower_bound_ms"] = lb_ms
        if plan["park"]:
            self.tail_parks += 1
        return plan

    def bridge_phases(self, phases: Sequence[dict]) -> list[dict]:
        if not self.cfg.extended_bridge:
            return [dict(p) for p in phases]
        return u123.sandwich_hold_filter(phases, short_bridge_ms=self.cfg.short_bridge_ms)

    def summary(self) -> dict:
        return {
            "config": asdict(self.cfg),
            "lookahead_upshifts": self.lookahead_upshifts,
            "fence_parks": self.fence_parks,
            "tail_parks": self.tail_parks,
            "critical_guards": self.critical_guards,
            "dit_reuse_guards": self.dit_reuse_guards,
            "closed_loop_updates": self.closed_loop.applied_updates,
            "closed_loop_phase_vetoes": self.closed_loop.phase_vetoes,
            "closed_loop_unrelated_ignored": self.closed_loop.unrelated_ignored,
        }

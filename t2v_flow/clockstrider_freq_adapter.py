"""clockstrider_freq_adapter.py — Thin ClockStrider extension on branch `clockstrider-freq-codesign`.

Leaves upstream `t2v_flow.planner.scheduler`, `DitPredictor`, `VaeSystemPredictor`, and
`DynamicForwardStepHandler` 100% untouched for the fair Native Baseline arm.
Provides post-hoc frequency-corrected (T(sp, f*), E(sp, f*)) cost scoring fed back into
unmodified `scheduler.genetic_algorithm_schedule_v2` (same TopologyModel & feasible SP sets).
"""
from __future__ import annotations

from typing import Callable, Iterable


def select_edp_optimal_freq(
    freq_rungs: Iterable[int],
    predict_time_s: Callable[[int], float],
    predict_energy_j: Callable[[int], float],
) -> tuple[int, float, float]:
    """Select f* = argmin_f [T(sp, f) * E(sp, f)] from real measured predictor curves."""
    best_f, best_t, best_e, best_edp = 0, float("inf"), float("inf"), float("inf")
    for fm in sorted(freq_rungs, reverse=True):
        t_s = max(1e-4, float(predict_time_s(fm)))
        e_j = max(1e-3, float(predict_energy_j(fm)))
        edp = t_s * e_j
        if edp < best_edp:
            best_f, best_t, best_e, best_edp = int(fm), t_s, e_j, edp
    return best_f, best_t, best_e


def frequency_aware_effective_cost(
    t_s: float,
    e_j: float,
    e_min_j: float,
    alpha_energy: float = 0.35,
) -> float:
    """EDP-weighted effective task duration fed into unmodified Arachne GA scheduler."""
    return max(1e-4, float(t_s) * ((max(1e-3, float(e_j)) / max(1e-3, float(e_min_j))) ** alpha_energy))

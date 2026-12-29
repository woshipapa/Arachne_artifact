#!/usr/bin/env python3
"""Pure-CPU unit tests for the portable unified ClockStrider r122/r123 bundle."""
from __future__ import annotations

import sys
from pathlib import Path
import time
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import clockstrider_unified_r123 as u123
import megatron_uniform_l2_portable_r123 as meg

try:
    import flexsp_comm_barrier_r123 as fcb
except ImportError:
    fcb = None

try:
    import arachne_best_r122_portable as ap
except ImportError:
    ap = None


class UnifiedR123SuiteTests(unittest.TestCase):
    def test_b300_cap_and_t04_guard(self) -> None:
        b300 = u123.get_unified_device("b300")
        self.assertEqual(b300.tdp_w, 1100.0)
        self.assertEqual(b300.park_mhz, 1102)
        self.assertEqual(u123.sanitize_target_mhz(0, b300), 0)
        self.assertEqual(u123.sanitize_target_mhz(1650, b300), 1650)
        for bad in (1905, 1950, 2032):
            with self.assertRaises(ValueError):
                u123.sanitize_target_mhz(bad, b300, strict=True)
            self.assertEqual(u123.sanitize_target_mhz(bad, b300, strict=False), 0)
        pruned = u123.prune_droop_rungs((0, 1950, 1650, 1500, 1350, 1200, 1102), 1585.0, b300)
        self.assertEqual(pruned, (0, 1500, 1350, 1200, 1102))

    def test_comm_inelastic_clock_choice_unlocks_deeper_rung(self) -> None:
        stretch = {1650: 1.15, 1500: 1.25, 1350: 1.38}
        power = {1650: 520.0, 1500: 440.0, 1350: 360.0}
        comm_heavy = u123.comm_inelastic_clock_choice(
            profile="h100",
            sm_ms=200.0,
            comm_ms=800.0,
            boost_power_w=620.0,
            rung_comp_stretch=stretch,
            rung_power_w=power,
            max_stretch_ms=100.0,
            n_gpus=4,
        )
        comp_heavy = u123.comm_inelastic_clock_choice(
            profile="h100",
            sm_ms=900.0,
            comm_ms=100.0,
            boost_power_w=620.0,
            rung_comp_stretch=stretch,
            rung_power_w=power,
            max_stretch_ms=100.0,
            n_gpus=4,
        )
        self.assertEqual(comm_heavy["chosen_mhz"], 1350)
        self.assertGreater(comm_heavy["saved_j"], 0.0)
        self.assertEqual(comp_heavy["chosen_mhz"], 0)

    def test_critical_guard_and_sandwich_hold(self) -> None:
        mhz, reason = u123.critical_lock_guard(target_mhz=1350, phase_ms=800.0, path_slack_ms=20.0, profile="h100")
        self.assertEqual((mhz, reason), (0, "critical_path_protected"))
        phases = [
            {"mhz": 1500, "duration_ms": 600.0},
            {"mhz": 0, "duration_ms": 30.0},
            {"mhz": 1350, "duration_ms": 600.0},
        ]
        bridged = u123.sandwich_hold_filter(phases, short_bridge_ms=50.0)
        self.assertEqual(bridged[1]["mhz"], 1500)
        self.assertEqual(bridged[1]["bridge_action"], "extended_bridge")

    def test_fence_park_and_timer_unlock(self) -> None:
        h100_park = u123.noncritical_barrier_park_plan(
            profile="h100", predicted_wait_ms=800.0, wait_power_w=350.0, n_gpus=2, next_mhz=0
        )
        self.assertTrue(h100_park["park"])
        self.assertEqual(h100_park["park_mhz"], 900)
        blocked = u123.noncritical_barrier_park_plan(
            profile="h100", predicted_wait_ms=800.0, wait_power_w=350.0, n_gpus=2, next_mhz=1350
        )
        self.assertFalse(blocked["park"])

        fired = []
        timer = u123.PersistentUnlockTimer(lambda: fired.append(1))
        try:
            timer.schedule(0.02)
            time.sleep(0.08)
            self.assertEqual(timer.fired_count, 1)
            self.assertEqual(fired, [1])
        finally:
            timer.close()

    def test_phase_attributed_feedback_ignores_unrelated_spike(self) -> None:
        cl = u123.PhaseAttributedClosedLoop()
        pk = u123.PhysicsKey("DIT", "360p_m", 4, 1500)
        r1 = cl.observe_phase(
            physics_key=pk, placement_key=("g0123", 0), phase_ms=500.0, predicted_ms=400.0, unrelated_spike=True
        )
        self.assertEqual(r1["action"], "ignored_unrelated_spike")
        self.assertFalse(cl.is_in_cooldown(pk))
        r2 = cl.observe_phase(
            physics_key=pk, placement_key=("g4567", 1), phase_ms=500.0, predicted_ms=400.0, unrelated_spike=False
        )
        self.assertEqual(r2["action"], "phase_veto")
        self.assertTrue(cl.is_in_cooldown(pk))

    def test_dual_node_feasible_splits_and_permutation(self) -> None:
        splits = u123.feasible_splits(4, 8, 8)
        self.assertIn((4, 0), splits)
        self.assertIn((0, 4), splits)
        tasks = [{"name": "t0", "gpus": [0, 1, 8, 9], "dependencies": [], "args": {"sp": 4}}]
        remapped = u123.remap_tasks_physical(tasks, u123.FIXED_PERM_2X8)
        self.assertEqual(remapped[0]["gpus"], [0, 1, 4, 5])  # all on node 0

    def test_conservative_lower_bound_unknown_zero(self) -> None:
        tasks = [
            {"name": "a", "shape_key": "known", "dependencies": []},
            {"name": "b", "shape_key": "unseen", "dependencies": ["a"]},
        ]
        self.assertEqual(u123.conservative_remaining_lower_bound_ms(tasks, {"known": 500.0}), 500.0)

    def test_portable_megatron_plans_all_devices(self) -> None:
        for fam in ("h100", "h200", "h200_n16", "b300", "5090"):
            pf = meg.build_synthetic_check_plan("flexsp", fam, "qwen3_8b/github", warmup=10, meas=50)
            res_f = meg.check_plan(pf)
            self.assertEqual(res_f["status"], "VALID_PORTABLE_PLAN")
            self.assertEqual(res_f["FLOP_r"], "1.0000")
            pa = meg.build_synthetic_check_plan("arachne", fam, "hunyuan_60l__Stage2_720p", warmup=10, meas=50)
            res_a = meg.check_plan(pa)
            self.assertEqual(res_a["status"], "VALID_PORTABLE_PLAN")
            self.assertGreater(res_a["l2_locks"], 0)
            if fam == "b300":
                self.assertEqual(res_a["tdp_w"], 1100.0)
                self.assertEqual(res_a["park_mhz"], 1102)

    def test_optional_flexsp_and_arachne_adapters(self) -> None:
        if fcb is not None:
            short = fcb.plan_flexsp_group_clocks_r123(
                family="b300",
                groups=[
                    {"ranks": [0, 1, 2, 3], "sm_ms": 900.0, "comm_ms": 100.0, "sm_eff_mhz_boost": 1650.0},
                    {"ranks": [4, 5, 6, 7], "sm_ms": 100.0, "comm_ms": 300.0, "sm_eff_mhz_boost": 1650.0},
                ],
                rung_comp_stretch={1650: 1.05, 1500: 1.12, 1350: 1.22, 1200: 1.35, 1102: 1.5},
                rung_power_w={1650: 780.0, 1500: 640.0, 1350: 510.0, 1200: 410.0, 1102: 340.0},
                boost_power_w=950.0,
            )
            self.assertEqual(short["targets"][4], 0)
            self.assertEqual(short["group_decisions"][1]["guard_reason"], "below_theta_settle_gate")
            res = fcb.plan_flexsp_group_clocks_r123(
                family="b300",
                groups=[
                    {"ranks": [0, 1, 2, 3], "sm_ms": 1000.0, "comm_ms": 400.0, "sm_eff_mhz_boost": 1650.0},
                    {"ranks": [4, 5, 6, 7], "sm_ms": 100.0, "comm_ms": 600.0, "sm_eff_mhz_boost": 1650.0},
                ],
                rung_comp_stretch={1650: 1.05, 1500: 1.12, 1350: 1.22, 1200: 1.35, 1102: 1.5},
                rung_power_w={1650: 780.0, 1500: 640.0, 1350: 510.0, 1200: 410.0, 1102: 340.0},
                boost_power_w=950.0,
            )
            self.assertEqual(res["targets"][0], 0)
            self.assertEqual(res["targets"][4], 1102)
        if ap is not None:
            pol = ap.ArachneUnifiedPolicy(ap.ArachneUnifiedConfig.default_for("h200", 16))
            tasks = [{"name": "t", "gpus": [0, 1, 8, 9], "dependencies": [], "args": {"sp": 4}}]
            self.assertEqual(pol.prepare_dag_tasks(tasks)[0]["gpus"], [0, 1, 4, 5])
            self.assertTrue(pol.should_lookahead_upshift(1350, 0))
            self.assertFalse(pol.should_lookahead_upshift(1350, 1500))


if __name__ == "__main__":
    unittest.main()

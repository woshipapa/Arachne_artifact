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
import tcp_topology_model_r124 as topo124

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

    def test_deep_slack_selector_and_online_calibrator(self) -> None:
        try:
            import exec_megatron_live_r123 as m123
        except ImportError:
            return
        # Deep-slack group (ratio 0.20) drops to 900 MHz on H100; near-straggler (0.90) stays 0.
        h100_clk = m123.select_slack_safe_mhz([1000.0, 200.0, 900.0, 500.0], "h100")
        self.assertEqual(h100_clk[0], 0)
        self.assertEqual(h100_clk[1], 900)
        self.assertEqual(h100_clk[2], 0)
        self.assertEqual(h100_clk[3], 1050)
        # RTX 5090 never drops below verified 1650 MHz floor.
        clk_5090 = m123.select_slack_safe_mhz([1000.0, 100.0, 400.0, 900.0], "5090")
        self.assertEqual(clk_5090[0], 0)
        self.assertEqual(clk_5090[1], 1650)
        self.assertEqual(clk_5090[3], 0)
        # OnlineTimingCalibrator learns per-doc overhead so 6-doc bin (30,448 tok) beats naive quadratic proxy!
        cal = m123.OnlineTimingCalibrator("flexsp")
        true_w = (120.0, 18.0, 4.0)
        feats = [
            (2.0, 32.24, 9.75),
            (6.0, 30.45, 2.91),
            (3.0, 24.00, 3.20),
            (5.0, 28.00, 1.80),
            (1.0, 31.80, 10.11),
            (4.0, 20.00, 1.50),
        ]
        for f in feats:
            cal.add(f, sum(w * x for w, x in zip(true_w, f)))
        self.assertTrue(cal.fit())
        p2 = cal.predict((2.0, 32.24, 9.75))
        p6 = cal.predict((6.0, 30.45, 2.91))
        self.assertGreater(p6, p2)  # correctly identifies 6-doc bin as straggler!
        self.assertTrue(cal.observe_measured_group_times([1000.0, 1050.0], [False, True]))
        self.assertGreater(cal.margin, 1.12)
        # Collinear DP=1 regression check: active-set NNLS prevents post-clamp blow-up!
        cal_dp1 = meg.PortableTimingCalibrator("flexsp")
        for feat, y in [
            ((8.0, 44.04, 5.10), 1650.0),
            ((8.0, 51.78, 8.60), 1820.0),
            ((8.0, 50.91, 6.40), 1740.0),
            ((8.0, 54.04, 8.30), 1810.0),
            ((8.0, 57.45, 11.5), 1960.0),
            ((8.0, 44.55, 4.40), 1610.0),
        ]:
            cal_dp1.add(feat, y)
        self.assertTrue(cal_dp1.fit())
        self.assertLess(cal_dp1.predict((1.0, 2.048, 0.042)), 300.0)
        short_park = meg.zero_overhead_barrier_park_decision("h100", max_pred_ms=800.0, local_compute_ms=600.0)
        self.assertFalse(short_park["park"])
        self.assertTrue(short_park["pre_unlock_now"])
        long_park = meg.zero_overhead_barrier_park_decision("h100", max_pred_ms=1500.0, local_compute_ms=600.0)
        self.assertTrue(long_park["park"])
        self.assertEqual(long_park["park_mhz"], 900)
        self.assertGreater(long_park["restore_delay_s"], 0.0)

    def test_tcp_topology_model_r124_splits_fit_session_and_colocation(self) -> None:
        groups = {0: list(range(0, 8)), 1: list(range(8, 16))}
        splits6 = topo124.fair_priority1_split_plans(6, groups)
        self.assertIn({0: 6}, splits6)
        self.assertIn({1: 6}, splits6)
        self.assertIn({0: 3, 1: 3}, splits6)
        self.assertTrue(all(0 not in p.values() and sum(p.values()) == 6 for p in splits6))

        # 2.83 GB/s LAN TCP resolves to task_pooled preserving native B=1.479047 (~1.14x aligned penalty, T46),
        # while <1 GB/s Gloo/TCP resolves to dit_only (~40x+)
        lan_obs = [
            {"op": "VAE", "sp": 4, "intra_ms": 100.0, "cross_aligned_ms": 100.0},
            {"op": "DIT", "sp": 4, "intra_ms": 1000.0, "cross_aligned_ms": 2600.0},
        ]
        lan_fit = topo124.fit_arachne_topology_params(lan_obs, mode="auto", inter_bw_gbps=2.83)
        self.assertEqual(lan_fit["resolved_mode"], "task_pooled")
        self.assertAlmostEqual(lan_fit["fit_params"][4]["B"], 1.479047, places=5)
        self.assertGreater(lan_fit["aligned_penalty_by_sp"][4], 1.10)
        self.assertLess(lan_fit["aligned_penalty_by_sp"][4], 1.30)

        wan_obs = [
            {"op": "VAE", "sp": 6, "intra_ms": 0.7, "cross_aligned_ms": 0.7},
            {"op": "DIT", "sp": 6, "intra_ms": 900.0, "cross_aligned_ms": 54000.0},
        ]
        wan_fit = topo124.fit_arachne_topology_params(wan_obs, mode="auto", inter_bw_gbps=0.19)
        self.assertEqual(wan_fit["resolved_mode"], "dit_only")
        self.assertAlmostEqual(wan_fit["aligned_penalty_by_sp"][6], 60.0, places=2)

        # Dummy scheduler check for calibrated_topology_session (including ga58 fit_params equality)
        class _DummyTopo:
            def __init__(self, params_file: str, machine_size: int = 8, enable_topology: bool = True):
                self.default_params = {"A": 0.211386, "B": 1.479047}
                self.fit_params = {8: dict(self.default_params)}

        class _DummySched:
            TopologyModel = _DummyTopo
            @staticmethod
            def _generate_split_plans(k: int, mg: dict[int, list[int]]):
                return []

        with topo124.calibrated_topology_session(_DummySched, wan_fit):
            t1 = _DummySched.TopologyModel("fit_results.json", machine_size=8, enable_topology=True)
            t2 = _DummySched.TopologyModel("fit_results.json", machine_size=8, enable_topology=True)
            self.assertEqual(t1.fit_params, t2.fit_params)
            self.assertEqual(t1.fit_params[6], wan_fit["fit_params"][6])
            self.assertIn({0: 4}, _DummySched._generate_split_plans(4, groups))
        t_restored = _DummySched.TopologyModel("fit_results.json")
        self.assertAlmostEqual(t_restored.default_params["A"], 0.211386, places=5)

    def test_t52_same_card_dit_reuse_and_ancestor_guard_on_b300(self) -> None:
        import arachne_best_r122_portable as ab122
        pol = ab122.ArachneUnifiedPolicy(ab122.ArachneUnifiedConfig.default_for("b300", 8))
        dag = [
            {"name": "1_17_640_360_r0_VAE_g01", "op": "VAE", "gpus": [0, 1]},
            {"name": "1_17_640_360_r0_DIT_g23", "op": "DIT", "gpus": [2, 3]},
            {"name": "1_33_640_360_r1_VAE_g45", "op": "VAE", "gpus": [4, 5]},
            {"name": "1_33_640_360_r1_DIT_g23", "op": "DIT", "gpus": [2, 3]},
        ]
        prot = pol.reused_dit_protected_tasks(dag)
        self.assertIn("1_17_640_360_r0_VAE_g01", prot)
        self.assertIn("1_17_640_360_r0_DIT_g23", prot)
        self.assertIn("1_33_640_360_r1_DIT_g23", prot)
        dec = pol.decide_task_mhz(
            task_op="VAE", shape_bucket="360p", sp=2, sm_ms=200.0, comm_ms=20.0,
            boost_power_w=900.0, path_slack_ms=250.0,
            rung_comp_stretch={1650: 1.04, 1500: 1.09, 1350: 1.15},
            rung_power_w={1650: 680.0, 1500: 590.0, 1350: 510.0},
            has_same_card_dit_reuse=True,
        )
        self.assertEqual((dec["mhz"], dec["reason"]), (0, "t52_same_card_dit_reuse_protected"))
        fp = pol.plan_fence_park(
            predicted_wait_ms=400.0, wait_power_w=310.0, n_gpus=2, next_mhz=0,
            queue_quiescent=True, has_same_card_dit_reuse=True,
        )
        self.assertFalse(fp["park"])

        # Work-conserving VAE -> DiT same-node co-location
        tasks = [
            {"name": "1_49_656_352_0_VAE", "gpus": [0, 1], "dependencies": [], "args": {"task_type": "VAE", "sp": 2}},
            {"name": "1_49_656_352_0_DIT", "gpus": [8, 9, 10], "dependencies": ["1_49_656_352_0_VAE"], "args": {"task_type": "DIT", "sp": 3}},
        ]
        coloc = topo124.colocate_single_node_vae_to_dit(tasks, machine_size=8)
        self.assertEqual(coloc[0]["gpus"], [8, 9])
        self.assertEqual(coloc[1]["gpus"], [8, 9, 10])


if __name__ == "__main__":
    unittest.main()

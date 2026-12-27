"""Standalone CPU tests for ClockStrider Arachne extensions (no GPU/torch required)."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from t2v_flow import clockstrider_freq_adapter as adapter  # noqa: E402
from t2v_flow.clockstrider import ArachneClosedLoopL2, RungFeedback, handoff_slack  # noqa: E402


class _FakeDag:
    def __init__(self, tasks):
        self.by_name = {t["name"]: t for t in tasks}
        self.parents = {t["name"]: list(t.get("dependencies", [])) for t in tasks}


class ArachneClockStriderTests(unittest.TestCase):
    def test_adapter_edp_selection(self):
        f, t, e = adapter.select_edp_optimal_freq(
            [1980, 1650, 1500, 1350],
            lambda m: {1980: 1.00, 1650: 0.99, 1500: 1.01, 1350: 1.15}[m],
            lambda m: {1980: 700.0, 1650: 640.0, 1500: 590.0, 1350: 540.0}[m],
        )
        self.assertEqual(f, 1500)
        self.assertGreater(adapter.frequency_aware_effective_cost(t, e, 540.0), t)

    def test_handoff_slack_and_closed_loop_hysteresis_rollback(self):
        dag = _FakeDag([
            {"name": "vae0", "gpus": [0], "dependencies": [], "args": {"task_type": "VAE", "batch_size": 1, "num_frames": 17, "height": 720, "width": 1280}},
            {"name": "dit0", "gpus": [0], "dependencies": ["vae0"], "args": {"task_type": "DIT", "batch_size": 1, "num_frames": 17, "height": 720, "width": 1280}},
        ])
        ctrl = ArachneClosedLoopL2(world=8)

        def make_sample(wall_s, vae_end_ms, dit_start_ms, target_mhz):
            return {
                "time_s": wall_s,
                "ranks": [
                    {
                        "rank": 0,
                        "time_s": wall_s,
                        "phases": [
                            {"phase": "vae0", "admitted": True, "requested_mhz": 0, "target_mhz": target_mhz, "start_ms": 0.0, "end_ms": vae_end_ms, "cw_wait_ms": 0.0},
                            {"phase": "dit0", "admitted": True, "requested_mhz": 0, "target_mhz": 0, "start_ms": dit_start_ms, "end_ms": wall_s * 1000.0, "cw_wait_ms": 0.0},
                        ],
                    }
                ],
            }

        # Iter 1: 80 ms slack on 1000 ms step (8%) -> holds (needs 2 consecutive).
        s1 = make_sample(1.0, 200.0, 280.0, 0)
        ctrl.observe(dag, s1)
        self.assertAlmostEqual(s1["ranks"][0]["phases"][0]["handoff_slack_ms"], 80.0)
        self.assertEqual(s1["ranks"][0]["phases"][0]["r68"]["next_mhz"], 0)

        # Iter 2: second 8% slack -> steps down one rung to 1650 MHz.
        s2 = make_sample(1.0, 200.0, 280.0, 0)
        ctrl.observe(dag, s2)
        self.assertEqual(s2["ranks"][0]["phases"][0]["r68"]["next_mhz"], 1650)

        # Iter 3: +0.7% makespan overshoot -> immediate rollback to Boost (0).
        s3 = make_sample(1.007, 220.0, 280.0, 1650)
        ctrl.observe(dag, s3)
        r = s3["ranks"][0]["phases"][0]["r68"]
        self.assertTrue(r["rollback"])
        self.assertEqual(r["next_mhz"], 0)
        self.assertEqual(r["reason"], "overshoot")

        # Confirm apply overlays the rolled-back target cleanly.
        phases = [(0, {"phase": "vae0", "admitted": True, "requested_mhz": 0, "target_mhz": 1650})]
        ctrl.apply(dag, 0, phases)
        self.assertEqual(phases[0][1]["target_mhz"], 0)

    def test_rung_feedback_rejects_bad_clock(self):
        with self.assertRaises(ValueError):
            RungFeedback((0, 1650, 1500), 1234)


if __name__ == "__main__":
    unittest.main()

"""Separate switch edges, nominal energy and end-to-end wall guard."""

import math
import unittest
from physics import Graph, IDLE, runs, transition_energy, safe_cost
from protocol import make_task, phase_key
from policy import forecast


class Costs:
    reserve = {"DIT": 0.005}
    switch_ms = {"1": 70, "2": 90}
    reset_ms = {"1": 46, "2": 65}

    def cost(self, k, first):
        if k[2] == 129:
            return 3400, 2600
        return (1100, 740) if k[-1] else (1000, 950)

    def ceiling(self, k, first):
        return 1932


def build():
    tasks = [
        make_task(("DIT", 1, f, 64, 64, 1), i, [int(i == 0)])
        for i, f in enumerate([129, 33, 33])
    ]
    return Graph(tasks, Costs(), set(map(phase_key, tasks)), [0, 1500])


class CostChecks(unittest.TestCase):
    def test_overlap(self):
        g = build()
        clock = g.choose()
        self.assertEqual(clock, (0, 1500, 1500))
        q = g.score(clock)
        self.assertAlmostEqual(q["B_gpu_s"], (8 * 3400 - 3400 - 2200) / 1000)
        self.assertEqual(q["active_j"], 2600 + 2 * 740)
        e1, e2 = transition_energy((1000, 950), (1100, 740), 1, 70, 46)
        self.assertAlmostEqual(e1, (1.1 - 740 / 1100) * 15 + (0.95 - 740 / 1100) * 55)
        self.assertAlmostEqual(e2, (1.1 - 0.237) * 15)
        self.assertAlmostEqual(q["transition_j"], e1 + e2)
        self.assertAlmostEqual(q["E_j"], q["active_j"] + e1 + e2 + q["B_gpu_s"] * IDLE)
        self.assertEqual(safe_cost(1000, 1100, 0.005, 70, 46), 1226.5)
        self.assertAlmostEqual(g.score(clock, True)["active_j"], q["active_j"])
        self.assertEqual(g.base["transition_j"], 0)

    def test_release_is_reserved(self):
        g = build()
        g.reset[1] = 2000
        self.assertEqual(g.choose(), (0, 0, 1500))
        self.assertGreater(g.score((0, 1500, 1500), True)["T_ms"], g.base["T_ms"])
        with self.assertRaises(ValueError):
            safe_cost(500, 600, 0, 50, 14)

    def test_same_group(self):
        a, b, c = ({"gpus": z} for z in ([1, 2], [3, 4], [2, 4]))
        self.assertEqual(
            runs([a, b, a, a], [1500, 0, 1500, 1500]), [(0, 3), (1, 1), (0, 3), (0, 3)]
        )
        self.assertEqual(runs([a, c, a], [1350, 1350, 1350]), [(0, 0), (1, 1), (2, 2)])
        self.assertEqual(runs([a, a, a], [1500, 0, 1500]), [(0, 0), (1, 1), (2, 2)])
        self.assertEqual(runs([a, a], [1350, 1500]), [(0, 0), (1, 1)])

    def test_waiting_cost(self):
        g = dict(
            prices=[{"0": (1000, 950), "1650": (1100, 820), "1500": (1200, 760)}],
            reserve=[0.01],
            switch_ms=[70],
            reset_ms=[46],
        )
        v = forecast(
            g,
            0,
            1650,
            1500,
            [(dict(energy_j=1800, time_ms=2000), dict(active_ms=1100))],
            40,
        )
        self.assertAlmostEqual(v["budget_ms"], 70 + 46 + 100 + 0.02 * 2300)
        self.assertAlmostEqual(
            v["waiting_board_j"], 8 * IDLE * (v["budget_ms"] - 40) / 1000
        )
        self.assertTrue(math.isfinite(v["net_j"]) and v["net_j"] > 0)


if __name__ == "__main__":
    unittest.main()

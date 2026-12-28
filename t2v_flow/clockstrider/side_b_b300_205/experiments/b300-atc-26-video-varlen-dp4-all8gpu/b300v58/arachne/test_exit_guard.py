"""Synthetic CPU cases for the dependency needed to hide return service."""

from copy import deepcopy
import unittest

from exit_guard import assess, screen
from physics import Graph, edges
from policy import protect_live, rebuild, verify_exits, with_exit_proof


def fixture(mapping, dependencies=None):
    deps = dependencies or {}
    g = Graph.__new__(Graph)
    g.tasks = [
        dict(name=str(i), gpus=ranks, dependencies=[str(p) for p in deps.get(i, [])])
        for i, ranks in enumerate(mapping)
    ]
    g.parents = edges(g.tasks)
    g.table = [{0: (1000, 950), 1500: (1100, 730), 1350: (1200, 700)} for _ in g.tasks]
    g.table[0] = {0: (3500, 2650), 1500: (3900, 2300), 1350: (4300, 2110)}
    g.reserve = [0.02] * len(g.tasks)
    g.switch = [70] * len(g.tasks)
    g.reset = [50] * len(g.tasks)
    return g


def pack(g, clocks):
    return dict(
        tasks=g.tasks,
        parents=g.parents,
        prices=g.table,
        clocks=clocks,
        reserve=g.reserve,
        eligible=[True] * len(clocks),
        allowed_rungs=[[1350, 1500] for _ in clocks],
        switch_ms=g.switch,
        reset_ms=g.reset,
    )


class ExitTests(unittest.TestCase):
    def test_terminal_and_uncovered_successor(self):
        g = fixture([[2], [0, 1], [0]])
        self.assertLessEqual(g.score([0, 1500, 0], True)["T_ms"], 3500)
        bad, rows = assess(g, [0, 1500, 0])
        self.assertEqual(bad, [1])
        self.assertEqual([r["rank"] for r in rows if not r["accepted"]], [0])
        self.assertEqual(screen(g, [0, 1500, 0])[0], [0] * 3)
        self.assertEqual(screen(g, [0, 0, 1500])[0], [0, 0, 1500])

    def test_all_members(self):
        g = fixture([[2], [0, 1], [0], [1]], {2: [0, 1]})
        self.assertEqual(assess(g, [0, 1500, 0, 0])[0], [1])
        g = fixture([[2], [0, 1], [0], [1]], {2: [0, 1], 3: [0, 1]})
        self.assertEqual(assess(g, [0, 1500, 0, 0])[0], [])
        g.reset[1] = 2500
        self.assertEqual(assess(g, [0, 1500, 0, 0])[0], [1])

    def test_no_self_gate(self):
        g = fixture([[2], [0], [1], [0]], {2: [1], 3: [1, 2]})
        bad, rows = assess(g, [0, 1500, 0, 0])
        self.assertEqual(bad, [1])
        self.assertIsNone(rows[0]["witness"])

    def test_early_peer_and_veto(self):
        g = fixture([[3], [0], [1], [0]], {3: [2]})
        # Parent 2 might finish early, especially if its own cap is vetoed.
        g.table[2] = {0: (1300, 1100), 1500: (1600, 950)}
        g.reserve[2] = 0.15
        for f in (0, 1500):
            self.assertIn(1, assess(g, [0, 1500, f, 0])[0])
        g.reserve[2] = 0.0
        self.assertNotIn(1, assess(g, [0, 1500, 0, 0])[0])

    def test_retained_then_split(self):
        g = fixture([[2], [0, 1], [0, 1]])
        self.assertEqual(screen(g, [0, 1500, 1500])[0], [0, 1500, 1500])
        self.assertEqual(screen(g, [0, 1500, 0])[0], [0, 0, 0])
        data = with_exit_proof(pack(g, [0, 1500, 1500]))
        offers = [dict(target_mhz=k, admitted=bool(k)) for k in [0, 1500, 0]]
        protect_live(data, offers)
        self.assertTrue(offers[1]["release_guard_veto"])
        self.assertFalse(offers[1]["admitted"])
        self.assertEqual(offers[1]["target_mhz"], 0)

    def test_evidence_is_recomputed(self):
        g = fixture([[2], [0, 1], [0, 1]], {2: [0]})
        orig = pack(g, [0, 1500, 0])
        saved = deepcopy(orig)
        record = with_exit_proof(orig)
        self.assertEqual(orig, saved)
        verify_exits(record, rebuild(record))
        record["release_guard"][0]["evidence"][0]["margin_ms"] += 1
        with self.assertRaises(ValueError):
            verify_exits(record, rebuild(record))


if __name__ == "__main__":
    unittest.main()

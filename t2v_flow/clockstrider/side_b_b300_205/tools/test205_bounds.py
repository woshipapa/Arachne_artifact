import unittest

from bound205_video import contiguous, earliest_possible_ms, paths
from split205_tail import summarize


class Timing(unittest.TestCase):
    def test_no_free_restore_and_floor(self):
        self.assertEqual(earliest_possible_ms(61, 55), 726)
        self.assertEqual(earliest_possible_ms(15, 15), 180)
        with self.assertRaises(ValueError):
            earliest_possible_ms(15, 14)

    def test_contiguous_across_other_ranks(self):
        tasks = [{"gpus": g} for g in [[0, 1], [2, 3], [1, 0], [0, 1], [0], [0, 1]]]
        selected = set(contiguous(tasks))
        self.assertIn((0, 2, 3), selected)
        self.assertIn((2, 3), selected)
        self.assertNotIn((3, 5), selected)
        self.assertNotIn((0, 3), selected)
        self.assertEqual(len(selected), 9)

    def test_parallel_edges(self):
        graph = dict(
            tasks=[{}] * 4,
            prices=[{"0": (t, 0)} for t in (2, 3, 5, 11)],
            parents=[[], [], [0, 1], [2]],
            boost={"T_ms": 19},
        )
        _, left, right, total = paths(graph)
        self.assertEqual(total, 19)
        self.assertEqual(left, [0, 0, 3, 8])
        self.assertEqual(right, [16, 16, 11, 0])
        graph["boost"]["T_ms"] = 21
        with self.assertRaises(ValueError):
            paths(graph)

    def test_keep_negative_remainder(self):
        row = {
            "wall_ms": 1,
            "max_pre_dp_ms": 2,
            "remainder_ms": -1,
            "local_remainder_ms": -2,
            "barrier_remainder_ms": 1,
        }
        self.assertEqual(summarize([{"delta": row}])["mean"]["remainder_ms"], -1)
        self.assertIsNone(summarize([])["mean"])


if __name__ == "__main__":
    unittest.main()

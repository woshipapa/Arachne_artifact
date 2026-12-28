"""CPU shape-coverage tests. No simulated records are experiment evidence."""

from copy import deepcopy
import unittest
from priming import union, expected, seal, validate
from protocol import make_task


def row(i):
    def placement(width):
        enc = make_task(("VAE", 1, 33, 352, 656, width), 0, list(range(width)))
        dit = make_task(("DIT", 1, 33, 352, 656, 8), 0, list(range(8)))
        dit["args"]["data_source_task"] = enc["name"]
        return dict(tasks=[enc, dit])

    return dict(iter=i, native=placement(1), joint=placement(2 if i == 59 else 1))


class Priming(unittest.TestCase):
    def setUp(self):
        self.plan = dict(model="hunyuan_60l", plans=[row(i) for i in range(60)])
        self.jobs = union(self.plan["plans"])
        self.records = []
        for rank in range(8):
            keys = expected(self.jobs, rank)
            self.records.append(
                dict(
                    rank=rank,
                    count=len(keys),
                    sha256=seal(keys),
                    dit=2,
                    layers=[2, 1],
                    e0=100,
                    e1=1100,
                    t0=10,
                    t1=1000000010,
                )
            )

    def test_both_placements(self):
        proof = validate(self.plan, self.records)
        self.assertEqual(proof["global_shapes"], 4)
        self.assertEqual(proof["rank_counts"], [4, 3, 2, 2, 2, 2, 2, 2])
        self.assertEqual(proof["duration_s"], 1)
        self.assertEqual(proof["excluded_j"], 8)

    def test_order_and_meter(self):
        for field, value in [
            ("rank", 5),
            ("dit", 1),
            ("sha256", ""),
            ("e1", 100),
            ("count", 0),
            ("t1", 10),
            ("layers", [1]),
        ]:
            broken = deepcopy(self.records)
            broken[4][field] = value
            with self.assertRaises(ValueError):
                validate(self.plan, broken)

    def test_last_measured_shape_is_required(self):
        self.plan["plans"][59]["joint"] = row(0)["joint"]
        with self.assertRaises(ValueError):
            validate(self.plan, self.records)
        with self.assertRaises(ValueError):
            union(self.plan["plans"][:-1])


if __name__ == "__main__":
    unittest.main()

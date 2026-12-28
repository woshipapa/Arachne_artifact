"""Negative tests for the priming boundary. No GPU libraries required."""

from copy import deepcopy
import unittest
from prime205_flex import prove


def fixture():
    header = dict(kind="replay", model="test", dataset="tape", arms=list("ABCDE"))
    records = [dict(e0_mj=40, t0_ns=50) for _ in range(8)]
    prime = dict(
        kind="prime",
        depth=1,
        ranks=[
            dict(
                rank=i,
                t0_ns=10,
                t1_ns=30,
                seconds=20 / 1e9,
                e0_mj=1,
                e1_mj=10,
                shapes=[[8, 1024], [8, 8192]],
            )
            for i in range(8)
        ],
    )
    actions = {
        a: dict(groups=[dict(ranks=list(range(8)), sp=8, slots=[0])])
        for a in header["arms"]
    }
    rows = [
        dict(case=dict(index=i, lengths=[8192 if i == 59 else 1024]), actions=actions)
        for i in range(60)
    ]
    plan = dict(models={"test": dict(cells={"tape": rows})}, arms=header["arms"])
    data = [header, prime] + [
        dict(kind="iteration", index=i, arm=a, records=records)
        for i in range(60)
        for a in header["arms"]
    ]
    return data, plan


class TestPrime(unittest.TestCase):
    def test_all_shapes(self):
        data, plan = fixture()
        result = prove(data, plan, True)
        self.assertEqual(result["rank_counts"], [2] * 8)
        self.assertAlmostEqual(result["excluded_j"], 0.072)
        self.assertIsNone(prove(data, plan, False)["excluded_j"])

    def test_late_missing_or_overlap(self):
        data, plan = fixture()
        for case in (
            dict(shapes=[[8, 1024]]),
            dict(rank=0),
            dict(t1_ns=50),
            dict(e1_mj=41),
            dict(e0_mj=11),
            dict(seconds=1),
        ):
            with self.subTest(case=case):
                copy = deepcopy(data)
                copy[1]["ranks"][7].update(case)
                with self.assertRaises(ValueError):
                    prove(copy, plan, True)
        data[1], data[2] = data[2], data[1]
        with self.assertRaises(ValueError):
            prove(data, plan, True)


if __name__ == "__main__":
    unittest.main()

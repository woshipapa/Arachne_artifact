"""No GPU imports or device calls. Check the sequencer with an in-memory sink."""

import unittest
from unittest.mock import patch

from control import Sequencer
from group_control import Votes


class GroupVotes(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.seq = Sequencer(self.calls.append, [1350, 1500, 1650])
        graph = dict(
            tasks=[dict(gpus=[1, 3]), dict(gpus=[2, 6]), dict(gpus=[4])],
            clocks=[1500, 1650, 0],
            eligible=[True, True, False],
        )
        self.v = Votes([{}] * 10 + [dict(iter=10, native=graph, joint=graph)], self.seq)

    def test_gang(self):
        a, b = [10, "L2", 0, 1500], [10, "L2", 1, 1650]
        self.assertIsNone(self.v.submit(3, a))
        self.assertIsNone(self.v.submit(6, b))
        self.assertEqual(self.calls, [])
        self.assertEqual(self.v.submit(2, b)["changed"], [2, 6])
        self.assertEqual(self.v.submit(1, a)["changed"], [1, 3])
        self.assertEqual(self.seq.state, [0, 1500, 1650, 1500, 0, 0, 1650, 0])
        with self.assertRaises(ValueError):
            self.v.finish()
        for r in (1, 6, 2, 3):
            self.v.submit(r, [10, "L2", int(r in (2, 6)), 0])
        self.v.finish()
        self.assertEqual((self.seq.writes, self.seq.locks, len(self.calls)), (8, 4, 4))
        with self.assertRaises(ValueError):
            self.v.submit(1, a)

    def test_auth_and_liveness(self):
        for r, query in [
            (4, [10, "L2", 0, 1500]),
            (1, [9, "L2", 0, 1500]),
            (3, [10, "L2", 0, 1350]),
            (4, [10, "Closed", 2, 1350]),
            (1, [10, "Closed", 0, 0]),
            (1, [10, "Closed", 0, 1650]),
            (1, [10, "Native", 0, 1500]),
            (1, [10, "L1", 0, 1500]),
            (1, [10, "Closed", 0, 1345]),
            (True, [10, "L2", 0, 1500]),
        ]:
            with self.assertRaises(ValueError):
                self.v.submit(r, query)
        with patch("group_control.monotonic", return_value=10):
            self.v.submit(1, [10, "Closed", 0, 1350])
        for r, f in ((1, 1350), (3, 1500)):
            with self.assertRaises(ValueError):
                self.v.submit(r, [10, "Closed", 0, f])
        self.assertEqual(self.calls, [])
        with (
            patch("group_control.monotonic", return_value=36),
            self.assertRaises(ValueError),
        ):
            self.v.check_age()
        self.assertEqual(self.v.submit(3, [10, "Closed", 0, 1350])["lock_writes"], 2)


if __name__ == "__main__":
    unittest.main()

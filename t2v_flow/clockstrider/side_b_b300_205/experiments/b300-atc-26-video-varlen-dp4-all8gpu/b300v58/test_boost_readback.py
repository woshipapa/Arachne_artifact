"""Synthetic inter-arm checks. No GPU access."""

import unittest
from unittest.mock import patch

import boost_readback as b


class InterArm(unittest.TestCase):
    def test_recovery_after_dip(self):
        mhz = iter([2032, 1800, 1905, 2002])
        with patch.object(b.time, "sleep"):
            proof = b.witness(lambda: next(mhz))
        self.assertEqual(len(proof["samples"]), 4)
        self.assertGreater(b.verify(proof, 0, 2**63), 0)

    def test_no_stale_or_early_ack(self):
        q = dict(start=20, samples=[[21, 1905], [22, 2032]])
        b.verify(q, 20, 22)
        for lo, hi in [(21, 22), (20, 21)]:
            with self.assertRaises(ValueError):
                b.verify(q, lo, hi)
        for rows in [[[21, 2032]], [[21, 2032], [21, 2032]], [[21, 1800], [22, 2032]]]:
            with self.assertRaises(ValueError):
                b.verify(dict(q, samples=rows), 20, 22)

    def test_bounded(self):
        with (
            patch.object(b.time, "monotonic_ns", side_effect=[0, 1, 1_500_000_001]),
            patch.object(b.time, "sleep"),
        ):
            q = b.witness(lambda: 1650)
        self.assertEqual(len(q["samples"]), 2)
        with self.assertRaises(ValueError):
            b.verify(q, 0, 2**63)


if __name__ == "__main__":
    unittest.main()

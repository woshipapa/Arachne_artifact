"""CPU regressions for observations enclosing the measured worker interval."""

import unittest
from host205_text import host_delta


def sample(ns, n, gc2_count=0):
    return dict(
        ns=ns,
        voluntary=n,
        involuntary=n,
        minor_faults=n,
        major_faults=0,
        thread_cpu_ns=n,
        collections=[n, n, gc2_count],
    )


class TestHost(unittest.TestCase):
    def test_witness(self):
        rec = dict(
            host_observation=[sample(100, 1), sample(160, 2, 1)], t0_ns=110, t1_ns=140
        )
        d = host_delta(rec)
        self.assertEqual((d["gc2"], d["involuntary"], d["major_faults"]), (1, 1, 0))

    def test_interrupted_cuts(self):
        for after in [sample(130, 2), sample(160, 0), sample(160, 2, 0)]:
            with self.subTest(after=after):
                rec = dict(
                    host_observation=[sample(100, 1, 1), after], t0_ns=110, t1_ns=140
                )
                with self.assertRaises(ValueError):
                    host_delta(rec)


if __name__ == "__main__":
    unittest.main()

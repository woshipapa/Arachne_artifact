import unittest
from control import Sequencer


class TestDeltas(unittest.TestCase):
    def test_noop_and_recovery(self):
        calls = []
        seq = Sequencer(calls.append, [1350, 1800])
        self.assertEqual(seq.change(0, "all", [0] * 8)["clock_writes"], 0)
        self.assertFalse(calls)
        for x in [1350, 1350, 1800, 0]:
            seq.change(0, "all", [x] + [0] * 7)
        self.assertEqual((seq.writes, seq.locks, len(calls)), (3, 2, 3))
        self.assertEqual(calls[-1], dict.fromkeys(range(8), 0))
        with self.assertRaises(ValueError):
            seq.change(1, "all", [0] * 8)
        with self.assertRaises(ValueError):
            seq.change(0, "all", [True] * 8)
        with self.assertRaises(ValueError):
            seq.change(1, "local", 1350)

    def test_local(self):
        seq = Sequencer(lambda x: None, [1350])
        for i in (6, 1, 7):
            seq.change(i, "local", 1350)
        self.assertEqual(
            seq.change(1, "local", 0)["targets"], [0, 0, 0, 0, 0, 0, 1350, 1350]
        )
        with self.assertRaises(ValueError):
            seq.change(8, "local", 0)

    def test_failure(self):
        def fail(_):
            raise IOError("rollback outside scope")

        seq = Sequencer(fail, [1350])
        with self.assertRaises(IOError):
            seq.change(2, "local", 1350)
        self.assertIsNone(seq.state)
        self.assertEqual(seq.writes, 0)


if __name__ == "__main__":
    unittest.main()

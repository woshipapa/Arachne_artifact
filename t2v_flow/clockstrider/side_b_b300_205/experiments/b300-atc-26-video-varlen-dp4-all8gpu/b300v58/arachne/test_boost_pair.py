"""CPU checks of the independent diagnostic enrollment and ordering."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from protocol import ARMS
from replay import arms_for, trial_order


class PairTest(unittest.TestCase):
    def test_separate_schedule(self):
        selected = [trial_order({"iter": i}, True) for i in range(60)]
        for part in (selected[:10], selected[10:]):
            self.assertEqual(
                Counter(part),
                {("Native", "L1"): len(part) // 2, ("L1", "Native"): len(part) // 2},
            )
        for i in range(60):
            self.assertEqual(set(trial_order({"iter": i}, False)), set(ARMS))

    def test_mirror(self):
        for i in range(60):
            p = {"iter": i}
            self.assertEqual(
                trial_order(p, True, True), tuple(reversed(trial_order(p, True)))
            )
            with self.assertRaises(ValueError):
                trial_order(p, False, True)

    def test_hold_binding(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            sig = dict(
                admissible=False,
                decision="HOLD before execution",
                replanned_of_50=2,
                l2_only_locks=0,
                joint_locks=0,
            )
            seal = dict(plan_sha256="fixed", res="360p", counts={"replanned": 2})

            def check(changes):
                v = dict(plan_sha256="fixed", cells={"360p": dict(sig, **changes)})
                (path.parent / "preflight.json").write_text(json.dumps(v))
                return arms_for(path, seal, True)

            self.assertEqual(check({}), ARMS[:2])
            self.assertEqual(arms_for(path, seal, False), ARMS)
            for changes in (
                dict(admissible=True),
                dict(replanned_of_50=0),
                dict(decision="admit"),
                dict(l2_only_locks=5, joint_locks=1),
            ):
                with self.assertRaises(ValueError):
                    check(changes)
            seal["plan_sha256"] = "other"
            with self.assertRaises(ValueError):
                check({})


if __name__ == "__main__":
    unittest.main()

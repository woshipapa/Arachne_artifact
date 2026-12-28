"""Offline tests of the 50-position end-to-end summary."""

from unittest import TestCase
from iter205_means import summarize, LABELS, UNIFORM


def trial(labels=LABELS):
    arms = {}
    rows = []
    for n, k in enumerate(labels):
        speed = 1.0 - 0.05 * n
        # The arithmetic mean of per-window watts is intentionally unequal to E/T.
        for i in range(10, 60):
            t = (i - 9) * speed
            rows.append(
                dict(
                    index=i,
                    arm=k,
                    T_s=t,
                    E_j=1000 * speed,
                    B_gpu_s=2 * t,
                    P_avg_w=1000 * speed / t,
                    clock_writes=0,
                    lock_writes=0,
                    feedback_evals=0,
                    rewrites=0,
                    rollbacks=0,
                )
            )
        arms[k] = dict(
            label=k,
            T_s=1275 * speed,
            E_j=50000 * speed,
            B_gpu_s=2550 * speed,
            P_avg_w=50000 / 1275,
            clock_writes=0,
            lock_writes=0,
            feedback_evals=0,
            feedback_rewrites=0,
            rollbacks=0,
            vs_base=dict(T_s=-5 * n, E_j=-5 * n, B_gpu_s=-5 * n, P_avg_w=0),
        )
    return dict(warmup=10, measured=50, FLOP_r=1, node_rc=0, arms=arms), rows


class TrialTests(TestCase):
    def test_units(self):
        for names in (LABELS, LABELS[:2], UNIFORM):
            receipt, rows = trial(names)
            result = summarize(receipt, list(reversed(rows)))
            for i, k in enumerate(names):
                q = result[k]
                self.assertAlmostEqual(q["mean_T_s"], 25.5 * (1 - 0.05 * i))
                self.assertAlmostEqual(q["mean_E_kj"], 1 - 0.05 * i)
                self.assertAlmostEqual(q["P_avg_w"], 50000 / 1275)
                self.assertAlmostEqual(q["iter_energy_saved_kj"], 0.05 * i)
                self.assertAlmostEqual(q["iter_energy_reduction_pct"], 5 * i)
                self.assertAlmostEqual(q["delta_iter_energy_pct"], -5 * i)

    def test_reject(self):
        a, r = trial()
        for bad in (
            dict(node_rc=1),
            dict(warmup=0),
            dict(FLOP_r=0.999),
            dict(measured=49),
        ):
            with self.assertRaises(ValueError):
                summarize(dict(a, **bad), r)
        for bad in (
            dict(index=9),
            dict(index=11),
            dict(index=10.5),
            dict(arm="L1"),
            dict(T_s=1.01),
            dict(E_j=1100),
            dict(P_avg_w=float("nan")),
            dict(B_gpu_s=100),
            dict(clock_writes=1),
            dict(feedback_evals=1),
        ):
            with self.assertRaises(ValueError):
                summarize(a, [dict(r[0], **bad)] + r[1:])
        with self.assertRaises(ValueError):
            summarize(a, r[1:])
        with self.assertRaises(ValueError):
            summarize(a, r + [r[0]])
        a["arms"][LABELS[2]]["mean_T_s"] = 0.0
        with self.assertRaises(ValueError):
            summarize(a, r)

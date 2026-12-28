"""Fail closed on phantom reuse, missed commands and split cycle reads."""

from copy import deepcopy
import unittest

from check205_delivery import video_channels, wait_trace


def fixture():
    entry = dict(changed=[0, 1], targets=[1350, 1350], lock_writes=2, end_ns=10)
    exit_op = dict(changed=[0, 1], targets=[0, 0], lock_writes=0, begin_ns=50)
    head = dict(
        index=1, requested_mhz=1350, target_mhz=1350, transitions=[entry, exit_op]
    )
    tail = dict(
        index=3,
        requested_mhz=1350,
        target_mhz=1350,
        transitions=[],
        retained_from=1,
        retained_entry_ns=10,
        active_start_ns=30,
        active_end_ns=49,
    )
    ranks = [dict(rank=i, phases=deepcopy([head, tail])) for i in range(2)]
    stats = dict(clock_writes=4, lock_writes=2, retained_rank_phases=2)
    rows = [dict(ranks=ranks, **stats)]
    return rows, stats


class TestDelivery(unittest.TestCase):
    def test_no_cap(self):
        t = dict(clock_writes=0, lock_writes=0, retained_rank_phases=0)
        rows = [
            dict(
                ranks=[
                    dict(
                        rank=0,
                        phases=[dict(requested_mhz=0, target_mhz=0, transitions=[])],
                    )
                ],
                **t,
            )
        ]
        self.assertEqual(video_channels(rows, t, 0)["issued_locks"], 0)

    def test_two_rank_retained(self):
        rows, t = fixture()
        got = video_channels(rows, t, 4)
        self.assertEqual(
            (got["issued_locks"], got["issued_releases"], got["covered_rank_phases"]),
            (2, 2, 4),
        )
        with self.assertRaises(ValueError):
            video_channels(rows, t, 2)

    def test_cannot_hide_a_gap(self):
        for k, val in [
            ("target_mhz", 1500),
            ("retained_entry_ns", 9),
            ("active_end_ns", 51),
            ("retained_from", 0),
        ]:
            with self.subTest(field=k):
                rows, t = fixture()
                rows[0]["ranks"][1]["phases"][1][k] = val
                with self.assertRaises(ValueError):
                    video_channels(rows, t, 4)
        rows, t = fixture()
        rows[0]["ranks"][0]["phases"].insert(
            1, dict(requested_mhz=0, target_mhz=0, transitions=[])
        )
        with self.assertRaises(ValueError):
            video_channels(rows, t, 4)

    def test_wait_locations(self):
        j = dict(
            ranks=[
                dict(
                    rank=2,
                    phases=[
                        dict(
                            index=3,
                            target_mhz=1500,
                            sm_mhz_end=1500,
                            cw_wait_ms=0.01,
                            reset_ms=100,
                            active_ms=1500,
                        ),
                        dict(index=6, target_mhz=0, cw_wait_ms=0, reset_ms=0),
                    ],
                )
            ],
            cw_wait_ms=100.01,
            cw_wait_max_ms=100,
        )
        op = dict(
            phase_id=[17, "Closed", 3],
            duration_ms=100.4,
            lock_writes=0,
            clock_writes=1,
            changed=[2],
        )
        trial = dict(release_ms={"1": 55})
        v = wait_trace(j, [op], trial)
        self.assertEqual(v["edge_waits"][0]["next_task"], 6)
        self.assertTrue(v["edge_service"][0]["exceeds_median_price"])
        with self.assertRaises(ValueError):
            wait_trace(dict(j, cw_wait_ms=0.01), [op], trial)

    def test_false_writes(self):
        for field in ("clock_writes", "lock_writes", "retained_rank_phases"):
            for scope in ("visit", "aggregate"):
                with self.subTest(scope=scope, field=field):
                    rows, t = fixture()
                    (rows[0] if scope == "visit" else t)[field] += 1
                    with self.assertRaises(ValueError):
                        video_channels(rows, t, 4)
        rows, t = fixture()
        rows[0]["ranks"][0]["phases"][0]["transitions"][0]["changed"] = [1]
        with self.assertRaises(ValueError):
            video_channels(rows, t, 4)


if __name__ == "__main__":
    unittest.main()

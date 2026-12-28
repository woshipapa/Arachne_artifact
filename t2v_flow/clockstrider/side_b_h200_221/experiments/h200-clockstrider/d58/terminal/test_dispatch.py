"""Exercise races using CPU fakes and the existing per-rank writer."""

from copy import deepcopy
import threading
import tempfile
from pathlib import Path
from unittest import TestCase

from latest58 import LatestClock
from .dispatch import Terminal, VERSION, remaining
from .evidence import dwell, flags, marker


class Block:
    def register_forward_pre_hook(self, fn):
        self.cb = fn
        return self

    def remove(self):
        self.cb = None


class Event:
    def __init__(self):
        self.ready = threading.Event()
        self.called = threading.Event()
        self.recorded = False
        self.fail = False

    def record(self):
        assert not self.recorded
        self.recorded = True

    def query(self):
        assert self.recorded
        self.called.set()
        if self.fail:
            raise ValueError("marker query")
        return self.ready.wait(timeout=2)


class Driver:
    def __init__(self):
        self.actions = []
        self.fired = threading.Event()

    def nvmlDeviceSetGpuLockedClocks(self, h, lo, hi):
        assert lo == hi
        self.actions.append(lo)
        self.fired.set()

    def nvmlDeviceResetGpuLockedClocks(self, h):
        self.actions.append(0)


class Observer(TestCase):
    def setUp(self):
        self.blocks = [Block() for _ in range(30)]
        self.events = []
        self.driver = Driver()
        self.clock = LatestClock(0, self.driver, 0)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.clock.failure_file = Path(temp.name) / "writer.json"
        self.tail = Terminal(self.blocks, self.make)
        self.addCleanup(self.clock.close)
        self.addCleanup(self.tail.close)

    def make(self):
        evt = Event()
        self.events.append(evt)
        return evt

    def load(self, t):
        self.driver.fired.clear()
        self.clock.submit(t, "0")
        if t:
            self.assertTrue(self.driver.fired.wait(2))
        self.tail.begin(self.clock, t)
        fn = self.blocks[7].cb
        fn(None, None)
        self.assertFalse(self.events[-1].recorded)
        fn(None, None)
        self.assertTrue(self.events[-1].recorded)
        return self.events[-1]

    def posted(self):
        with self.tail.cv:
            self.assertTrue(
                self.tail.cv.wait_for(
                    lambda: self.tail.current.source or self.tail.error, timeout=2
                )
            )

    def test_symmetric_and_one_writer(self):
        for f in (0, 0, 1500, 1350, 1650, 0):
            evt = self.load(f)
            evt.ready.set()
            self.posted()
            meta = self.tail.finish()
            self.assertEqual(meta["source"], "marker")
            self.assertEqual(meta["target"], f)
            events = self.clock.drain()
            self.assertEqual([x["target"] for x in events], [f, 0] if f else [])
            if events:
                self.assertLessEqual(meta["decision"], events[-1]["submitted"])
                self.assertLessEqual(events[-1]["submitted"], meta["done"])
        self.assertEqual(self.driver.actions, [1500, 0, 1350, 0, 1650, 0])

    def test_next_window_cannot_inherit_stale_marker(self):
        old = self.load(1500)
        self.assertTrue(old.called.wait(2))
        self.assertEqual(self.tail.finish()["source"], "phase_end")
        self.assertEqual([v["target"] for v in self.clock.drain()], [1500, 0])
        new = self.load(1650)
        old.ready.set()
        self.assertTrue(new.called.wait(2))
        self.assertEqual(self.clock.requested, 1650)
        new.ready.set()
        self.posted()
        self.tail.finish()
        self.assertEqual([v["target"] for v in self.clock.drain()], [1650, 0])
        self.assertEqual(self.driver.actions, [1500, 0, 1650, 0])

    def test_release_before_issue_remains_a_failure(self):
        # Same rejected ordering observed in a zero-duration CPU mock phase.
        with self.clock.cv:
            self.clock.submit(1500, "0")
            self.clock.submit(0, "release")
        with self.assertRaisesRegex(RuntimeError, "missed_required_request"):
            self.clock.drain()
        self.assertTrue(self.clock.failure_file.exists())

    def test_unmarked_phase_fails(self):
        self.tail.begin(self.clock, 0)
        with self.assertRaises(AssertionError):
            self.tail.finish()

    def test_fail_closed(self):
        self.clock.submit(1500, "0")
        self.assertTrue(self.driver.fired.wait(2))
        self.tail.begin(self.clock, 1500)
        self.events[-1].fail = True
        self.blocks[7].cb(None, None)
        self.blocks[7].cb(None, None)
        self.posted()
        with self.assertRaises(RuntimeError):
            self.tail.finish()
        with self.assertRaises(RuntimeError):
            self.tail.close()
        self.tail.error = None
        self.assertEqual([v["target"] for v in self.clock.drain()], [1500, 0])


class Audit(TestCase):
    def setUp(self):
        self.phase = dict(
            i=0,
            depth_visits=60,
            start=0,
            end=200_000_000,
            release=210_000_000,
            target=1500,
            terminal=dict(
                block=7,
                version=VERSION,
                source="marker",
                depth=30,
                target=1500,
                visits=2,
                recorded=100_000_000,
                posted=110_000_000,
                decision=149_000_000,
                done=151_000_000,
            ),
        )
        self.lock = dict(target=1500, end=10_000_000)
        self.exit = dict(
            phase="release",
            target=0,
            submitted=150_000_000,
            start=150_100_000,
            end=173_000_000,
        )
        self.points = [
            (int(i * 1e6), 1500) for i in (0, 10, 35, 60, 85, 110, 135, 170, 195)
        ]

    def check(self, points):
        return dwell(self.phase, self.lock, self.exit, points)

    def test_coverage_including_equality(self):
        self.assertEqual(self.check(self.points)["covered_ns"], 125_000_000)
        self.assertTrue(self.check(self.points[:6])["accepted"])
        self.assertFalse(self.check(self.points[:5])["accepted"])
        self.assertFalse(self.check([(50_000_000, 1500)])["accepted"])
        self.assertEqual(
            self.check([(11_000_000, 1500), (61_000_001, 1500)])["covered_ns"], 0
        )
        p = deepcopy(self.points)
        p[3] = (60_000_000, 1484)
        self.assertEqual(self.check(p)["covered_ns"], 75_000_000)
        p[3] = (60_000_000, 1485)
        self.assertTrue(self.check(p)["accepted"])

    def test_identity_and_depth(self):
        self.assertEqual(list(map(remaining, [30, 42, 60])), [8, 11, 15])
        for key, v in (
            ("depth", 42),
            ("target", 1350),
            ("source", "phase_end"),
            ("block", 15),
            ("done", 149_000_001),
        ):
            p = deepcopy(self.phase)
            p["terminal"][key] = v
            with self.assertRaises(AssertionError):
                marker(p, self.exit)
        with self.assertRaises(AssertionError):
            marker(self.phase, dict(self.exit, submitted=140_000_000))

    def test_active_registration(self):
        p = self.phase
        plan = {"geometry": [30, 12, 128], "chronology": {"terminal": VERSION}}
        tasks = [{"args": {"task_type": "DIT"}}]
        rows = [dict(phases=[p])]
        p["terminal_dwell"] = self.check(self.points)
        self.assertEqual(flags(plan, tasks, rows), [])
        p["terminal_dwell"] = self.check([])
        self.assertEqual(flags(plan, tasks, rows), ["terminal_coverage_lt_half"])
        with self.assertRaises(AssertionError):
            flags({}, tasks, rows)
        with self.assertRaises(AssertionError):
            flags(plan, [{"args": {"task_type": "VAE"}}], rows)

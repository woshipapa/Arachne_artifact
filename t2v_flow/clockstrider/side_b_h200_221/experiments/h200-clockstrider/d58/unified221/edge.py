"""Opt-in release during the existing synchronous gradient copy, never after a new wait."""

from time import monotonic_ns as ns
from unified221 import byte_edge

MODE = "r123-first-d2h-v1"


def enabled(plan):
    binding = plan.get("chronology", {}).get("release_edge")
    if binding is None:
        return False
    assert plan["kind"] == "video"
    if binding["mode"] == byte_edge.MODE:
        byte_edge.verify_trial(plan, binding["trial"])
        assert "direct" in plan
        assert "byte_rule" in binding and plan["world"] == 16
    else:
        assert binding["mode"] == MODE and "byte_rule" not in binding
    if "direct" in plan:
        assert binding.get("restore_lead_ms") == 120.0
        assert binding.get("min_lock_phase_ms") == 500.0
    else:
        assert "restore_lead_ms" not in binding and "min_lock_phase_ms" not in binding
    return True


def trial_timing(plan):
    if enabled(plan) and "direct" in plan:
        return {"restore_lead_ms": 120.0, "min_lock_phase_ms": 500.0}
    return {}


class Boundary:
    """Single-use marker on the last local DiT. Boost visits the same code."""

    def __init__(self, program, clock, i, event):
        assert program.local[-1] == i
        self.program, self.clock, self.i = program, clock, i
        self.record = dict(index=i, expected=program.targets[i], following=0)
        self.event = event

    def backward_enqueued(self):
        assert "enqueued" not in self.record
        self.event.record()
        self.record["enqueued"] = ns()

    def after_copy(self, nbytes):
        assert nbytes > 0 and "enqueued" in self.record and "queried" not in self.record
        check = ns()
        ready = self.event.query()
        self.record.update(check=check, queried=ns(), copied=nbytes, ready=bool(ready))
        if ready:
            before = self.program.lookahead
            self.program.after(self.clock, self.i, None)
            self.record.update(posted=ns(), requested=self.program.lookahead > before)

    def finish(self):
        # Misses use the unchanged completion edge, but never pass the trial.
        if not self.record["ready"]:
            self.program.after(self.clock, self.i, None)
            self.record.update(posted=ns(), requested=False)
        return dict(self.record)


def support(points, set_end, request, start, end, hz):
    """Only adjacent, in-window, post-ack and pre-release target observations count."""
    assert hz > 0 and start < end
    lo = max(start, set_end)
    hi = min(end, request)
    return sum(
        b[0] - a[0]
        for a, b in zip(points, points[1:])
        if lo <= a[0] < b[0] <= hi
        and b[0] - a[0] <= 50_000_000
        and max(abs(hz - a[1]), abs(hz - b[1])) <= 15
    )


def inspect(rank, points):
    faults = []
    phases = rank.get("phases", [])
    for j, p in enumerate(phases):
        mark = p.get("release_edge")
        if mark is None:
            continue
        assert (
            j == len(phases) - 1 and p["i"] == mark["index"] and mark["following"] == 0
        )
        assert p["gradient"] and 0 < mark["copied"] <= p["gradient"]["payload_bytes"]
        if "byte_edge" in mark:
            byte_edge.verify_copy(mark, p["gradient"])
        assert (
            p["start"]
            <= mark["enqueued"]
            <= mark["check"]
            <= mark["queried"]
            <= p["end"]
        )
        if not mark["ready"]:
            faults.append("gradient_event_not_ready")
        else:
            assert mark["queried"] <= mark["posted"] <= p["end"]
        hz = p["target"]
        assert mark["expected"] == hz
        if not hz:
            assert not mark["requested"]
            continue
        cmd = rank["writes"]
        match = [k for k, v in enumerate(cmd) if v["phase"] == f"upshift-{p['i']}"]
        if len(match) != 1 or not match[0] or not mark["requested"]:
            faults.append("terminal_not_advanced")
            continue
        k = match[0]
        frozen, reset = cmd[k - 1], cmd[k]
        assert frozen["target"] == hz and reset["target"] == 0
        assert mark["queried"] <= reset["submitted"] <= mark["posted"] < p["end"]
        observed = support(
            points, frozen["end"], reset["submitted"], p["start"], p["end"], hz
        )
        span = p["end"] - p["start"]
        if observed * 2 < span:
            faults.append("terminal_coverage_lt_half")
        for name, value in dict(
            observed_ns=observed,
            duration_ns=span,
            advanced_ns=p["end"] - reset["submitted"],
            margin_ns=rank["b"] - reset["end"],
        ).items():
            assert mark.setdefault(name, value) == value
    return faults


def verify_park(record):
    """Recompute the separate protection on short waits from measured commands."""
    from math import isclose

    assert record["park"] and record["restore_lead_ms"] == 120.0
    assert record["min_lock_phase_ms"] == 500.0
    restore = record["predicted_wait_ms"] * 0.90 - 120.0
    assert isclose(restore, record["restore_after_ms"], abs_tol=1e-6)
    assert isclose(restore - 30.0, record["effective_park_ms"], abs_tol=1e-6)
    assert record["effective_park_ms"] >= 500.0
    assert record["deadline_ns"] == record["start_ns"] + int(
        record["restore_after_ms"] / 1000 * 1e9
    )

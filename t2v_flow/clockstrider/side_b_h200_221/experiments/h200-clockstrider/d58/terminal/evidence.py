"""Verify release provenance and telemetry without extending any measurement."""

from .dispatch import VERSION, remaining

MAX_SAMPLE_GAP_NS = 50_000_000


def marker(phase, command=None):
    rec = phase["terminal"]
    assert rec["version"] == VERSION and rec["target"] == phase["target"]
    assert rec["block"] == remaining(rec["depth"]) - 1 and rec["visits"] == 2
    assert phase["depth_visits"] == rec["depth"] * 2
    assert (
        phase["start"]
        <= rec["recorded"]
        <= rec["posted"]
        <= phase["end"]
        <= phase["release"]
    )
    assert rec["posted"] <= rec["decision"] <= rec["done"] <= phase["release"]
    assert rec["source"] in ("marker", "phase_end")
    if rec["source"] == "phase_end":
        assert phase["end"] <= rec["decision"]
    if command is not None:
        assert command["target"] == 0 and command["phase"] == "release"
        assert rec["target"] > 0
        assert rec["decision"] <= command["submitted"] <= rec["done"]
        assert command["submitted"] <= command["start"] <= command["end"]
    return rec


def dwell(p, lock, release, samples):
    """Adjacent timestamp support inside the arm and completed-lock interval.

    No credit for a missing end point, single sample, extrapolated edge,
    interval spanning a miss or >50 ms sample gap. This is sampled support,
    not a continuous hardware observation.
    """
    marker(p, release)
    f = p["target"]
    assert lock["target"] == f and f > 0
    assert lock["end"] <= release["start"]
    left = max(lock["end"], p["start"])
    right = min(release["submitted"], p["end"])
    span = p["end"] - p["start"]
    assert span > 0
    obs = [(ts, abs(mhz - f) <= 15) for ts, mhz, *_ in samples if left <= ts <= right]
    assert all(x[0] <= y[0] for x, y in zip(obs, obs[1:]))
    support = sum(
        b - a
        for (a, u), (b, v) in zip(obs, obs[1:])
        if u and v and b - a <= MAX_SAMPLE_GAP_NS
    )
    assert 0 <= support <= max(0, right - left) <= span
    return dict(
        span_ns=span,
        covered_ns=support,
        eligible_ns=max(0, right - left),
        within=sum(hit for ts, hit in obs),
        samples=len(obs),
        accepted=2 * support >= span,
        lead_ns=p["end"] - release["submitted"],
    )


def attach(rank, points, *, verify):
    """Apply to the last local phase only, after meter stop or during replay."""
    from clock_segments import commands

    pairs = commands(rank)
    marked = [p for p in rank["phases"] if "terminal" in p]
    if not marked:
        return
    assert len(marked) == 1 and marked[0] is rank["phases"][-1]
    p = marked[0]
    marker(p)
    if not p["target"]:
        assert p["i"] not in pairs and "terminal_dwell" not in p
        return
    lock, off = pairs[p["i"]]
    result = dwell(p, lock, off, points)
    if verify:
        assert p["terminal_dwell"] == result
    else:
        assert "terminal_dwell" not in p
        p["terminal_dwell"] = result


def flags(plan, tasks, ranks):
    active = "terminal" in plan.get("chronology", {})
    issues = set()
    for row in ranks:
        for j, p in enumerate(row["phases"]):
            expected = (
                active
                and j == len(row["phases"]) - 1
                and tasks[p["i"]]["args"]["task_type"] == "DIT"
            )
            assert expected == ("terminal" in p)
            assert (expected and bool(p["target"])) == ("terminal_dwell" in p)
            if not expected:
                continue
            rec = marker(p)
            assert rec["depth"] == plan["geometry"][0]
            if p["target"]:
                if not p["terminal_dwell"]["accepted"]:
                    issues.add("terminal_coverage_lt_half")
                if rec["source"] != "marker" or p["terminal_dwell"]["lead_ns"] <= 0:
                    issues.add("terminal_release_not_advanced")
    return sorted(issues)

"""Derive uninterrupted, rank-local SM segments from a fixed task order.

Each phase keeps its own readback. A continued target is never counted as a
hardware command. The optimization is enabled only in a versioned order bundle.
"""

from register import CLOCKS

MODE = "local-dit-same-target-v1"
LATEST = "per-rank-delta-latest-v2"


FLEX = "R72-latest-v1"


def flex_latest(plan):
    o = plan.get("chronology", {})
    if "flex_clock" not in o:
        return False
    assert o["flex_clock"] == FLEX and plan["kind"] == "flex" and plan.get("canonical")
    assert o["shape_init"]["protocol"] == "R72" and "clock_mode" not in o
    return True


def single_slot(plan):
    return flex_latest(plan) or latest(plan)


def flex_checks(rows):
    """One set and one mandatory gradient release per nonzero rank."""
    for r in rows:
        (p,) = r["phases"]
        assert p.get("held_from") is None
        if not p["target"]:
            assert not r["writes"]
            continue
        assert len(r["writes"]) == 2
        call, release = r["writes"]
        assert call["phase"] == str(p["i"]) and call["target"] == p["target"]
        assert release["phase"] == "gradient" and release["target"] == 0
        assert (
            p["start"]
            <= call["submitted"]
            <= p["end"]
            <= release["submitted"]
            <= r["b"]
        )
        assert not any("superseded_reset" in w for w in r["writes"])
    return dict(superseded_resets=0, slot_wait_ms=0.0)


def latest(plan):
    return enabled(plan) and plan["chronology"]["clock_mode"] == LATEST


def registration(mode):
    return {MODE: "CONTIGUOUS-1.md", LATEST: "CONTIGUOUS-2.md"}[mode]


def enabled(plan):
    mode = plan.get("chronology", {}).get("clock_mode")
    if mode is None:
        return False
    assert mode in (MODE, LATEST) and plan["kind"] == "video" and plan.get("canonical")
    return True


def continuations(tasks, targets):
    """Return successor -> predecessor, equal on every member of the gang."""
    assert len(tasks) == len(targets)
    links = {}
    last = {}
    for i, t in enumerate(tasks):
        team = t["gpus"]
        assert team == sorted(set(team)) and team
        assert all(0 <= j < i for j in t["parents"])
        f = targets[i]
        assert type(f) is int and f in CLOCKS
        previous = {last.get(r) for r in team}
        last.update({r: i for r in team})
        if (
            not f
            or t["args"]["task_type"] != "DIT"
            or len(previous) != 1
            or None in previous
        ):
            continue
        prior = previous.pop()
        p = tasks[prior]
        if p["args"]["task_type"] != "DIT" or targets[prior] != f or p["gpus"] != team:
            continue
        if team[0] // 8 != team[-1] // 8:
            continue
        if prior not in t["parents"]:
            continue
        # Every dependency of the successor must be complete on these same
        # ranks before the predecessor finishes. No disjoint producer, cross-
        # site shard, or new resource edge can extend the lock.
        if any(
            j > prior or not set(tasks[j]["gpus"]) <= set(team) for j in t["parents"]
        ):
            continue
        source = t["args"]["data_source_task"]
        if not any(
            tasks[j]["name"] == source and tasks[j]["args"]["task_type"] == "VAE"
            for j in t["parents"]
        ):
            continue
        links[i] = prior
    assert len(links) == len(set(links.values()))
    return links


def segments(phases):
    """Validate markers and group phases for local command replay."""
    batches = []
    prev = None
    for p in phases:
        held = p.get("held_from")
        if held is not None:
            assert (
                prev is not None
                and prev["i"] == held
                and prev["target"] == p["target"] > 0
            )
            assert prev["end"] <= p["start"] and batches[-1][-1] is prev
            batches[-1].append(p)
        elif p["target"]:
            batches.append([p])
        prev = p
    return batches


def local_links(tasks, targets, rank):
    """Use the actual final vector after warm and online admission."""
    assert len(tasks) == len(targets)
    last = None
    links = {}
    for i, t in enumerate(tasks):
        f = targets[i]
        assert type(f) is int and f in CLOCKS
        if rank in t["gpus"]:
            if f and last is not None and targets[last] == f:
                links[i] = last
            last = i
    return links


def transitions(rank):
    """Iterate start/exit calls for each segment.

    An undispatched release may be replaced by the next real set. No such
    replacement is allowed across a zero target, a window end or a duplicate.
    """
    groups = segments(rank["phases"])
    writes = rank["writes"]
    ids = [p["i"] for p in rank["phases"]]
    assert len(ids) == len(set(ids))
    cursor = 0
    direct = False
    for j, g in enumerate(groups):
        assert cursor + 1 < len(writes)
        call, exit_call = writes[cursor : cursor + 2]
        assert call["phase"] == str(g[0]["i"])
        assert call["target"] == g[0]["target"] > 0
        assert ("superseded_reset" in call) == direct
        # Some older decoder timelines start before the set is submitted.
        assert call["submitted"] <= g[0]["end"]
        direct = exit_call["target"] != 0
        if direct:
            assert j + 1 < len(groups) and "superseded_reset" in exit_call
            nxt = groups[j + 1][0]
            assert ids.index(nxt["i"]) == 1 + ids.index(g[-1]["i"])
            assert exit_call["target"] != call["target"]
            reset = exit_call["superseded_reset"]
            assert reset["phase"] == "release" and reset["target"] == 0
            assert g[-1]["end"] <= reset["submitted"] <= reset["replaced"]
            assert reset["replaced"] == exit_call["submitted"] <= nxt["start"]
            assert reset["queue_ns"] == reset["replaced"] - reset["submitted"]
            cursor += 1
        else:
            assert "superseded_reset" not in exit_call
            if "terminal" in g[-1]:
                from terminal.evidence import marker

                assert g[-1] is rank["phases"][-1]
                marker(g[-1], exit_call)
            else:
                assert exit_call["submitted"] >= g[-1]["end"]
            cursor += 2
        yield g, call, exit_call
    assert cursor == len(writes) and not direct


def physical(rank):
    """Emit each completed hardware call exactly once, in submission order."""
    for g, call, exit_call in transitions(rank):
        yield call, g, g[0]
        if not exit_call["target"]:
            yield exit_call, g, g[-1]


def commands(rank):
    pair = {}
    for g, call, exit_call in transitions(rank):
        assert call["submitted"] <= g[0]["start"]
        if not exit_call["target"]:
            assert exit_call["phase"] == "release"
        for p in g:
            assert p["i"] not in pair
            pair[p["i"]] = (call, exit_call)
    return pair


def check(tasks, targets, ranks, per_rank=False):
    common = {} if per_rank else continuations(tasks, targets)
    held = hits = expected = 0
    dropped = []
    for r in ranks:
        q = r["rank"]
        assert [p["i"] for p in r["phases"]] == [
            i for i, t in enumerate(tasks) if q in t["gpus"]
        ]
        links = local_links(tasks, targets, q) if per_rank else common
        expected += sum(q in tasks[i]["gpus"] for i in links)
        calls = commands(r)
        dropped.extend(
            w["superseded_reset"]["queue_ns"]
            for w in r["writes"]
            if "superseded_reset" in w
        )
        for p in r["phases"]:
            i = p["i"]
            assert p["target"] == targets[i]
            assert p["held_from"] == links.get(i)
            if i in links:
                assert calls[i] is not None and calls[i] == calls[links[i]]
                held += 1
                hits += int(p["observed"] > 0)
    assert held == expected
    out = dict(held_phases=held, held_hits=hits)
    if per_rank:
        out.update(
            superseded_resets=len(dropped), slot_wait_ms=max(dropped, default=0) / 1e6
        )
    else:
        assert not dropped
    return out

"""Derive uninterrupted, rank-local SM segments from a fixed task order.

Each phase keeps its own readback. A continued target is never counted as a
hardware command. The optimization is enabled only in a versioned order bundle.
"""

from register import CLOCKS

MODE = "local-dit-same-target-v1"


def enabled(plan):
    mode = plan.get("chronology", {}).get("clock_mode")
    if mode is None:
        return False
    assert mode == MODE and plan["kind"] == "video" and plan.get("canonical")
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


def commands(rank):
    """Associate actual submissions with their first and last local phases."""
    groups = segments(rank["phases"])
    writes = rank["writes"]
    assert len(groups) * 2 == len(writes)
    pair = {}
    for j, g in enumerate(groups):
        call, reset = writes[2 * j : 2 * j + 2]
        assert call["phase"] == str(g[0]["i"]) and call["target"] == g[0]["target"] > 0
        assert reset["phase"] == "release" and reset["target"] == 0
        assert call["submitted"] <= g[0]["start"] and reset["submitted"] >= g[-1]["end"]
        for p in g:
            assert p["i"] not in pair
            pair[p["i"]] = (call, reset)
    return pair


def check(tasks, targets, ranks):
    links = continuations(tasks, targets)
    held = hits = 0
    for r in ranks:
        q = r["rank"]
        assert [p["i"] for p in r["phases"]] == [
            i for i, t in enumerate(tasks) if q in t["gpus"]
        ]
        calls = commands(r)
        for p in r["phases"]:
            i = p["i"]
            assert p["target"] == targets[i]
            assert p["held_from"] == links.get(i)
            if i in links:
                assert calls[i] is not None and calls[i] == calls[links[i]]
                held += 1
                hits += int(p["observed"] > 0)
    assert held == sum(len(tasks[j]["gpus"]) for j in links)
    return dict(held_phases=held, held_hits=hits)

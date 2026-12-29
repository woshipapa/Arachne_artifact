from copy import deepcopy
from collections import Counter
import itertools
import pytest
from video_replay import Edges, fence_routes


def pair(src, dst, *, data=False):
    return [
        dict(name="source", gpus=src, parents=[], args={}),
        dict(
            name="sink",
            gpus=dst,
            parents=[0],
            args={"data_source_task": "source"} if data else {},
        ),
    ]


def test_every_nonempty_pair_of_rank_sets():
    groups = [
        list(r)
        for width in range(1, 6)
        for r in itertools.combinations(range(5), width)
    ]
    for x, y in itertools.product(groups, repeat=2):
        tasks = pair(x, y)
        original = deepcopy(tasks)
        ranked = set(x) & set(y)
        sends = [min(ranked)] if ranked else x
        assert sorted(fence_routes(tasks)) == sorted(
            (0, 1, a, b, 4032) for a in sends for b in y if b not in x
        )
        assert not fence_routes(pair(x, y, data=True))
        assert tasks == original


def test_disjoint_control_and_data_dependency():
    tasks = pair([2, 5], [8, 9])
    tasks += [
        dict(
            name="consumer",
            gpus=[1, 2, 4],
            parents=[0, 1],
            args={"data_source_task": "sink"},
        )
    ]
    assert Counter(fence_routes(tasks)) == Counter(
        [
            (0, 1, 2, 8, 4032),
            (0, 1, 2, 9, 4032),
            (0, 1, 5, 8, 4032),
            (0, 1, 5, 9, 4032),
            (0, 2, 2, 1, 4064),
            (0, 2, 2, 4, 4064),
        ]
    )


@pytest.mark.parametrize("parents", [[1], [-1], [0, 0], [2]])
def test_cycles_or_duplicate_parents_rejected(parents):
    data = pair([5], [6])
    data[-1]["parents"] = parents
    with pytest.raises(AssertionError):
        fence_routes(data)


@pytest.mark.parametrize("group", [[], [0, 0]])
def test_malformed_ranks_rejected(group):
    with pytest.raises(AssertionError):
        fence_routes(pair(group, [2]))


def test_wait_for_all_and_drain(monkeypatch):
    import video_replay as runner

    log = []

    class Token:
        def __init__(self, label):
            self.label = label

        def wait(self):
            log.append(self.label)

    def receive(buf, src, tag):
        buf.fill_(1)
        return Token(("rx", src, tag))

    def send(buf, dst, tag):
        assert buf.numel() == 1 and buf.item() == 1
        return Token(("tx", dst, tag))

    monkeypatch.setattr(runner.dist, "irecv", receive)
    monkeypatch.setattr(runner.dist, "isend", send)
    tasks = pair([1, 2, 3], [8, 9])
    incoming = Edges(tasks, 9)
    incoming.wait(1)
    assert log == [("rx", k, 4032) for k in (1, 2, 3)]
    log.clear()
    outgoing = Edges(tasks, 3)
    outgoing.release(0)
    assert not log
    outgoing.drain()
    assert sorted(log) == [("tx", k, 4032) for k in (8, 9)]


@pytest.mark.parametrize(
    "field", ["arms", "input", "gpus", "targets", "rule", "protocol"]
)
def test_new_execution_must_retain_all_tasks_and_thresholds(field):
    from unified221.edge_trial import (
        INITIAL_SITE_TRIAL,
        SITE_TRIAL,
        require_same_experiment,
    )

    old = dict(
        arms=["Base", "L1"],
        input=[5],
        gpus=[1, 2],
        targets=[0, 1200],
        chronology=dict(
            release_edge=dict(trial=INITIAL_SITE_TRIAL, protocol="a" * 64, rule="third")
        ),
    )
    fixed = deepcopy(old)
    edge = fixed["chronology"]["release_edge"]
    edge.update(trial=SITE_TRIAL, protocol="b" * 64)
    require_same_experiment(old, fixed)
    assert edge["trial"] == SITE_TRIAL
    if field in ("rule", "protocol"):
        edge[field] = "a" * 64
    else:
        fixed[field].pop()
    with pytest.raises(AssertionError):
        require_same_experiment(old, fixed)

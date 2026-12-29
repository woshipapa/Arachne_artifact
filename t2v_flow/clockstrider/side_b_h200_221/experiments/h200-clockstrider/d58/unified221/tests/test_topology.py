from types import SimpleNamespace

import pytest

from unified221.topology import candidate_splits, local_options, physical


def test_all_available_counts():
    n = 0
    for left in range(9):
        for right in range(9):
            for k in range(1, 17):
                pairs = candidate_splits(k, {0: range(left), 1: range(8, 8 + right)})
                assert all(
                    0 < min(p.values()) <= max(p.values()) <= 8 and sum(p.values()) == k
                    for p in pairs
                )
                assert {(p.get(0, 0), p.get(1, 0)) for p in pairs} == {
                    (a, b)
                    for a in range(left + 1)
                    for b in range(right + 1)
                    if a + b == k
                }
                n += 1
    assert n == 1296


def test_reset_on_exception():
    s = SimpleNamespace(_generate_split_plans=object())
    original = s._generate_split_plans
    with pytest.raises(ValueError):
        with local_options(s) as counts:
            assert {0: 4} in s._generate_split_plans(4, {0: list(range(8))})
            assert counts["4+0"] == 1
            s._generate_split_plans(4, {2: [0, 1]})
    assert original is s._generate_split_plans


def test_permutation():
    tasks = [
        dict(name="v", gpus=[0, 1, 8, 9], args=dict(sp=4)),
        dict(name="d", gpus=[4, 5, 12, 13], dependencies=["v"]),
    ]
    moved = physical(tasks, 16)
    assert moved[0]["gpus"] == [0, 1, 4, 5]
    assert moved[1]["gpus"] == [8, 9, 12, 13]
    assert tasks[0]["gpus"] == [0, 1, 8, 9]
    assert physical(moved, 16) == tasks

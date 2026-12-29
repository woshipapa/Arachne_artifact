"""Check the link contract at planning time and again in the actual runtime reader."""

from copy import deepcopy

import pytest
from video_link import check
from unified221.plans import describe_video, uniform_video
from unified221.preflight import check_video_wire


def fixture():
    groups = [list(range(i, i + 4)) for i in range(0, 16, 4)]
    shapes = [[1, f, 352, 656] for f in (13, 33, 65, 129)]
    tasks = uniform_video(dict(shapes=shapes), groups)
    table = {
        (tuple(s), op, 4): dict(uniform_only=True, phys={"ms": 1})
        for s in shapes
        for op in ("VAE", "DIT")
    }
    spec = dict(model="cogvideox_5b", world=16, res="360p")
    plan = dict(model=spec["model"], world=16, domain="360p", scheme="megatron")
    return tasks, table, spec, plan


def test_exact_zero_for_fixed_groups_only():
    tasks, table, spec, plan = fixture()
    saved = deepcopy(tasks)
    fixed = describe_video(tasks, spec, table, uniform=True)
    assert saved == tasks
    for t in fixed:
        check_video_wire(plan, t)
        if t["args"]["task_type"] == "DIT":
            ranks = {i: dict(wire=None) for i in t["gpus"]}
            assert check(plan, t, ranks) == 0
            assert t["remote_bytes_per_direction"] == 0
            for wrong in (False, 0.0, 1):
                with pytest.raises(AssertionError):
                    check_video_wire(plan, dict(t, remote_bytes_per_direction=wrong))
            with pytest.raises(AssertionError):
                check_video_wire(dict(plan, scheme="five"), t)
            del t["remote_bytes_per_direction"]
            with pytest.raises(KeyError):
                check_video_wire(plan, t)
            with pytest.raises(KeyError):
                check(plan, t, ranks)
    with pytest.raises(AssertionError):
        describe_video(tasks, spec, table)


@pytest.mark.parametrize("gang", ([0, 1, 2, 8], [8, 9, 10, 11]))
def test_control_cannot_move_to_different_or_mixed_group(gang):
    tasks, table, spec, plan = fixture()
    tasks[1]["gpus"] = gang
    with pytest.raises(AssertionError):
        describe_video(tasks, spec, table, uniform=True)
    with pytest.raises(AssertionError):
        check_video_wire(plan, dict(tasks[1], remote_bytes_per_direction=0))


def test_cross_host_requires_priced_split_and_positive_bytes():
    tasks, _, spec, plan = fixture()
    t = tasks[1]
    t["gpus"] = [0, 8]
    t["args"]["sp"] = 2
    key = (tuple(t["shape"]), "DIT", 2)
    prices = {key: dict(phys={"ms": 2})}
    with pytest.raises(AssertionError):
        describe_video([t], spec, prices)
    prices[key]["physical"] = {1: {"ms": 20}}
    (a,) = describe_video([t], spec, prices)
    assert a["phys"]["ms"] == 20 and a["remote_bytes_per_direction"] > 0
    check_video_wire(dict(plan, scheme="five"), a)
    with pytest.raises(AssertionError):
        check_video_wire(
            dict(plan, scheme="five"), dict(a, remote_bytes_per_direction=0)
        )

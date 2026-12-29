"""The two-site correction is independent of GPU access and frequency choices."""

from copy import deepcopy
import math
from types import SimpleNamespace

import pytest

from unified221.fabric124 import (
    colocate,
    ga_time,
    positive,
    require_reference,
    tcp,
    wide_cost,
)
from unified221.topology import counted, joint_placement, physical


def tasks(vae, dit):
    return [
        dict(
            name="v", gpus=vae, args=dict(sp=len(vae), task_type="VAE"), dependencies=[]
        ),
        dict(
            name="d",
            gpus=dit,
            args=dict(sp=len(dit), task_type="DIT", data_source_task="v"),
            dependencies=["v"],
        ),
    ]


def test_pinned():
    require_reference()


def test_symmetric_option_order_and_accounting():
    s = SimpleNamespace(_generate_split_plans=tcp.fair_priority1_split_plans)
    for _ in range(2):
        with counted(s) as log:
            assert s._generate_split_plans(3, {0: [0, 1, 2], 1: [8, 9, 10]}) == [
                {0: 3},
                {0: 2, 1: 1},
                {0: 1, 1: 2},
                {1: 3},
            ]
        assert dict(log) == {"3+0": 1, "2+1": 1, "1+2": 1, "0+3": 1, "calls": 1}
        assert s._generate_split_plans is tcp.fair_priority1_split_plans


def test_session_after_failure():
    class T:
        def __init__(self, params_file, machine_size, enable_topology):
            self.fit_params = {}

    def stock(k, groups):
        return []

    init = T.__init__
    s = SimpleNamespace(TopologyModel=T, _generate_split_plans=stock)
    fp = {"2": {"A": 90.619538, "B": 0.5}}
    fit = dict(default_params=fp["2"], fit_params=fp)
    with pytest.raises(RuntimeError):
        with tcp.calibrated_topology_session(s, fit), counted(s):
            a, b = T("x"), T("y")
            assert a.fit_params == b.fit_params == {2: fp["2"]}
            a.fit_params[2]["A"] = 0
            assert b.fit_params[2]["A"] == fp["2"]["A"] > 0
            raise RuntimeError("case aborted")
    assert s._generate_split_plans is stock and s.TopologyModel.__init__ is init


def test_original_ranks_and_site_locality():
    raw = tasks([0, 1], [4, 5, 6])
    saved = deepcopy(raw)
    assert physical(raw, 16)[1]["gpus"] == [8, 9, 10]  # historical path only
    assert joint_placement(raw, 16) == saved == raw
    assert joint_placement(raw, 8) == saved
    raw = tasks([0, 1], [14, 9, 12])
    saved = deepcopy(raw)
    result = joint_placement(raw, 16)
    assert raw == saved and result[0]["gpus"] == [9, 12]
    assert result[1] == raw[1]
    result[1]["gpus"].clear()
    assert saved == raw


def test_no_legacy_permutation_on_either_site(monkeypatch):
    from unified221 import topology

    monkeypatch.setattr(
        topology, "physical", lambda *args: pytest.fail("unexpected permutation")
    )
    for site in (0, 8):
        for w in range(1, 9):
            gpus = list(range(site, site + w))
            raw = tasks(gpus[:1], gpus)
            assert joint_placement(raw, 16) == raw


@pytest.mark.parametrize(
    "v,d", [([0, 1, 2], [8, 9]), ([0, 8], [9, 10]), ([1], [0, 8]), ([4], [5, 6])]
)
def test_no_relocation(v, d):
    raw = tasks(v, d)
    assert colocate(raw) == raw


def test_multiple_consumers():
    raw = tasks([0], [8, 9])
    raw.append(dict(raw[-1], name="d2"))
    assert colocate(raw) == raw


@pytest.mark.parametrize("ms,comm", [(568.0, 178.0), (178.0, 568.0), (200, 200)])
def test_inclusive_network_once(ms, comm):
    p = dict(A=48.0, B=0.5)
    cost = wide_cost(ms, comm, p)
    assert cost["communication_ms"] == comm
    assert cost["residual_ms"] == max(ms - comm, 0)
    assert cost["job_ms"] * (1 + 48 * math.exp(-0.5)) == pytest.approx(max(ms, comm))


@pytest.mark.parametrize("x", [True, None, -1, 0, math.nan, math.inf])
def test_reject_invalid(x):
    with pytest.raises(ValueError):
        positive(x)


@pytest.mark.parametrize("op,sp", [("VAE", 12), ("VAE", 1), ("DIT", 1), ("DIT", 6)])
def test_keep_native_predictor_units(op, sp):
    for field in ("native", "boost"):
        assert ga_time({}, [1, 13, 352, 656], op, sp, {field: 12.4}, field) == (
            12.4,
            None,
        )

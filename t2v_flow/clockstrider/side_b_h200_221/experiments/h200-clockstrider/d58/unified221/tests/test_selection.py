from copy import deepcopy

import pytest

from unified221.physics import combine, predict, profile, slope
from unified221.decision import static_path, pair, net_saving
from unified221.plans import uniform_video, control
from unified221.registry import DEVICE


def price(ms=2000, comm=800, reserve=0.02, sp=1):
    curve = {f: [dict(alpha=0.25, gamma=1.7)] for f in DEVICE.rungs if f}
    return profile(ms, ms * 0.64 * sp, sp, comm, 1780, reserve, curve)


def video(t, rank):
    return dict(
        name=f"x{rank}",
        gpus=[rank],
        args=dict(task_type="VAE", target_sm_mhz=0),
        shape=[1, 33, 720, 1280],
        slot=rank,
        phys=price(t, t / 2),
    )


def test_physics():
    high = dict(ms=1000, sm_mhz=1650, energy_j=600, comm_ms=900)
    low = dict(ms=1010, sm_mhz=1500, energy_j=530)
    z = slope(high, low)
    assert z["sigma"] == pytest.approx(0.1)
    p = profile(1000, 600, 1, 900, 1650, 0, {1500: [z], 1650: [z]})
    assert [x["mhz"] for x in p["curve"]] == [1500]
    assert predict(p, 1500) == pytest.approx((1010, 531.5))
    assert slope(high, high) is None
    combined = combine([p, p])
    assert predict(combined, 1500) == pytest.approx((2020, 1061.5))
    assert predict(combined, 0) == (2000, 1200)
    assert not combine([p, dict(p, curve=[])])["curve"]


def test_no_lock_before_settle():
    tasks = [video(300, 0), video(1000, 1)]
    assert static_path(tasks, 8, 80)["targets"] == [0, 0]


@pytest.mark.parametrize("kind", ["video"])
def test_energy_and_critical_guard(kind):
    tasks = [video(800 if j else 2200, j) for j in range(8)]
    if kind == "flex":
        for i, x in enumerate(tasks):
            x.update(slots=[i])
            x["args"]["task_type"] = "decoder"
    original = deepcopy(tasks)
    p = static_path(tasks, 8, 80)
    assert tasks == original
    assert p["targets"][0] == 0 and all(p["targets"][1:])
    assert p["joint"]["E_j"] < p["boost"]["E_j"]
    assert p["guard"]["T_ms"] == p["boost"]["T_ms"]
    assert not any(static_path(tasks, 8, 80, warmup=True)["targets"])
    assert not any(static_path(tasks, 8, 80, balanced=True)["targets"])
    assert net_saving(price(), 1500, 8, 1e5) < 0
    tasks[1]["phys"]["reserve"] = 10.0
    assert not static_path(tasks, 8, 80)["targets"][1]


def test_l2_only_overlay():
    tasks = [video(1000, 0), video(2300, 1)]
    out = [pair(dict(index=i, warmup=i < 10), tasks, [], 8, 80) for i in range(60)]
    assert control(out)["l2_only_locks"] == control(out)["joint_locks"] == 50
    assert out[10]["base"]["tasks"][0]["args"]["target_sm_mhz"] == 0
    assert out[10]["base"]["tasks"][0]["args"]["l2_sm_mhz"] > 0
    assert "joint_sm_mhz" not in out[10]["base"]["tasks"][0]["args"]
    assert "l2_sm_mhz" not in out[10]["l1"]["tasks"][0]["args"]


def test_layout():
    groups = [list(range(i, i + 2)) for i in range(0, 8, 2)]
    tasks = uniform_video(dict(shapes=[[1, 33, 720, 1280]] * 4), groups)
    for a, b in zip(tasks[::2], tasks[1::2], strict=True):
        assert a["gpus"] == b["gpus"]
        assert a["name"] == b["args"]["data_source_task"]
        assert "_VAE" in a["name"] and b["dependencies"] == [a["name"]]

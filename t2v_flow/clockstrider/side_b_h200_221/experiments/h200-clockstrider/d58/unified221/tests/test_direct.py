"""The direct sparse supplement cannot borrow a held point or change Base."""

import copy
import pytest
from register import CLOCKS, VIDEO, FRAMES, FITLEN
from unified221.calibration import DIRECT, LANGUAGE, extend, flex_clocks
from unified221.physics import profile
from unified221.video_fit import VideoPhysics


def original():
    res = "360p"
    _, withheld, f = FRAMES[res]
    cases = []
    for op, low in [("DIT", 1350), ("VAE", 1650)]:
        for sp, frames, target, split in [
            (1, f, 0, "fit"),
            (2, f, 0, "fit"),
            (2, f, low, "fit"),
            (2, withheld[0], 0, "held"),
        ]:
            cases.append(
                dict(
                    op=op,
                    shape=[1, frames, 352, 656],
                    sp=sp,
                    target=target,
                    split=split,
                )
            )
    return dict(
        kind="video-pilot",
        clocks=list(CLOCKS),
        menu=[[1, 1], [2, 1]],
        res=res,
        roles=dict(locked_low_dit=1350, locked_low_vae=1650),
        grid=sorted(cases, key=lambda x: x["split"]),
    )


def test_direct_immutable_and_order():
    source = original()
    prior = copy.deepcopy(source)
    revised = extend(source, "a" * 64, "b" * 64)
    assert source == prior
    assert [r for r in revised["grid"] if r["target"] not in DIRECT] == prior["grid"]
    assert [r["target"] for r in revised["grid"] if r["target"] in DIRECT] == list(
        DIRECT
    ) * 2
    assert all(r["target"] == 0 for r in revised["grid"] if r["split"] == "held")
    with pytest.raises(AssertionError):
        extend(revised, "a" * 64, "b" * 64)


def test_reject_unpaired_training_center():
    p = original()
    next(row for row in p["grid"] if row["target"])["sp"] = 3
    with pytest.raises(AssertionError):
        extend(p, "a" * 64, "b" * 64)


def test_flex_no_implicit_extra_rungs():
    s = dict(kind="flexpilot", clocks=list(CLOCKS), fit=FITLEN, held=[512, 8192, 65536])
    x = extend(s, "a" * 64, "b" * 64)
    assert flex_clocks(s) == CLOCKS and flex_clocks(x) == LANGUAGE
    assert x["fit"] == s["fit"] and x["held"] == s["held"]
    for extra in (1200, 750, 0):
        with pytest.raises(AssertionError):
            flex_clocks(dict(x, clocks=x["clocks"] + [extra]))
    with pytest.raises(AssertionError):
        flex_clocks(dict(s, clocks=x["clocks"]))


def synthetic(spec):
    rows = {}
    for op, w in (("DIT", 1350), ("VAE", 1650)):
        for sp in (1, 2):
            for frames in FRAMES[spec["res"]][0][:2]:
                k = next(iter(VIDEO)), spec["res"], 352, 656, op, 1, frames, sp, 0
                rows[k] = dict(sm_mhz=1905, ms=100, energy_j=50, comm_ms=0, a2a_ms=0)
        for hz, ms, e in ((w, 111, 48), (1050, 130, 31), (900, 165, 30)):
            rows[k[:-1] + (hz,)] = dict(
                sm_mhz=hz, ms=ms, energy_j=e, comm_ms=0, a2a_ms=0
            )
    return rows


class Service:
    audit = {}

    def __call__(self, key):
        return 100, 50

    local = __call__


def test_measured_deep_pairs_only(monkeypatch):
    import unified221.video_fit as vf

    monkeypatch.setattr(vf, "fit_service", lambda *args: Service())
    spec = extend(original(), "a" * 64, "b" * 64)
    rows = synthetic(spec)
    m = VideoPhysics(spec, rows)
    assert len(m.boost) == 8
    for op in ("DIT", "VAE"):
        assert set(m.audit[op]["direct"]) == {
            *DIRECT,
            spec["roles"]["locked_low_" + op.lower()],
        }
        curves = profile(100, 50, 2, 0, 1905, 0, m.slopes[op])["curve"]
        p = {r["mhz"]: r for r in curves}
        for hz, ms, e in [(1050, 130, 31), (900, 165, 30)]:
            assert p[hz]["stretch"] == pytest.approx(ms / 100)
            assert 2 * p[hz]["power_w"] * ms / 1000 == pytest.approx(e)
    key = next(k for k in rows if k[-1] == 900)
    rows[key]["sm_mhz"] = 1905
    m = VideoPhysics(spec, rows)
    assert m.slopes[key[4]][900] == [None]
    assert 900 not in {p["mhz"] for p in m.point(key[:-1] + (0,))["curve"]}
    del rows[key]
    with pytest.raises(AssertionError):
        VideoPhysics(spec, rows)


def test_clock_order_deep_transitions():
    from unified221.clock import MeteredClock

    class Probe:
        def __init__(self):
            self.calls = []

        def nvmlDeviceSetGpuLockedClocks(self, handle, a, b):
            assert a == b and handle == 2
            self.calls.append(a)

        def nvmlDeviceResetGpuLockedClocks(self, handle):
            assert handle == 2
            self.calls.append(0)

    nv = Probe()
    clock = MeteredClock(2, nv)
    try:
        for f in [0, 1350, 1050, 900, 900, 0]:
            clock.submit(f, "pilot")
        assert [r["target"] for r in clock.drain()] == nv.calls == [1350, 1050, 900, 0]
    finally:
        clock.close()

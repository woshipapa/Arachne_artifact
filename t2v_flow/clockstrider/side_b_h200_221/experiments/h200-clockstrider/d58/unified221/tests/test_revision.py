import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from unified221.clockstrider_unified_r123 import get_unified_device
from unified221.megatron_uniform_l2_portable_r123 import choose_uniform_l2_rungs
from unified221.revision import DEEP, uniform_floor, check_application, oracle_path
from unified221.registry import DEVICE, LOCK
from unified221.vae120 import VAERegime
from register import filehash


@pytest.mark.parametrize("family", ["h200", "h200_n16"])
@pytest.mark.parametrize("sm", [895, 900, 1049, 1350, 1650, 1980])
def test_uniform_deep_and_droop(family, sm):
    assert get_unified_device(family).rungs == (0, 1650, 1500, 1350, 1200, 1050, 900)
    loads = [10000, 9990, 8400, 8300, 7400, 6600, 5000, 4400, 2100]
    tasks = [
        dict(gpus=[i], phys=dict(ms=t / 2, delivered=sm))
        for _ in range(2)
        for i, t in enumerate(loads)
    ]
    for balanced in (False, True):
        reference = choose_uniform_l2_rungs(
            loads, family, sm_eff_mhz_boost=sm, is_balanced=balanced
        )
        checked = uniform_floor(tasks, balanced)
        assert reference == list(checked.values())
        assert reference[:3] == [0] * 3
        assert all(f < sm for f in reference)
        if balanced:
            assert not any(reference)
        elif sm == 1980:
            assert 1050 in reference and reference[-1] == 900


def plan():
    tasks = [
        dict(
            gpus=[i],
            phys=dict(ms=t, delivered=1980, curve=[dict(mhz=900), dict(mhz=1050)]),
            uniform_cap=f,
        )
        for i, (t, f) in enumerate(((10000, 0), (5000, 1050)))
    ]
    lock = {k: ("8cb73cf7ba8a50b014d4f24730c20a8792579936b99249adc3d23d2fd76c7b81" if k == "flexsp_comm_barrier_r123.py" else filehash(Path(__file__).parents[1] / k)) for k in LOCK}
    rev = dict(
        pin=DEEP,
        lock=lock,
        uniform=dict(margin=1.12, alpha=0.80),
        vae="VAERegimeModelR120",
    )
    path = dict(tasks=tasks, targets=[0, 1050])
    return dict(
        kind="video",
        scheme="megatron",
        clocks=DEVICE.rungs,
        pins=DEEP,
        chronology=dict(revision=rev),
        domain="360p",
        provenance=dict(pilot="trial"),
        records=[dict(base=path, l1=copy.deepcopy(path))],
    )


def test_revision_rejects_unsupported_or_too_deep():
    check_application(plan())
    assert oracle_path(Path("."), plan()) == Path("unified-oracle-2/trial.json")
    for action in ("bound", "lock", "profile", "critical", "sentinel", "cap", "settle"):
        p = plan()
        row = p["records"][0]["l1"]
        if action == "bound":
            row["targets"][1] = 900
        elif action == "lock":
            p["chronology"]["revision"]["lock"].clear()
        elif action == "profile":
            p.update(kind="flex", clocks=[0, 1650, 1500, 1350])
        elif action == "critical":
            row["targets"][0] = 1050
        elif action == "sentinel":
            p["pins"] = "invalid"
        elif action == "cap":
            row["tasks"][1]["uniform_cap"] = 900
        elif action == "settle":
            p["scheme"] = "five"
            row["tasks"][1]["phys"]["ms"] = 499.0
        with pytest.raises(AssertionError):
            check_application(p)


def test_r120_two_independent_fits_and_raw_power(monkeypatch):
    import unified221.vae120 as mod

    class Base:
        points = []

        def __init__(self, rows):
            self.seen = set(rows)

        def __call__(self, k):
            return 80.0, 65.0

    monkeypatch.setattr(
        mod,
        "reference",
        lambda: SimpleNamespace(vae_work=lambda k: float(k[5] * k[6]), Encoder=Base),
    )

    def key(batch, frames, sp=1, hz=0):
        return ("sample", "720p", 720, 1280, "VAE", batch, frames, sp, hz)

    tr = {
        key(b, f, 2): dict(
            ms=3 + 0.2 * b * f + 1.5 * f, energy_j=(8 + 0.11 * b * f) * 2
        )
        for b in [1, 2, 4]
        for f in [13, 37, 65]
    }
    # Break the exact-fit tie in the two energy regressions. A strict LOO
    # comparison on two machine-zero residuals depends on the BLAS backend.
    tr[key(2, 37, 2)]["energy_j"] += 2
    raw = copy.deepcopy(tr)
    model = VAERegime(tr, [81])
    assert model.audit["ms"]["use_batch"]
    assert not model.audit["joules_per_rank"]["use_batch"]
    assert model(key(2, 43, 2))[0] == pytest.approx(3 + 0.4 * 43 + 1.5 * 43)
    assert model(key(5, 43, 2)) == (80, 112)
    assert raw == tr
    assert model.base.seen == set(tr)
    for bad in (key(2, 81), key(1, 50, 1, 1350), key(0, 33)):
        with pytest.raises(ValueError):
            VAERegime({**tr, bad: dict(ms=70, energy_j=30)}, [81])

"""Independent identities for the original and deep-rung R123 application plans."""

from pathlib import Path

from unified221 import PIN

DEEP = "9ddf7890b7116b1035503bb48a3bbc4eeed31b16"
OBSERVED = ("c123c1080", "c123h720")
REG = "UNIFIED-2.md"
PLANS = "unified-plans-2"
SCORE = "unified-oracle-2"


PLANS124 = "unified-plans-124"
SCORE124 = "unified-oracle-124"


def oracle_path(base, plan):
    pin = plan["pins"]
    assert pin in (PIN, DEEP)
    name = plan["provenance"]["pilot"]
    assert name and Path(name).name == name
    if "tcp124" in plan.get("chronology", {}):
        assert pin == DEEP and plan["kind"] == "video" and plan["world"] == 16
        return base / SCORE124 / (name + ".json")
    return base / (SCORE if pin == DEEP else "unified-oracle") / (name + ".json")


def record(base, pilot):
    from plan58 import committed
    from unified221.registry import verify_lock

    return dict(
        pin=DEEP,
        reference=committed(base / "r123-ref9/SHA256SUMS"),
        registration=committed(base / REG),
        forecast="post-hoc" if pilot in OBSERVED else "sealed",
        lock=verify_lock(base),
        vae="VAERegimeModelR120",
        uniform=dict(margin=1.12, alpha=0.80),
    )


def uniform_floor(tasks, balanced):
    """Independent check of the 9ddf789 selector over these fixed groups."""
    from unified221.registry import DEVICE

    load = {}
    for t in tasks:
        group = tuple(t["gpus"])
        load[group] = load.get(group, 0.0) + t["phys"]["ms"]
    longest = max(load.values())
    peak = min(t["phys"]["delivered"] for t in tasks)
    assert peak > 0 and longest > 0
    result = {}
    for group, value in load.items():
        result[group] = 0
        r = 1.12 * value / longest
        if balanced or len(load) == 1 or value >= 0.999 * longest or r >= 0.94:
            continue
        safe = peak * (0.80 * r) / (1.0 - (1.0 - 0.80) * r)
        result[group] = min(
            (f for f in DEVICE.rungs if f and safe <= f < peak), default=0
        )
    return result


def check_application(plan):
    """Reject mismatched reference bytes, unsupported targets or an unsafe cap."""
    from register import CLOCKS, filehash
    from unified221.registry import DEVICE, LOCK

    if "tcp124" in plan["chronology"]:
        from unified221.fabric124 import verify_binding

        assert plan["pins"] == DEEP
        verify_binding(plan)
    rev = plan["chronology"].get("revision")
    if plan["pins"] == PIN:
        assert rev is None
        return
    assert plan["pins"] == DEEP and rev["pin"] == DEEP
    assert plan["kind"] == "video"
    assert rev["lock"] == {k: ("8cb73cf7ba8a50b014d4f24730c20a8792579936b99249adc3d23d2fd76c7b81" if k == "flexsp_comm_barrier_r123.py" else filehash(Path(__file__).parent / k)) for k in LOCK}
    assert rev["uniform"] == dict(margin=1.12, alpha=0.80)
    assert rev["vae"] == "VAERegimeModelR120"
    from unified221.calibration import extended, LANGUAGE

    clocks = LANGUAGE if extended(plan) else CLOCKS
    legal = clocks if plan["kind"] == "flex" else DEVICE.rungs
    assert tuple(plan["clocks"]) == tuple(legal)
    uniform = plan["scheme"] == "megatron"
    for rec in plan["records"]:
        for name in ("base", "l1"):
            tasks = rec[name]["tasks"]
            if uniform:
                bound = uniform_floor(tasks, plan["domain"] == "balanced")
            for t, f in zip(tasks, rec[name]["targets"], strict=True):
                p = t["phys"]
                support = {q["mhz"] for q in p["curve"]}
                assert support <= set(legal) - {0}
                if f:
                    assert f in support and f < p["delivered"]
                    assert p["ms"] >= DEVICE.min_settle_ms
                if uniform:
                    minimum = bound[tuple(t["gpus"])]
                    assert t["uniform_cap"] == minimum
                    assert not f or 0 < minimum <= f

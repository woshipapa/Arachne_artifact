"""Measured, sparse response. All clocks are predictions except observed pairs."""

from math import fsum, isfinite, log
from statistics import median

from unified221.clockstrider_unified_r123 import (
    comm_inelastic_stretch,
    compute_fraction_sigma,
    prune_droop_rungs,
)
from unified221.registry import DEVICE


def slope(high, low):
    """Deconvolve the observed SM and communication shares once.

    A throttled unlocked point is never substituted with a rated clock. A
    pair whose locked clock fails to move down cannot identify that slope.
    """
    delivered = high["sm_mhz"]
    if not 0 < low["sm_mhz"] < delivered:
        return None
    t = high["ms"]
    sigma = compute_fraction_sigma(t - high["comm_ms"], high["comm_ms"])
    ratio = low["ms"] / t
    power_ratio = low["energy_j"] / high["energy_j"] / ratio
    factor = delivered / low["sm_mhz"] - 1
    return dict(
        alpha=(ratio - 1) / (factor * (sigma + 0.05 * (1 - sigma))),
        gamma=log(power_ratio) / log(low["sm_mhz"] / delivered),
        delivered=delivered,
        locked=low["sm_mhz"],
        sigma=sigma,
        observed_stretch=ratio,
        power_ratio=power_ratio,
    )


def profile(ms, joules, sp, comm_ms, delivered, reserve, slopes):
    assert min(ms, joules, sp, delivered) > 0 and reserve >= 0
    comm_ms = min(ms, max(0.0, comm_ms))
    pw = joules * 1000 / (ms * sp)
    opts = []
    for f in prune_droop_rungs(DEVICE.rungs, delivered, DEVICE):
        if not f:
            continue
        curves = [r for r in slopes.get(f, []) if r is not None]
        if not curves:
            continue
        alpha = median(row["alpha"] for row in curves)
        gamma = median(row["gamma"] for row in curves)
        # Do not spend nominal slack on a predicted speed-up from noise.
        comp = max(1.0, 1 + alpha * (delivered / f - 1))
        power = pw * (f / delivered) ** gamma
        if not isfinite(comp + power) or power <= 0:
            raise ValueError("invalid fitted clock response")
        opts.append(dict(mhz=f, stretch=comp, power_w=power))
    return dict(
        ms=ms,
        j=joules,
        sp=sp,
        comm_ms=comm_ms,
        delivered=delivered,
        reserve=reserve,
        curve=opts,
        boost_w=pw,
    )


def predict(prof, hz=0):
    t = prof["ms"]
    if not hz:
        return t, prof["j"]
    (row,) = [x for x in prof["curve"] if x["mhz"] == hz]
    dur = t * comm_inelastic_stretch(
        row["stretch"], (t - prof["comm_ms"]) / t, comm_alpha=0.05
    )
    return dur, prof["sp"] * (row["power_w"] * dur / 1000 + DEVICE.switch_j_per_gpu)


def combine(profiles):
    """Preserve the sum over documents. Admit only common, non-drooping rungs."""
    sp = profiles[0]["sp"]
    assert all(p["sp"] == sp for p in profiles)
    ms, j, c = [fsum(p[k] for p in profiles) for k in ("ms", "j", "comm_ms")]
    out = profile(
        ms,
        j,
        sp,
        c,
        min(p["delivered"] for p in profiles),
        max(p["reserve"] for p in profiles),
        {},
    )
    common = set.intersection(*[{o["mhz"] for o in p["curve"]} for p in profiles])
    for hz in sorted(common, reverse=True):
        tt, jj = [
            fsum(a) for a in zip(*(predict(p, hz) for p in profiles), strict=True)
        ]
        # A group locks once across all its documents.
        power = (jj - len(profiles) * sp * DEVICE.switch_j_per_gpu) * 1000 / (sp * tt)
        comp = 1 + (tt - ms) / (ms - c + 0.05 * c)
        out["curve"].append(dict(mhz=hz, stretch=comp, power_w=power))
    return out

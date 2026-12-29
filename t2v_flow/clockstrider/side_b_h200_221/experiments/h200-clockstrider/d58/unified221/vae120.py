"""R120 VAE response on H200. Fit only the training Boost observations.

The service is expressed per local shard, in the same units as R103.
Leave-one-out selects the time and per-rank energy responses independently.
An outer leave-one-out in video_fit estimates the reserve after selection.
"""

from math import fsum, isfinite

from price_video import reference
from unified221.registry import DEVICE


def _line(rows, separate):
    """R70 relative-error NNLS with R120 batched throughput features."""
    import numpy as np
    from scipy.optimize import nnls

    def features(k):
        work = reference().vae_work(k)
        return [1.0, work, work / k[5]] if separate else [1.0, work]

    y = np.asarray(list(rows.values()), float)
    x = np.asarray([features(k) for k in rows], float) / y[:, None]
    scale = np.linalg.norm(x, axis=0)
    scale[scale == 0] = 1
    weights = nnls(x / scale, np.ones(len(y)))[0] / scale
    return lambda k: fsum(weights * features(k))


def _selection(rows):
    errors = []
    if len({k[5] for k in rows}) > 1:
        for key, actual in rows.items():
            fold = {k: v for k, v in rows.items() if k != key}
            pooled = _line(fold, False)(key)
            by_batch = (
                _line(fold, True)(key) if len({k[5] for k in fold}) > 1 else pooled
            )
            errors.append(
                (100 * abs(pooled / actual - 1), 100 * abs(by_batch / actual - 1))
            )
    use = bool(errors) and sum(b for a, b in errors) < sum(a for a, b in errors)
    return (
        _line(rows, True) if use else None,
        dict(loo_pooled_vs_batch_pct=errors, use_batch=use),
    )


class VAERegime:
    """Adapt VAERegimeModelR120 to the H200 unlock sentinel and board limit."""

    def __init__(self, train, held_frames):
        if len({k[:4] for k in train}) != 1 or any(
            k[4] != "VAE" or k[5] <= 0 or k[6] in held_frames or k[7] <= 0 or k[-1] != 0
            for k in train
        ):
            raise ValueError("expected one sparse VAE Boost training cell")
        if any(
            not isfinite(row[name]) or row[name] <= 0
            for row in train.values()
            for name in ("ms", "energy_j")
        ):
            raise ValueError("missing VAE service or energy")
        self.base = reference().Encoder({k: dict(steady=v) for k, v in train.items()})
        self.batch = {k[5] for k in train}
        self.time, t = _selection({k: v["ms"] for k, v in train.items()})
        self.energy, e = _selection({k: v["energy_j"] / k[7] for k, v in train.items()})
        self.audit = dict(
            model="VAERegimeModelR120",
            ms=t,
            joules_per_rank=e,
            limit_w=DEVICE.tdp_w,
            fallback=self.base.points,
            folds=list(train),
        )

    def local(self, k):
        ms, j = self.base(k)
        if k[5] in self.batch:
            if self.time:
                ms = self.time(k)
            if self.energy:
                j = self.energy(k)
        # Only the *prediction* is bounded. Board readings, including Boost
        # samples above TDP, enter the meter, loss and held-out truth unchanged.
        return ms, min(j, DEVICE.tdp_w * ms / 1000) * k[7]

    __call__ = local

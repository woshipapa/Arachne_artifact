"""Steady Boost predictors. Only sparse design keys may enter the constructors."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "atc47"))
import build_arachne_optimal_v3_r103 as old


def training(cell):
    world, _, res = cell
    stage = old.stage_for(cell, False)
    design = old.a.anchor_design(stage, res)
    # R103.anchors also requests baseline-only windows. Decode just the CS
    # allowlist here and validate against the original loader in the tests.
    wanted = set(design["cs"])
    if any(k[6] in design["held_frames"] for k in wanted):
        raise ValueError("held frame in training")
    sparse, _ = old.rows_for(world, wanted)
    peak = old.r37.GRIDS[world][0]
    allowed = {k for k in design["cs"] if k[-1] == peak}
    stage_widths = set(stage["sps"])
    if sparse.keys() != wanted or any(
        len([k for k in allowed if k[4] == op]) != len(stage_widths) + 2
        or {k[7] for k in allowed if k[4] == op} != stage_widths
        for op in ("VAE", "DIT")
    ):
        raise ValueError("wrong Boost budget")
    return {k: sparse[k] for k in sorted(allowed)}, sparse


def values(parts, sp):
    v = old.g.totals(parts["steady"])
    return v["ms"], v["energy_j"] / sp


def ape(pred, truth):
    return 100 * abs(pred / truth - 1)


def regime_line(rows, separate):
    """Shared nonnegative launch, batched throughput and temporal overhead."""

    def features(k):
        work = old.vae_work(k)
        return [1.0, work, work / k[5]] if separate else [1.0, work]

    weights = old.a.sparse._regress([features(k) for k in rows], list(rows.values()))
    return lambda k: math.fsum(weights * features(k))


def check_boost(boost):
    worlds = {v[0] for v in old.r37.GRIDS.values()}
    if (
        len({k[:4] for k in boost}) != 1
        or len({k[-1] for k in boost}) != 1
        or any(k[-1] not in worlds for k in boost)
    ):
        raise ValueError("expected one Boost cell")


class VAERegimeModelR120:
    def __init__(self, boost):
        check_boost(boost)
        rows = {k: values(v, k[7]) for k, v in boost.items() if k[4] == "VAE"}
        self.base = old.Encoder({k: boost[k] for k in rows})
        self.batch = {k[5] for k in rows}
        self.board = 575 if next(iter(rows))[-1] == 0 else 700
        self.fit = []
        self.audit = []
        for i in range(2):
            y = {k: v[i] for k, v in rows.items()}
            errors = []
            if len(self.batch) > 1:
                for k in y:
                    fold = {a: y[a] for a in y if a != k}
                    pooled = regime_line(fold, False)(k)
                    local = (
                        regime_line(fold, True)(k)
                        if len({a[5] for a in fold}) > 1
                        else pooled
                    )
                    errors.append((ape(pooled, y[k]), ape(local, y[k])))
            use = bool(errors) and sum(b for a, b in errors) < sum(a for a, b in errors)
            self.audit.append(dict(loo_pooled_vs_batch_pct=errors, use_batch=use))
            self.fit.append(regime_line(y, True) if use else None)

    def predict(self, key):
        t, e = self.base(key)
        if key[5] in self.batch:
            if self.fit[0]:
                t = self.fit[0](key)
            if self.fit[1]:
                e = self.fit[1](key)
        return dict(ms=t, energy_j=min(e, self.board * t / 1000) * key[7])


class DiTNetworkModelR120:
    """Same-collective local secants vs pooled NNLS, validated inside the pilot."""

    def __init__(self, boost, world):
        check_boost(boost)
        if any(k[-1] != old.r37.GRIDS[world][0] for k in boost):
            raise ValueError("different world")
        self.world = world
        self.rows = {k: values(v, k[7]) for k, v in boost.items() if k[4] == "DIT"}
        self.coef = self.fit(self.rows)
        self.lines = {}
        self.audit = {}
        for sp in sorted({k[7] for k in self.rows}):
            keys = sorted((k for k in self.rows if k[7] == sp), key=self.tokens)
            if len(keys) < 3 or len({k[5] for k in keys}) != 1:
                continue
            # Only interpolation folds can test the secant. Refit pooled features
            # from scratch, including their power shares, without the middle key.
            errors = []
            for i, k in enumerate(keys[1:-1], 1):
                fold = {a: v for a, v in self.rows.items() if a != k}
                pooled = self.global_pair(k, self.fit(fold))
                local = self.secant(k, keys[i - 1], keys[i + 1])
                errors.append(
                    [
                        (ape(p, y), ape(q, y))
                        for p, q, y in zip(pooled, local, self.rows[k])
                    ]
                )
            use = [
                sum(e[i][1] for e in errors) < sum(e[i][0] for e in errors)
                for i in range(2)
            ]
            self.audit[sp] = dict(loo_pooled_vs_local_pct=errors, use_secant=use)
            self.lines[sp] = keys, use

    @staticmethod
    def tokens(k):
        return (k[6] + 3) // 4 * (k[2] // 16) * (k[3] // 16)

    def ablate(self, omitted):
        """Drop intercept or collective features in training-only interpolation folds."""
        audit = {}
        for sp, (keys, _) in self.lines.items():
            trials = []
            for k in keys[1:-1]:
                fold = [a for a in self.rows if a != k]

                def features(a):
                    return [
                        x
                        for i, x in enumerate(old.r100.boost_features(a, self.world))
                        if i not in omitted
                    ]

                w = old.a.sparse._regress(
                    [features(a) for a in fold], [self.rows[a][0] for a in fold]
                )
                trials.append(ape(math.fsum(w * features(k)), self.rows[k][0]))
            audit[sp] = trials
        return audit

    def fit(self, rows):
        features = [old.r100.boost_features(k, self.world) for k in rows]
        reg = old.a.sparse._regress
        time = reg(features, [v[0] for v in rows.values()])
        power = reg(
            [old.r100.power_features(time * x) for x in features],
            [1000 * e / t for t, e in rows.values()],
        )
        return time, power

    def global_pair(self, key, coef):
        time, power = coef
        terms = time * old.r100.boost_features(key, self.world)
        ms = math.fsum(terms)
        watts = min(
            700 if self.world == 8 else 575,
            math.fsum(power * old.r100.power_features(terms)),
        )
        return ms, watts * ms / 1000

    def secant(self, k, a, b):
        w = (self.tokens(k) - self.tokens(a)) / (self.tokens(b) - self.tokens(a))
        return [(1 - w) * v + w * u for v, u in zip(self.rows[a], self.rows[b])]

    def predict(self, key):
        pair = list(self.global_pair(key, self.coef))
        keys, use = self.lines.get(key[7], ([], []))
        for a, b in zip(keys, keys[1:]):
            if a[5] == key[5] and a[6] <= key[6] <= b[6]:
                for i, value in enumerate(self.secant(key, a, b)):
                    if use[i]:
                        pair[i] = value
                break
        return dict(ms=pair[0], energy_j=pair[1] * key[7])

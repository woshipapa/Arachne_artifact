"""H200 adapters for unchanged Arachne predictors, R100 timing and R103 VAE."""

from collections import defaultdict
from contextlib import redirect_stdout
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from statistics import median
import math
import io
import os
import ast
import tempfile

from register import VIDEO, FRAMES, ARA, pure, git, CLOCKS, filehash
from plan58 import digest_file
import link58


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


@lru_cache(None)
def verify():
    from t2v_flow.planner import scheduler
    from t2v_flow.predictor import wan_dit_pre, wan_vae_pre

    path = Path(os.environ["V"])
    assert git(path, "rev-parse", "HEAD").decode().strip() == ARA
    assert not git(
        path, "status", "--porcelain", "--", "t2v_flow/planner", "t2v_flow/predictor"
    )
    for obj in [scheduler, wan_vae_pre, wan_dit_pre]:
        p = Path(obj.__file__)
        digest_file(p, str(p.relative_to(path)))
    return scheduler, wan_dit_pre, wan_vae_pre


@lru_cache(None)
def reference():
    # Import pinned equations only. Bypass private executable imports.
    ns = dict(
        math=math,
        defaultdict=defaultdict,
        median=median,
        require=require,
        r9=SimpleNamespace(MODELS=VIDEO),
        g=SimpleNamespace(totals=lambda x: x),
    )
    for file, names in [
        (
            "build_arachne_insearch_topo_clock_r100.py",
            {"boost_features", "power_features"},
        ),
        ("build_arachne_optimal_v3_r103.py", {"vae_work", "Encoder", "safe_cost"}),
    ]:
        path = Path(os.environ["A"]) / file
        digest_file(path, "papers/atc_clockstrider/scripts/atc47/" + file)
        tree = ast.parse(path.read_bytes())
        tree.body = [
            k
            for k in tree.body
            if isinstance(k, (ast.FunctionDef, ast.ClassDef)) and k.name in names
        ]
        assert names == {k.name for k in tree.body}
        exec(compile(tree, str(path), "exec"), ns)
    return SimpleNamespace(**ns)


def key(spec, op, shape, w, target=0):
    b, f, h, p = shape
    pure(spec["model"], w, spec["world"])
    return (spec["model"], spec["res"], h, p, op, b, f, w, target)


def extract(spec, raw, split):
    assert len(raw) == len(spec["grid"])
    rows = {}
    for r, decl in zip(raw, spec["grid"], strict=True):
        if decl["split"] != split:
            continue
        assert all(r[k] == v for k, v in decl.items())
        k = key(spec, r["op"], r["shape"], r["sp"], r["target"])
        assert (k[6] in FRAMES[spec["res"]][1]) == (split == "held")
        assert k not in rows and min(r["ms"], r["j"]) > 0
        assert all(v["ring_ms"] == 0 for v in r["rank_visits"])
        if r["op"] == "DIT":
            assert 0 < r["forward_fraction"] < 1
            assert all(
                v["depth_visits"] >= 2 * VIDEO[k[0]][0] * r["count"]
                for v in r["rank_visits"][: k[7]]
            )
        if r["target"]:
            assert abs(r["sm_mhz"] - r["target"]) <= 60, (k, r["sm_mhz"])
        rows[k] = dict(
            ms=r["ms"],
            energy_j=r["j"],
            forward=r.get("forward_fraction"),
            sm_mhz=r["sm_mhz"],
            c4_frac=r["c4_frac"],
            max_w=r["max_w"],
        )
    return rows


def features(k):
    x = list(reference().boost_features(k, 8))
    x[3] *= 3.35 / 4.8
    assert x[5] == 0
    return x


class Boost:
    """One unconflated phase from sparse Boost keys. No frequency exposure."""

    def __init__(self, train, op):
        assert all(k[4] == op and k[-1] == 0 for k in train)
        self.op = op
        if op == "VAE":
            self.fn = reference().Encoder({k: dict(steady=v) for k, v in train.items()})
            self.audit = self.fn.points
        else:
            from clockstrider.roofline_sparse_planner import relative_nnls

            remote = {k: v for k, v in train.items() if k[7] > 8}
            train = {k: v for k, v in train.items() if k[7] <= 8}
            x = [features(k) for k in train]
            self.t = relative_nnls(x, [v["ms"] for v in train.values()])
            z = [
                reference().power_features([v * t for v, t in zip(row, self.t)])
                for row in x
            ]
            self.p = relative_nnls(
                z, [1000 * v["energy_j"] / v["ms"] / k[7] for k, v in train.items()]
            )
            self.audit = dict(ms=self.t, watts=self.p)
            self.link = link58.residuals(remote, self.local)
            if remote:
                self.audit["tcp"] = self.link

    def __call__(self, k):
        estimate = self.local(k)
        return (
            link58.apply(estimate, self.link, k)
            if self.op == "DIT" and k[7] > 8
            else estimate
        )

    def local(self, k):
        if self.op == "VAE":
            t, j = self.fn(k)
            return t, j * k[7]
        terms = [x * t for x, t in zip(features(k), self.t)]
        ms = math.fsum(terms)
        p = math.fsum(x * y for x, y in zip(reference().power_features(terms), self.p))
        return ms, ms * p * k[7] / 1000


class Prices:
    def __init__(self, train, spec):
        self.models = {}
        self.slope = {}
        self.audit = {}
        self.reserve = {}
        for op in ("VAE", "DIT"):
            grid = {k: v for k, v in train.items() if k[4] == op and k[-1] == 0}
            assert len(grid) == len(spec["menu"]) + 2
            (low,) = [k for k in train if k[4] == op and k[-1] != 0]
            high = low[:-1] + (0,)
            assert high in grid and low[-1] == spec["roles"]["locked_low_" + op.lower()]
            self.models[op] = Boost(grid, op)
            errors = []
            for held in grid:
                pred = Boost({k: v for k, v in grid.items() if k != held}, op)(held)
                errors.append(
                    dict(
                        key=held,
                        ms=pred[0],
                        relative=abs(pred[0] / grid[held]["ms"] - 1),
                    )
                )
            self.reserve[op] = median(x["relative"] for x in errors)
            # Hardware response from a single matched training pair. Do not
            # impose a nominal positive minimum slowdown on a throttled GPU.
            r = train[low]["ms"] / train[high]["ms"]
            q = train[low]["energy_j"] / train[high]["energy_j"] / r
            alpha = (r - 1) / (1980 / low[-1] - 1)
            gamma = math.log(q) / math.log(low[-1] / 1980)
            self.slope[op] = alpha, gamma
            self.audit[op] = dict(
                model=self.models[op].audit,
                folds=errors,
                reserve=self.reserve[op],
                low=low,
                high=high,
                observed=[train[high], train[low]],
                slowdown=r - 1,
                alpha=alpha,
                gamma=gamma,
            )
        assert all(k[6] not in FRAMES[spec["res"]][1] for k in train)

    def __call__(self, k, left=None):
        hz = k[-1]
        assert hz in CLOCKS
        t, j = self.models[k[4]].local(k)
        alpha, gamma = self.slope[k[4]]
        ratio = (hz or 1980) / 1980
        stretch = 1 + alpha * (1 / ratio - 1)
        ms, joules = t * stretch, j * stretch * ratio**gamma
        assert min(ms, joules) > 0 and math.isfinite(ms + joules)
        if k[4] == "DIT" and (k[7] > 8 or left is not None):
            return link58.apply((ms, joules), self.models[k[4]].link, k, left)
        return ms, joules


def residual(x, y):
    import xgboost

    return xgboost.XGBRegressor(
        n_estimators=20,
        max_depth=2,
        learning_rate=0.03,
        objective="reg:squarederror",
        n_jobs=1,
        random_state=221,
    ).fit(x, y)


def train_native(spec, boost, field):
    """Fit the stock predictors, including their original load and predict paths.

    Train time in ms. A second, evaluation-only fit uses mJ and never enters GA.
    Use the smallest-width middle Boost observation for the tile input.
    """
    assert boost and all(
        k[-1] == 0 and k[6] not in FRAMES[spec["res"]][1] for k in boost
    )
    from sklearn.linear_model import LinearRegression
    import joblib
    import pandas as pd

    _, dit, vae = verify()

    def value(v):
        return v[field] if field == "ms" else v[field] * 1000

    def df(data):
        return pd.DataFrame(
            [
                dict(bs=k[5], f=k[6], h=k[2], w=k[3], sp=k[7], time=value(v))
                for k, v in data.items()
            ]
        )

    model, res = spec["model"], spec["res"]
    with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
        path = Path(folder) / model / res
        path.mkdir(parents=True)
        for sp, _ in spec["menu"]:
            sub = {k: v for k, v in boost.items() if k[4] == "DIT" and k[7] == sp}
            assert sub
            for which in ["forward", "backward"]:
                frame = df(sub)
                frame["time"] *= [
                    v["forward"] if which == "forward" else 1 - v["forward"]
                    for v in sub.values()
                ]
                m = dit.HybridPerformanceModel()
                x, z, y = m._get_features(frame)
                m.analytical_model.fit(x, y)
                m.ml_model.set_params(n_jobs=1, random_state=221)
                m.ml_model.fit(z, y - m.analytical_model.predict(x))
                prefix = path / f"{which}_pass_sp{sp}"
                joblib.dump(m.analytical_model, str(prefix) + "_analytical.joblib")
                m.ml_model.save_model(str(prefix) + "_xgb.json")
        dp = dit.DitPredictor(model, res, folder)
        assert all(
            sorted(v) == [x[0] for x in spec["menu"]] for v in dp.models.values()
        )

        full = df({k: v for k, v in boost.items() if k[4] == "VAE"})
        # With the canonical Hunyuan menu, no SP1 training point exists.
        # Use only the smallest-width middle anchor, without rescaling it.
        single = full[(full.sp == full.sp.min()) & (full.f == FRAMES[res][2])].rename(
            columns={"h": "h_tile", "w": "w_tile"}
        )
        assert len(single) == 1
        bp = vae._TileEncoderModelLoader()
        bp.ml_columns = ["bs", "f", "bs_f_interaction"] + [
            f"shape_{r.h_tile}x{r.w_tile}" for r in single.itertuples()
        ]
        x, z = bp._get_features(single)
        bp.analytical_model = LinearRegression(fit_intercept=False).fit(x, single.time)
        bp.ml_model = residual(z, single.time - bp.analytical_model.predict(x))
        bp.ml_model.save_model(path / "tile_xgb.json")
        joblib.dump(bp.ml_columns, path / "tile_ml_columns.joblib")
        joblib.dump(bp.analytical_model, path / "tile_analytical.joblib")
        system = vae.VaeSystemPredictor.__new__(vae.VaeSystemPredictor)
        system.base_tile_model = bp
        system.tile_params = dict(min_h=256, min_w=256, stride_h=192, stride_w=192)
        x = pd.DataFrame(
            dict(
                bottleneck_time=[
                    system._predict_computation_bottleneck(row)
                    for _, row in full.iterrows()
                ]
            )
        )
        z = full[["bs", "f", "h", "w", "sp"]].copy()
        z["num_total_tiles"] = [
            sum(map(len, system._simulate_tile_distribution(r.h, r.w, r.sp)))
            for r in full.itertuples()
        ]
        reg = LinearRegression(positive=True, fit_intercept=False).fit(x, full.time)
        joblib.dump(reg, path / "system_sys_analytical.joblib")
        residual(z, full.time - reg.predict(x)).save_model(path / "system_sys_xgb.json")
        vp = vae.VaeSystemPredictor(str(path), "tile", "system")
        assert vp.tile_params == system.tile_params
        metadata = {f.name: filehash(f) for f in path.iterdir()}

    def predict(k):
        assert k[-1] == 0
        _, _, h, w, op, b, f, sp, _ = k
        raw = (
            vp.predict(b, f, h, w, sp)
            if op == "VAE"
            else dp.predict(b, f, h, w, sp, VIDEO[model][0])
        )
        return float(raw * 1000 if field == "ms" else raw)

    return predict, metadata


def tables(spec, train, shapes):
    native_rows = {k: v for k, v in train.items() if k[-1] == 0}
    assert len(native_rows) == 2 * (len(spec["menu"]) + 2)
    ng, hashes = train_native(spec, native_rows, "ms")
    cs = Prices(train, spec)
    prices = {}
    for shape in shapes:
        for op in ("VAE", "DIT"):
            for w, _ in spec["menu"]:
                k = key(spec, op, shape, w)
                ms = ng(k)
                assert ms > 0 and math.isfinite(ms), (k, ms)
                prices[(tuple(shape), op, w)] = dict(
                    ms=ms, cs=[cs(k[:-1] + (f,)) for f in CLOCKS]
                )
                if spec["world"] == 16 and op == "DIT":
                    prices[(tuple(shape), op, w)]["by_left"] = {
                        left: [cs(k[:-1] + (f,), left) for f in CLOCKS]
                        for left in range(max(0, w - 8), min(8, w) + 1)
                    }
    legal = {}
    for op in ("VAE", "DIT"):
        heavy = min(v["sm_mhz"] for k, v in native_rows.items() if k[4] == op)
        assert heavy > 0
        rungs = [0]
        for f in CLOCKS[1:] if op == "DIT" else (1650,):
            savings = []
            for k, v in train.items():
                if k[4] == op and k[-1] == f:
                    hi = native_rows[k[:-1] + (0,)]
                    savings.append((hi["energy_j"] - v["energy_j"]) / k[7])
            if f < heavy or (savings and min(savings) > 21):
                rungs.append(f)
        legal[op] = dict(boost_min=heavy, rungs=rungs)
    return prices, dict(
        permitted=legal,
        tile_anchor_sp=min(w for w, _ in spec["menu"]),
        native=sorted(native_rows),
        physics=sorted(train),
        estimators=hashes,
        reserve=cs.reserve,
        details=cs.audit,
    )

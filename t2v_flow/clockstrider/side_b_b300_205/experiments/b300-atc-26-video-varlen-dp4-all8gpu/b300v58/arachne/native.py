"""Strict upstream predictor inference, trace conversion and GA. CPU only."""

import contextlib
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import random
import sys
import tempfile

from canonical import inputs as inputs, provenance as provenance
from protocol import MODELS, SP, digest, dump, require

PINS = {
    "planner/scheduler.py": "6e89031ab992c0f48c43a0197158df9ebf3907f58317b18970f191e97953b57f",
    "planner/TopologyModel.py": "44558c768e3fd91ffffb421b1b35c68693fcb55f2d9e7b60640c75398b566cf9",
    "predictor/wan_vae_pre.py": "61ce1739a56954a4811f63fb31d101b50d2ad68e4e4445bf44a3778a7aa5e656",
    "predictor/wan_dit_pre.py": "a5e9df091d05d0318552941e38bea78fd7b428f570789bd19ffd94b629c7c3ea",
}

SEEDS = (101, 211, 307, 409, 521, 631, 743, 857)


def upstream(root):
    base = root / "t2v_flow"
    for rel, pin in PINS.items():
        require(digest(base / rel) == pin, rel + " changed")
    sys.path.insert(0, str(root))
    from t2v_flow.planner import scheduler
    from t2v_flow.predictor import wan_vae_pre, wan_dit_pre

    for rel in PINS:
        m = sys.modules["t2v_flow." + rel[:-3].replace("/", ".")]
        require(Path(m.__file__).resolve() == base / rel, "upstream import shadowed")
    os.environ["GA_NUM_CORES"] = "1"
    return scheduler, wan_dit_pre, wan_vae_pre


def check_topology(scheduler, controller, model):
    from itertools import combinations

    require(
        controller["peers"] == [[True] * 8] * 8
        and len(controller["topology"]["resources"]) == 8,
        "unverified topology",
    )
    # This is the pinned model used in both GA calls. It applies NIC/NUMA
    # penalties only across nodes. Confirm that no such prior can influence
    # the measured single-node search. No rank filtering or replacement cost.
    topo = scheduler.TopologyModel(
        params_file="fit_results.json", machine_size=8, enable_topology=True
    )
    count = 0
    for w in SP[model]:
        for group in combinations(range(8), w):
            require(
                topo.predict_penalty(group) == 1
                and topo.score(group) == (1.0, 0.0)
                and topo.score_bitmask(group) == (1.0, 0.0),
                "cross-node penalty",
            )
            count += 1
    return dict(
        groups_checked=count,
        single_node=True,
        unmodified=True,
        internal_penalty=1.0,
        inter_node_numa=0.0,
        proof=controller["profile_sha256"],
    )


def fit(model, data, dit, vae):
    """The sparse measurements are inclusive. Use half the DiT total per pass
    (only their sum is used), and attribute VAE cost to tiles by voxel count
    on the busiest rank before fitting the original system model.
    """
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LinearRegression
    from xgboost import XGBRegressor

    require(all(k[-1] == 0 for k in data), "Native lock leakage")
    frame = pd.DataFrame(
        [(*k[:-1], v["steady"]["ms"]) for k, v in sorted(data.items())],
        columns=["op", "bs", "f", "h", "w", "sp", "time"],
    )

    def train(prefix, X, Z, y, intercept=False):
        analytical = LinearRegression(fit_intercept=intercept).fit(X, y)
        ml = XGBRegressor(objective="reg:squarederror", n_jobs=1, random_state=0)
        ml.fit(Z, y - analytical.predict(X))
        joblib.dump(analytical, folder / (prefix + "_analytical.joblib"))
        ml.save_model(folder / (prefix + "_xgb.json"))

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / model / "pilot"
        folder.mkdir(parents=True)
        for sp, df in frame[frame.op == "DIT"].groupby("sp"):
            X, Z, y = dit.HybridPerformanceModel._get_features(df)
            for direction in ("forward", "backward"):
                train(f"{direction}_pass_sp{sp}", X, Z, y / 2)
        dp = dit.DitPredictor(model, "pilot", tmp)
        require(
            all(set(m) == set(SP[model]) for m in dp.models.values()),
            "DiT fit incomplete",
        )
        v = vae.VaeSystemPredictor.__new__(vae.VaeSystemPredictor)
        v.tile_params = dict(min_h=256, min_w=256, stride_h=192, stride_w=192)
        vf = frame[frame.op == "VAE"].copy()
        tiles, counts = [], []
        for r in vf.itertuples():
            ranks = v._simulate_tile_distribution(r.h, r.w, r.sp)
            counts.append(sum(map(len, ranks)))
            area = max(sum(h * w for h, w in group) for group in ranks)
            for group in ranks:
                tiles.extend((r.bs, r.f, h, w, r.time * h * w / area) for h, w in group)
        df = pd.DataFrame(tiles, columns=["bs", "f", "h_tile", "w_tile", "time"])
        v.base_tile_model = vae._TileEncoderModelLoader()
        cols = ["bs", "f", "bs_f_interaction"] + sorted(
            set(f"shape_{h}x{w}" for _, _, h, w, _ in tiles)
        )
        v.base_tile_model.ml_columns = cols
        X, Z = v.base_tile_model._get_features(df)
        train("tile", X, Z, df.time)
        joblib.dump(cols, folder / "tile_ml_columns.joblib")
        require(v.base_tile_model.load(folder, "tile"), "tile fit")
        X = pd.DataFrame(
            {
                "bottleneck_time": [
                    v._predict_computation_bottleneck(r) for _, r in vf.iterrows()
                ]
            }
        )
        Z = vf[["bs", "f", "h", "w", "sp"]].copy()
        Z["num_total_tiles"] = counts
        train("system_sys", X, Z, vf.time.to_numpy())
        vp = vae.VaeSystemPredictor(folder, "tile", "system")

    @lru_cache(None)
    def predict(key):
        op, b, f, h, w, sp, freq = key
        require(freq == 0, "Native can only use Boost")
        seconds = (
            dp.predict(b, f, h, w, sp, MODELS[model][0])
            if op == "DIT"
            else vp.predict(b, f, h, w, sp)
        )
        require(
            np.isfinite(seconds) and (seconds > 0 or (op == "VAE" and seconds == 0)),
            f"invalid upstream predictor {key}: {seconds}",
        )
        return float(seconds) * 1000

    return predict


def genes(case, model, price):
    return [
        dict(
            task_id=j,
            dataset_id=f"{b}_{f}_{w}_{h}_r{j}",
            **{
                op.lower(): [
                    (s, price((op, b, f, h, w, s, 0)) / 1000) for s in SP[model]
                ]
                for op in ("VAE", "DIT")
            },
        )
        for j, (b, f, h, w) in enumerate(case["clips"])
    ]


def trials(job):
    from t2v_flow.planner import scheduler

    result = []
    with (
        open(os.devnull, "w") as quiet,
        contextlib.redirect_stdout(quiet),
        contextlib.redirect_stderr(quiet),
    ):
        for seed in SEEDS:
            random.seed(seed)
            trace, score = scheduler.genetic_algorithm_schedule_v2(
                job, 8, machine_size=8, use_topology=True
            )
            raw = scheduler.trace_to_yaml_with_correct_deps(trace)
            tasks, seen = [], set()
            # The converter emits trace order. Respect all edges even when
            # the GA's fallback allocation put a task before its producer.
            while len(tasks) < len(raw):
                task = next(
                    (
                        t
                        for t in raw
                        if t["name"] not in seen and set(t["dependencies"]) <= seen
                    ),
                    None,
                )
                require(task is not None, "cyclic upstream trace")
                task["args"]["slot"] = int(task["name"].split("_")[4][1:])
                tasks.append(task)
                seen.add(task["name"])
            result.append(
                dict(
                    seed=seed,
                    score_s=score,
                    tasks=tasks,
                    trace=trace,
                    placement=hashlib.sha256(dump(tasks).encode()).hexdigest(),
                )
            )
    return result

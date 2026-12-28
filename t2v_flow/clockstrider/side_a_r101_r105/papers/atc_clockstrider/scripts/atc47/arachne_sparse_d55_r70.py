"""CPU-only D55 calibration and paired planning for the R37 H100 workload.

The two estimators take the same R45 pilot rows. Only evaluation accepts a
second data set. The R58 dense/forecast path is deliberately not a fallback.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import redirect_stdout
from dataclasses import astuple
from functools import lru_cache
import io
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

# ruff: noqa: E402  (isolated Python resolves sibling modules explicitly)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generate_arachne_r45_u1_u4_d46_r58 as g
import retry_and_merge_r45_r61 as r61

d, r9, r37, r45, require = g.d, g.r9, g.r37, g.r45, g.require
HW = 'h100_8g'
PIN = '11489c082f920c50798d11a36b346de778bf5841505d9b502250e0f0c31a35fb'
UPSTREAM = Path(os.environ.get('ARACHNE_ROOT', r37.ROOT.parent / 'anonymous_Arachne_artifact')).resolve()
CELLS = tuple(f'{HW}__{m}__{s}' for m in r45.MODELS for s in r45.STAGE_NAMES)
UPSTREAM_SHA = {
    'predictor/wan_dit_pre.py': 'a5e9df091d05d0318552941e38bea78fd7b428f570789bd19ffd94b629c7c3ea',
    'predictor/wan_vae_pre.py': '61ce1739a56954a4811f63fb31d101b50d2ad68e4e4445bf44a3778a7aa5e656',
    'planner/scheduler.py': '6e89031ab992c0f48c43a0197158df9ebf3907f58317b18970f191e97953b57f',
    'planner/TopologyModel.py': '44558c768e3fd91ffffb421b1b35c68693fcb55f2d9e7b60640c75398b566cf9',
}
BOOST = r37.GRIDS[8][0]


@lru_cache(maxsize=1)
def pilot_keys():
    _, rounds = r45.plan(HW, r45.MODELS, list(r45.STAGES), 'pilot')
    pilots = defaultdict(list)
    for batch in rounds:
        for _, k in batch:
            pilots[f'{HW}__{k.model}__{r45.STAGES[k.resolution][0]}'].append(astuple(k))
    return {cell: tuple(sorted(pilots[cell])) for cell in CELLS}


def inventory():
    manifest = d.read(g.MANIFEST)
    require(r37.fingerprint() == manifest['contract_sha256'] == PIN, 'R37 replay contract drift')
    return {cell: (g.trace(manifest, cell), list(keys)) for cell, keys in pilot_keys().items()}


def pilot_rows(paths):
    # R61 checks the staged script, duplicates, retry precedence and exact receipts.
    events, report, _ = r61.merge(g.streams(paths))
    header, *rows, end = events
    require(header['hardware'] == HW and header['design'] == 'pilot' and not header['tags']['DIT']['cpu_offload']
            and end['reset_ack'] is True and header['contract_sha256'] == PIN, 'wrong or unreset R45 pilot')
    data = {}
    for row in rows:
        if row['status'] != 'ok':
            continue  # absence blocks this cell, including OOM and invalid_window
        key = tuple(row[k] for k in r45.KEY)
        data[key] = g.measurement(row)
    return data, report


def anchors(keys, data):
    missing = sorted(set(keys) - data.keys())
    require(len(keys) == len(set(keys)) and not missing, f'incomplete R45 pilot: {missing}')
    return {k: data[k] for k in keys}


def upstream():
    # atc47_step2_ga_replan_8g patches the scheduler on import. Never import it here.
    for path, digest in UPSTREAM_SHA.items():
        require(g.digest(UPSTREAM / 't2v_flow' / path) == digest, f'upstream SHA-256 mismatch: {path}')
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from joblib import Parallel
    from t2v_flow.planner import scheduler
    from t2v_flow.predictor import wan_dit_pre, wan_vae_pre
    for module in (scheduler, wan_dit_pre, wan_vae_pre):
        require(Path(module.__file__).resolve().is_relative_to(UPSTREAM), 'wrong upstream checkout')
    for fn in (scheduler.find_best_gpu_allocation_v6, scheduler.evaluate_chromosome_wrapper,
               scheduler.genetic_algorithm_schedule_v2, scheduler.trace_to_yaml_with_correct_deps):
        require(Path(fn.__code__.co_filename).resolve() == Path(scheduler.__file__).resolve()
                and scheduler.Parallel is Parallel, 'patched Arachne scheduler, start a clean CPU process')
    return scheduler, wan_dit_pre, wan_vae_pre


def _fit_models(x, residual_x, y, prefix):
    """Export fresh weights in the upstream analytical + XGBoost file format."""
    from sklearn.linear_model import LinearRegression
    from xgboost import XGBRegressor
    import joblib
    import numpy as np
    linear = LinearRegression(fit_intercept=False, positive=True).fit(x, y)
    residual = XGBRegressor(n_jobs=1, random_state=0, objective='reg:squarederror')
    residual.fit(residual_x, np.asarray(y) - linear.predict(x))
    joblib.dump(linear, str(prefix) + '_analytical.joblib')
    residual.save_model(str(prefix) + '_xgb.json')


def fit_native(blind):
    """Only (op, B, F, H, W, SP, inclusive ms) crosses this boundary.

    The artifact exposes loaders and inference, no R45 trainer. Total DiT time is
    the sum of the two upstream passes. VAE timings are gang-level, so estimate
    tile costs by the busiest rank's share of spatial work before the system fit.
    """
    import joblib
    import pandas as pd
    from t2v_flow.predictor import wan_dit_pre as dit, wan_vae_pre as vae
    frame = pd.DataFrame(blind, columns=['op', 'bs', 'f', 'h', 'w', 'sp', 'ms'])
    with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
        path = Path(tmp) / 'r45' / 'cell'
        path.mkdir(parents=True)
        for sp, group in frame[frame.op == 'DIT'].groupby('sp'):
            x, residual_x, _ = dit.HybridPerformanceModel._get_features(group)
            for direction in ('forward', 'backward'):
                _fit_models(x, residual_x, group.ms / 2, path / f'{direction}_pass_sp{sp}')
        predictor = dit.DitPredictor('r45', 'cell', tmp)
        # Use the upstream tile assignment itself. No pretrained tile or system
        # weights enter calibration. Initialise the system loader after fitting.
        system = vae.VaeSystemPredictor.__new__(vae.VaeSystemPredictor)
        system.tile_params = dict(min_h=256, min_w=256, stride_h=192, stride_w=192)
        rows = frame[frame.op == 'VAE'].reset_index(drop=True)
        tiles, counts = [], []
        def area(shape):
            return shape[0] * shape[1]

        for row in rows.itertuples():
            lanes = system._simulate_tile_distribution(row.h, row.w, row.sp)
            counts.append(sum(map(len, lanes)))
            work = max(sum(map(area, lane)) for lane in lanes)
            for shape in {shape for lane in lanes for shape in lane}:
                tiles.append((row.bs, row.f, *shape, row.ms * area(shape) / work))
        tile_df = pd.DataFrame(sorted(tiles), columns=['bs', 'f', 'h_tile', 'w_tile', 'ms'])
        tile = vae._TileEncoderModelLoader()
        tile.ml_columns = ['bs', 'f', 'bs_f_interaction'] + sorted({f'shape_{h}x{w}' for h, w in zip(tile_df.h_tile, tile_df.w_tile)})
        x, residual_x = tile._get_features(tile_df)
        _fit_models(x, residual_x, tile_df.ms, path / 'tile')
        joblib.dump(tile.ml_columns, path / 'tile_ml_columns.joblib')
        require(tile.load(str(path), 'tile'), 'VAE tile fit')
        system.base_tile_model = tile
        x = pd.DataFrame({'bottleneck_time': rows.apply(system._predict_computation_bottleneck, axis=1)})
        residual_x = rows[['bs', 'f', 'h', 'w', 'sp']].assign(num_total_tiles=counts)
        _fit_models(x, residual_x, rows.ms, path / 'system_sys')
        return predictor, vae.VaeSystemPredictor(str(path), 'tile', 'system')


def _features(key):
    """H100 SXM BF16 roof times in ms. Fit the exposed fractions on pilot only."""
    model, _, h, w, op, b, f, sp, freq = key
    layers, heads, dim = r9.MODELS[model]
    width = heads * dim
    frames = (f + 3) // 4
    if op == 'DIT':
        tokens = frames * (h // 16) * (w // 16)
        local = b * math.ceil(tokens / sp)
        flops = 4 * layers * local * (24 * width**2 + 4 * width * tokens)
        hbm = 2 * layers * (12 * width**2 + 32 * local * width)
        exchanged = 2 * layers * 12 * local * width * (sp - 1) / sp
    else:
        # D46 VAE is a local encoder, with no SP exchange in the worker.
        voxels = b * math.ceil(frames / sp) * (h // 8) * (w // 8)
        flops = 2 * voxels * 27 * 128**2
        hbm, exchanged = 2 * voxels * 256, 0
    return (1., flops / (989e9 * freq / BOOST), hbm / 3.35e9, exchanged / 450e6)


def _regress(x, y):
    import numpy as np
    from scipy.optimize import nnls
    x, y = np.asarray(x, float), np.asarray(y, float)
    # Relative errors keep the longer frames from dominating the fit. Scale
    # columns before NNLS since communication, bytes and tensor ops differ.
    scaled = x / y[:, None]
    norms = np.linalg.norm(scaled, axis=0)
    norms[norms == 0] = 1
    return nnls(scaled / norms, np.ones(len(y)))[0] / norms


def _power_features(key, terms):
    _, compute, memory, comm = terms
    total = math.fsum(terms)
    return (1., compute / total * (key[-1] / BOOST)**3, memory / total, comm / total)


class Physics:
    def __init__(self, train):
        self.fits = {}
        for op in ('DIT', 'VAE'):
            keys = [k for k in train if k[4] == op]
            for phase in train[keys[0]]:
                parts = [train[k][phase] for k in keys]
                x = [_features(k) for k in keys]
                timing = _regress(x, [p['residual_ms'] for p in parts])
                # The R45 gradient D2H and host add run once per call. Preserve
                # separate first/steady components and inclusive energy.
                transfers = {name: statistics.median(p[name] for p in parts) for name in parts[0]
                             if name not in ('energy_j', 'residual_ms')}
                watts = [1000 * p['energy_j'] / (g.totals(p)['ms'] * k[7]) for k, p in zip(keys, parts)]
                power = _regress([_power_features(k, timing * row) for k, row in zip(keys, x)], watts)
                self.fits[op, phase] = timing, transfers, power

    def predict(self, key):
        parts = {}
        for (op, phase), (timing, transfers, power) in self.fits.items():
            if key[4] != op:
                continue
            terms = timing * _features(key)
            watts = min(700., math.fsum(power * _power_features(key, terms)))
            ms = math.fsum(terms) + math.fsum(transfers.values())
            require(g.positive(ms) and g.positive(watts), 'nonpositive physics prediction')
            parts[phase] = dict(transfers, residual_ms=math.fsum(terms), energy_j=ms * watts * key[7] / 1000)
        return dict(provenance='pilot_physics', parts=parts, **g.totals(parts['steady']))

    def idle(self):
        static = statistics.mean(float(power[0]) for _, _, power in self.fits.values())
        return {mhz: min(700., static) for mhz in r37.GRIDS[8]}


def fit(train):
    require(tuple(sorted(train)) in pilot_keys().values(), 'expected one exact R45 pilot, no dense rows')
    upstream()
    blind = sorted((op, b, f, h, w, sp, g.totals(parts['steady'])['ms'])
                   for (_, _, h, w, op, b, f, sp, _), parts in train.items())
    return fit_native(blind), Physics(train)


def validate_dense(stage, train, dense, native, physics):
    """Hold out entire shapes at a given SP, even for the frequency-blind arm."""
    errors = defaultdict(list)
    fitted = {key[:-1] for key in train}
    held = sorted(k for k in r37.all_keys(stage) if k in dense and k[:-1] not in fitted)
    for k in held:
        model, _, h, w, op, b, f, sp, _ = k
        actual = g.totals(dense[k]['steady'])
        pred = physics.predict(k)
        seconds = (native[0].predict(bs=b, frame=f, h=h, w=w, sp=sp, layers=r9.MODELS[model][0])
                   if op == 'DIT' else native[1].predict(bs=b, f=f, h=h, w=w, sp=sp))
        for metric, value, field in (('Native_ms', float(seconds)*1000, 'ms'), ('CS_ms', pred['ms'], 'ms'),
                                     ('CS_j', pred['energy_j'], 'energy_j')):
            require(g.positive(value) and g.positive(actual[field]), 'invalid held-out pair')
            errors[metric].append(abs(value / actual[field] - 1) * 100)
    return dict(n=len(held), keys=held, mape_pct={k: statistics.mean(v) for k, v in errors.items()} or None)


def price_inputs(stage, train):
    require(stage['world_size'] == 8 and tuple(sorted(train)) == pilot_keys()[HW + '__' + stage['stage']],
            'wrong pilot for stage')
    native, physics = fit(train)
    table = g.index({key: physics.predict(key) for key in r37.all_keys(stage)})
    model = stage['stage'].split('__')[0]
    prices = g.ga_prices(stage, table, native, r9.MODELS[model][0])
    g.check_native(d.config_for(stage), prices)
    return prices, table, native, physics


def clock_overlays(bundle, table, idle):
    """Keep both GA winners fixed. Optimize each L2 arm against its own Boost DAG."""
    config, pairs = d.preflight(bundle, 8)
    warmed = set()
    for row, record in pairs:
        for arm, layout, field in [('native', 'N', 'l2_sm_mhz'), ('cs', 'F', 'target_sm_mhz')]:
            tasks = record['arms'][arm]['tasks']
            graph = g.r41.graph(row, config['arms'][arm], tasks)
            if row['phase'] == 'warmup':
                warmed.update(t[:3] for t in graph.tasks)
                for task in tasks:
                    task['args'][field] = 0
                continue
            boost, actions = g.sparse_layout(g.r41, graph, layout, table, idle, warmed)
            best = min((a for a in actions if a.seconds <= boost.seconds and a.joules <= boost.joules),
                       key=lambda a: (a.joules, a.seconds, a.writes))
            clocks = g.overlay(g.r41, graph, best, boost)['target_sm_mhz']
            for task in tasks:
                task['args'][field] = clocks[task['name']]
    return bundle

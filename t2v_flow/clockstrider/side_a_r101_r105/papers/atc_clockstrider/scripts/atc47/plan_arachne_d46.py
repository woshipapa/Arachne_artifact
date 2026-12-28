#!/usr/bin/env python3
"""Offline R9 equal-seed GA planner. Retain the actual selected task lists in receipts."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from functools import lru_cache

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'atc48')]
import arachne_d46 as d

r9 = d.r9


def plan(stage, config, scheduler, prices, base=None):
    """Both arms enter exactly R9's seed loop. Never patch GA outputs after selection."""
    contract = config['arms']['native']
    d.require(contract == config['arms']['cs'], 'asymmetric contract')
    convert = scheduler.trace_to_yaml_with_correct_deps
    records = []
    for row in config['plans']:
        inputs, clocks = prices(row)
        with contextlib.redirect_stdout(io.StringIO()) as log, contextlib.redirect_stderr(io.StringIO()):
            trials = r9.paired_search(scheduler, row, contract, inputs)
        d.require('Falling back' not in log.getvalue(), 'upstream topology fallback')
        receipts = {}
        for arm in r9.ARMS:
            best = min(trials[arm], key=lambda t: t['ga_objective_s'])
            tasks = convert(best['trace'])
            for task in tasks:
                args = task['args']
                clip = int(task['name'].split('_r')[1].split('_')[0])
                request = clocks[clip, args['task_type'], args['sp']]
                args['target_sm_mhz'] = request if arm == 'cs' else 0
                # Native L2 uses this same calibrated lookup at its own placement.
                if arm == 'native':
                    args['l2_sm_mhz'] = request
            receipts[arm] = r9.search_receipt(row, contract, inputs[arm], trials[arm], convert,
                                              best['seed'], tasks)
        records.append(dict(iter=row['iter'], source_iter=row['source_iter'], arms=receipts))
    evidence = dict(config_sha256=r9.digest(config), plans=records)
    bundle = dict(stage=stage, receipts=evidence)
    if base is not None:
        bundle['base_sha256'] = r9.digest(base)
    d.validate_block(config, evidence)
    return bundle


def fit_cell(legacy, model, resolution, sweep, world):
    """Use measured per-resolution rows and the legacy residual model on both devices."""
    profile = sweep['models'][model]['stages'][resolution]
    ref = 1980 if world == 8 else 0
    vae = 1650 if world == 8 else 0
    fits = {}
    for op, field, suffix in [('DIT', 'dit_rows', '_scaled'), ('VAE', 'vae_rows', '')]:
        ms = 'ms' + suffix
        joules = 'energy_j' + suffix
        rows = [r for r in profile[field] if not r.get('oom') and float(r.get(ms, 0)) > 0]
        for sp, freq in sorted({(r['sp'], r['freq']) for r in rows}):
            if op == 'VAE' and freq != vae:
                continue
            group = [r for r in rows if r['sp'] == sp and r['freq'] == freq]
            if len(group) < 3:
                continue
            frame = legacy.pd.DataFrame([dict(bs=r['b'], f=r['f'], h=r['h'], w=r['w'],
                                             t_s=r[ms] / 1000, e_j=r.get(joules, 0)) for r in group])
            timing = legacy.LocalHybridPerfModel()
            timing.fit(frame, 't_s')
            energy = None
            if op == 'DIT':
                positive = frame[frame.e_j > 0]
                if positive.empty:
                    continue
                energy = legacy.LocalHybridPerfModel()
                energy.fit(positive, 'e_j')
            fits[op, sp, freq] = timing, energy
    return fits, ref, vae


def price_function(legacy, native, fits, vae_clock, widths, layers, world):
    dit, vae = native

    @lru_cache(None)
    def predict(b, f, h, w, sp):
        ph, pw = (1072, 1936) if h == 1936 else (h, w)
        naive_vae = vae.predict(bs=b, f=f, h=ph, w=pw, sp=sp)
        naive_dit = dit.predict(bs=b, frame=f, h=ph, w=pw, sp=sp, layers=layers)
        freqs = sorted(mhz for op, width, mhz in fits if op == 'DIT' and sp == width)
        dt = {mhz: [float(m.predict_one(b, f, h, w)) for m in fits['DIT', sp, mhz]] for mhz in freqs}
        knee = legacy._select_knee_freq(freqs, lambda mhz: dt[mhz][0], lambda mhz: dt[mhz][1])
        vt = fits['VAE', sp, vae_clock][0].predict_one(b, f, h, w)
        return float(naive_vae), float(naive_dit), float(vt), knee

    def price(row):
        inputs = {arm: [] for arm in r9.ARMS}
        clocks = {}
        for i, ((b, f), dataset) in enumerate(zip(row['clips'], r9.dataset_ids(row), strict=True)):
            costs = {sp: predict(b, f, row['h'], row['w'], sp) for sp in widths}
            floor = min(knee[2] for _, _, _, knee in costs.values())
            for arm in inputs:
                gene = dict(task_id=i, dataset_id=dataset, dit=[], vae=[])
                for sp, (vt, dt, calibrated, (mhz, seconds, joules)) in costs.items():
                    clocks[i, 'DIT', sp] = d.target(world, int(mhz))
                    clocks[i, 'VAE', sp] = d.target(world, vae_clock)
                    if arm == 'cs':
                        vt = calibrated
                        dt = legacy.frequency_aware_effective_cost(seconds, joules, floor, legacy.ALPHA_ENERGY)
                    gene['vae'].append([sp, round(max(0.001, vt), 6)])
                    gene['dit'].append([sp, round(max(0.001, dt), 6)])
                inputs[arm].append(gene)
        return inputs, clocks
    return price


def source(legacy, world, cell, count):
    model, stage = cell.split('__', 1)
    entry = next((s for s in legacy.STAGE_LOGS if s[:2] == (model, stage)), None)
    d.require(entry, 'unknown upstream cell')
    if world == 8:
        _, _, name, res, layers, path, candidates, dedup = entry
    else:
        _, _, path, candidates, dedup = entry
        name, res, layers = legacy.PRED_MAP[model, stage]
    rows = legacy._parse_iters(path, count, dedup, max_tasks=4)
    d.require(len(rows) == count, f'need {count} distinct upstream iterations')
    native = legacy._load_upstream_predictors(name, res)
    sweep = json.loads(legacy.SWEEP_PATH.read_text())
    resolution = next(r for r in ('360p', '720p', '1080p') if r in stage)
    fits, ref, vae_clock = fit_cell(legacy, model, resolution, sweep, world)
    widths = sorted(sp for sp in candidates if sp in native[0].models['forward'] and
                    sp in native[0].models['backward'] and ('DIT', sp, ref) in fits and
                    ('VAE', sp, vae_clock) in fits)
    d.require(widths, 'no jointly calibrated widths')
    stage_input = dict(stage=cell, world_size=world, sps=widths, iters=rows)
    if world == 16:
        legacy._patch_topo(legacy._fit_topo(sweep))
    return stage_input, price_function(legacy, native, fits, vae_clock, widths, layers, world)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--world-size', type=int, choices=(8, 16), required=True)
    parser.add_argument('--cell', required=True)
    parser.add_argument('--warmup-iters', type=int, default=10)
    parser.add_argument('--meas-iters', type=int)
    parser.add_argument('--prefix', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    d.require(not out.exists(), 'use a new plan file')
    base = d.read(args.prefix) if args.prefix else None
    measured = args.meas_iters if args.meas_iters is not None else (10 if args.prefix else 50)
    count = 60 if args.prefix else args.warmup_iters + measured
    # Legacy planner imports select their upstream checkout as the working directory.
    here = os.getcwd()
    try:
        if args.world_size == 8:
            import atc47_step2_ga_replan_8g as legacy
        else:
            import atc48_step2_fit_predictor_and_ga_dags as legacy
        stage, prices = source(legacy, args.world_size, args.cell, count)
        prefix = d.check_prefix(stage, base) if args.prefix else None
        config = d.config_for(stage, args.warmup_iters, measured, prefix)
        bundle = plan(stage, config, legacy.scheduler, prices, base)
        d.preflight(bundle, args.world_size, args.warmup_iters, measured, base)
        d.save(out, bundle)
        print(json.dumps(r9.audit(config, bundle['receipts'])))
    finally:
        os.chdir(here)


if __name__ == '__main__':
    main()

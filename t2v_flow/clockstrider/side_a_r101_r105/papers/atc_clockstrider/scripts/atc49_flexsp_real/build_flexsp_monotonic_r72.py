#!/usr/bin/env python3
"""D54/D57 typical-extrapolation vs sparse-physics monotonic FlexSP, CPU only.

Example: python -IB build_flexsp_monotonic_r72.py --world-size 8 --out NEW_DIR
Dense R44 rows enter only the post-freeze validation/oracle path.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent/'common')]
import build_flexsp_v2_sparse_d55 as d55
import physics_roofline_model_r67 as roof
import monotonic_r72 as core

BASELINE_ANCHORS = (1024, 2048, 4096)
CS_ANCHORS = (1024, 2048, 4096, 16384, 32768)
HELD = {8: (512, 8192, 65536), 16: (512, 8192)}
ARMS = core.ARMS
ALL_ARMS = ARMS + ('N0',)
NOTES = HERE.parents[2]/'icml27_clockstrider/notes'


def fit_physics(rows, world, anchors):
    samples = defaultdict(dict)
    for r in rows:
        s = r['s_full']
        core.require(s in anchors and s not in samples[r['sp'], r['target_sm_mhz']], 'non-anchor/duplicate')
        samples[r['sp'], r['target_sm_mhz']][s] = r
    result = {}
    for key, by_length in samples.items():
        core.require(set(by_length) == set(anchors), 'incomplete physics anchors')
        x = [roof.features(world, *key, s) for s in anchors]
        if math.isclose(x[0][1]/x[0][2], x[-1][1]/x[-1][2]):
            x = [(a, 0., c, d) for a, _, c, d in x]
        result[key] = tuple(roof.relative_nnls(x, [by_length[s][field] for s in anchors])
                            for field in roof.METRICS)
    return result


def calibrate(doc, world, baseline_anchors, cs_anchors):
    core.anchor_sets(baseline_anchors, cs_anchors, HELD[world])
    # The existing validator checks grid integrity; the fit boundary below admits
    # only copied, selected rows. Neither worker receives a dense profile.
    cs_rows, _ = d55.split_profile(doc, cs_anchors, world)
    baseline_rows = {m: [dict(r) for r in rows if r['target_sm_mhz'] == 0 and r['s_full'] in baseline_anchors]
                     for m, rows in cs_rows.items()}
    # Configurable baseline anchors may be different from the CS anchors.
    for m in baseline_rows:
        baseline_rows[m] = [dict(r) for r in doc['models'][m]['rows']
                            if r['target_sm_mhz'] == 0 and r['s_full'] in baseline_anchors]
        core.require(len(baseline_rows[m]) == len(d55.widths(m))*len(baseline_anchors), 'baseline anchor grid')
    native = {m: d55.fit_sparse(rows, baseline_anchors) for m, rows in baseline_rows.items()}
    physics = {m: fit_physics(rows, world, cs_anchors) for m, rows in cs_rows.items()}
    keys = lambda rows: [[r['sp'], r['target_sm_mhz'], r['s_full']] for r in rows]
    return native, physics, dict(baseline_keys={m: keys(r) for m, r in baseline_rows.items()},
                                cs_keys={m: keys(r) for m, r in cs_rows.items()})


def heldout(doc, world, native, physics):
    errors = defaultdict(list)
    for model, spec in doc['models'].items():
        for r in spec['rows']:
            if r['s_full'] not in HELD[world]:
                continue
            key = r['sp'], r['target_sm_mhz']
            cs = roof.point(physics[model], world, *key, r['s_full'])
            methods = [('ClockStrider_all_rungs', cs)]
            if key[1] == 0:
                baseline = tuple(d55.predict(c, r['s_full']) for c in native[model][key])
                methods += [('Baseline_Boost', baseline), ('ClockStrider_Boost', cs)]
            for method, pred in methods:
                pair = tuple(100*abs(p/r[k]-1) for p, k in zip(pred, roof.METRICS))
                for bucket in ('pooled', model, 's='+str(r['s_full'])):
                    errors[method, bucket].append(pair)
    return {method: {bucket: dict(n=len(v), time_pct=math.fsum(t for t, _ in v)/len(v),
                                  energy_pct=math.fsum(e for _, e in v)/len(v))
                     for (m, bucket), v in errors.items() if m == method}
            for method in sorted({m for m, _ in errors})}


def solve(args):
    world, model, lengths, native, physics, balanced = args
    allowed = d55.widths(model)
    parts = d55.partitions(world, allowed)
    # The ONLY input to either upstream baseline is typical Boost timing abc.
    abc = {w: native[w, 0][0] for w in allowed}
    n0 = d55.baseline(lengths, parts, abc, False)
    nd = d55.baseline(lengths, parts, abc, True)

    @lru_cache(None)
    def price(w, slots, f):
        t, e = map(math.fsum, zip(*(roof.point(physics, world, w, f, lengths[i]) for i in slots)))
        return d55.Option(f, w, t, t, e)

    menu = d55.placements(lengths, parts, n0, nd,
                         {(w, i): price(w, (i,), 0).active_ms for w in allowed for i in range(world)})
    def action(layout, clocks=None, score=None):
        clocks = (0,)*len(layout) if clocks is None else clocks
        score = d55.score([price(w, ids, f) for (w, ids), f in zip(layout, clocks)]) if score is None else score
        return dict(layout=layout, clocks=clocks, forecast=score._asdict())
    boosts = [action(p) for p in menu]
    base = action(nd)
    first, _ = core.select(base, boosts, [], energy_guard=.015 if balanced else 0., balanced=balanced)
    s1 = first['Stage1_Plan']['forecast']
    cap = d55.Score(min(base['forecast']['T_ms'], s1['T_ms']),
                    min(base['forecast']['E_j'], s1['E_j']), base['forecast']['B_gpu_s'])
    joint = []
    for p, boost in zip(menu, boosts):
        options = []
        for w, ids in p:
            unlocked = price(w, ids, 0)
            options.append([unlocked] + [o for f in d55.frequencies(world) if f
                           and min(unlocked.active_ms, (o := price(w, ids, f)).active_ms) >= d55.MIN_PHASE])
        picked = d55.picker(options, d55.Score(**boost['forecast']), cap)
        if picked:
            joint.append(action(p, picked[1], picked[0]))
    selected, guard = core.select(base, boosts, joint, energy_guard=.015 if balanced else 0., balanced=balanced)
    selected['N0'] = action(n0)
    guard.update(partitions=len(parts), placements=len(menu), admitted_layouts=len(joint))
    return selected, guard


def materialize(action, source, model, world):
    return d55.materialize((action['layout'], action['clocks'], d55.Score(**action['forecast'])), source, model, world)


def prime_shapes(arms):
    shapes = {(g['sp'], s, tuple(g['ranks'])) for a in arms.values() for g in a['groups'] for s in g['seqs']}
    return [dict(sp=w, s_full=s, ranks=list(r)) for w, s, r in sorted(shapes)]


def build(doc, world, baseline_anchors=BASELINE_ANCHORS, cs_anchors=CS_ANCHORS, workers=1):
    native, physics, fits = calibrate(doc, world, baseline_anchors, cs_anchors)
    cells = d55.traces(world)
    jobs = list(dict.fromkeys((m, tuple(r['batch_seqs']), ds == 'balanced')
                              for (m, ds), rows in cells.items() for r in rows))
    tasks = [(world, m, lengths, native[m], physics[m], balanced) for m, lengths, balanced in jobs]
    if workers == 1:
        frozen = dict(zip(jobs, map(solve, tasks), strict=True))
    else:
        with ProcessPoolExecutor(workers) as pool:
            frozen = dict(zip(jobs, pool.map(solve, tasks, chunksize=2), strict=True))
    # Fitting and every search have completed. Only now construct dense oracles.
    plan = dict(schema='flexsp-monotonic-r72-v1', world_size=world, arms=ALL_ARMS, primary='Base',
                baseline_name='ND_C', baseline_anchors=baseline_anchors, cs_anchors=cs_anchors,
                heldout_lengths=HELD[world], warmup=10, measured=50, scaling_factor=1,
                source_sha256=d55.TAPES[world], upstream_sha256=d55.SOLVER_SHA,
                baseline_contract=dict(upstream='new_dynamic.py:dynamic_strategy', intercept='cost_model.py:17',
                    fit='typical Boost-only quadratic', LPT=False, knots=False, DVFS=False,
                    energy_fit='diagnostic only; never passed to upstream'),
                policy='r72_sparse_roofline_steady_monotonic', lock_delay_ms=0,
                runtime='persistent Rank-0 async apply_delta; transition cost unmodeled in projection',
                stage3_hook=core.hook_config('flexsp', world),
                warning=d55.WARNING if world == 16 else None, models={})
    report = dict(label='[C] CPU frozen-action oracle projection, un-audited', gpu_executed=False,
                  fits=fits, held_out_mape=heldout(doc, world, native, physics),
                  heldout_basis='equal-weight point APE, common heldout lengths; Boost vs Boost, plus CS all-rung separately',
                  energy_baseline='Boost energy quadratic diagnostic; upstream uses time only',
                  cells={}, warning=plan['warning'], online_stage3_gain='unobserved',
                  assumptions=['R44 per-block scaled full-depth costs', '120 W/rank idle model',
                               'zero steady-state clock transition cost; actual writes and feedback unmeasured'])
    official, controls = [], []
    for model in d55.MODELS:
        evaluate = roof.oracle(doc['models'][model]['rows'])
        datasets = {}
        for ds in d55.CORPORA:
            rows = []
            for src in cells[model, ds]:
                actions, guard = frozen[model, tuple(src['batch_seqs']), ds == 'balanced']
                arms = {a: materialize(actions[a], src, model, world) for a in ALL_ARMS}
                for arm in arms.values():
                    arm['oracle'] = roof.reprice(arm['groups'], evaluate, [0]*world, 0, world)._asdict()
                arms['Stage3_ClosedLoop']['closed_loop'] = plan['stage3_hook']
                rows.append(dict(**src, **arms, guard=guard, prime_shapes=prime_shapes(arms)))
            key = model+'/'+ds
            report['cells'][key] = core.summarize(rows)
            datasets[ds] = dict(iters=rows)
            (controls if ds == 'balanced' else official).extend(rows)
        plan['models'][model] = dict(datasets=datasets)
    report['official'] = core.summarize(official)
    report['balanced'] = core.summarize(controls)
    return plan, report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--world-size', type=int, choices=(8,16), required=True)
    ap.add_argument('--profile', type=Path)
    ap.add_argument('--baseline-anchors', type=core.parse_anchors, default=BASELINE_ANCHORS)
    ap.add_argument('--cs-anchors', type=core.parse_anchors, default=CS_ANCHORS)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    core.require(args.workers > 0, 'workers must be positive')
    profile = args.profile or roof.PROFILES[args.world_size]
    plan, report = build(core.read(profile), args.world_size, args.baseline_anchors, args.cs_anchors, args.workers)
    sources = [Path(__file__), Path(d55.__file__), Path(roof.__file__), Path(core.__file__), profile,
               HERE/'flexsp_closed_loop_l2_r68.py', HERE.parent/'common/closed_loop_l2_r68.py']
    sources += [d55.UPSTREAM/name for name in d55.SOLVER_SHA]
    sources += [d55.DATA/name for name in d55.TAPES[args.world_size]]
    report = core.save_bundle(args.out, plan, report, sources)
    print(json.dumps(dict(bundle=str(args.out), held_out_mape={k:v['pooled'] for k,v in report['held_out_mape'].items()},
                          official=report['official']['changes'], balanced=report['balanced']['changes'])))

if __name__ == '__main__':
    main()

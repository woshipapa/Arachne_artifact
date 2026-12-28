#!/usr/bin/env python3
"""CPU-only W16 Arachne builder. Fit inclusive DiT windows in SP1-capable cells."""
from __future__ import annotations

import argparse
from functools import lru_cache, partial
import json
import math
import os
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_arachne_3model_5090_r76 as r76  # noqa: E402

r72, core, require = r76.r72, r76.core, r76.require
LIVE = r76.shared.OUT / 'r83_5090_live.9T7zTPIj'
RETRY = LIVE / 'r76-profile-cogvideox_5b_offload-42a01096d170/profile.jsonl'
BUNDLE = r76.NOTES / '5090_arachne_9of9_bundle_r93'


class Physics(r72.Physics):
    def __init__(self, train, world):
        # R45 blocking copies can wait for producers. At SP1 that wait contains
        # most of the work. Feed NNLS each full window once, without a separate
        # median transfer add-back. Keep R72's phase, watt and energy handling.
        self.inclusive = world == 16 and any(k[4] == 'DIT' and k[7] == 1 for k in train)
        if self.inclusive:
            train = {
                k: {phase: dict(residual_ms=r72.g.totals(p)['ms'], energy_j=p['energy_j'])
                    for phase, p in parts.items()} if k[4] == 'DIT' else parts
                for k, parts in train.items()
            }
        super().__init__(train, world)


def materialize(tasks, physics, world):
    item = r72.materialize(tasks, physics, world)
    if physics.inclusive:
        # Undo just graph_score's idle component, retaining first/steady mixing.
        f = item['forecast']
        f['active_j'] = f['E_j'] - statistics.mean(physics.idle().values()) * f['B_gpu_s']
    return item


def select(base, boost_menu, joint_menu):
    # R91 active-energy sensitivity check. R83 replays the joint placement at
    # Boost too, so a rejected placement must not re-enter through a clock edit.
    _, first = boost_menu
    if ('active_j' in base['forecast'] and
            first['forecast']['active_j'] > base['forecast']['active_j']):
        placement = r72.r9.placement_hash
        native = placement(base['tasks'])
        allowed = [p for p in joint_menu if placement(p['tasks']) == native]
        chosen, guard = core.select(base, [base], allowed)
        guard['rejected_active_energy'] = True
        return chosen, guard
    return core.select(base, boost_menu, joint_menu)


@lru_cache(None)
def adapter(memoize=False):
    # Independent module bindings also in spawned workers. Never mutate R76's
    # cached adapter, the shared R72 fit, or the pinned predictor files.
    a = r76._private(r72)
    original = r76.adapter()
    a.r9, a.d, a.g = original.r9, original.d, original.g
    a.Physics, a.materialize = Physics, materialize
    a.core = r76._private(core)
    a.core.select = select
    if memoize:
        import explore_16h100_sp16_regimes_r82 as cache
        a.g = r76._private(original.g)
        a.g.r9, a.g.d, a.g.planner = original.r9, original.d, original.g.planner
        a.g.cache_fitness = lambda scheduler: cache.memoized(scheduler, {})
    return a


def build_one(job, *, memoize=False):
    name, cell, info = adapter(memoize).build_cell(job)
    info['cpu_offload'] = cell['cpu_offload'] = r76.offload(info['model'], info['resolution'])
    return name, cell, info


def cell_stats(cell):
    """Count deployed DiTs over 10+50 rows. Ratio of sums uses only the 50 measured IDs."""
    rows = cell['rows']
    measured = [row for row in rows if not row['warmup']]
    require(len(rows) == 60 and len(measured) == 50, 'expected 10+50 rows')
    base, s1, s2, _ = r72.ARMS
    stats = {}
    for label, arm in [('nat', base), ('cs', s1), ('s2', s2)]:
        dits = [t for row in rows for t in row[arm]['tasks'] if t['args']['task_type'] == 'DIT']
        require(len(dits) == 240, 'expected 240 DiTs per cell and arm')
        stats[label + '_sp1'] = sum(t['args']['sp'] == 1 for t in dits)
        stats[label + '_x'] = sum(min(t['gpus']) < 8 <= max(t['gpus']) for t in dits)
    for metric, label in [('T_ms', 'dT_pct'), ('E_j', 'dE_pct')]:
        b, c = (math.fsum(row[a]['forecast'][metric] for row in measured) for a in (base, s1))
        require(math.isfinite(b) and math.isfinite(c) and min(b, c) > 0, 'invalid forecast')
        stats[label] = 100 * (c / b - 1)
    return stats


def sanity(name, stats):
    # Reject dominance and implausible gains. A real abstention (0%) is valid.
    for field in ('cs_sp1', 's2_sp1'):
        require(stats[field] <= 80, f'{name}: {field} exceeds one third of DiTs')
    for field in ('dT_pct', 'dE_pct'):
        require(-25 <= stats[field] <= 0, f'{name}: implausible S1 {field}={stats[field]:.3f}')


def check(directory):
    plan = r76.check(directory)  # hashes, sources, full D46/FLOP_r, Boost Base and R72 guards
    results = {}
    for name, cell in plan['cells'].items():
        stats = cell_stats(cell)
        sanity(name, stats)
        longest = max(r72.anchor_design(cell['stage'], cell['resolution'])['cs_frames'])
        for row, receipt in zip(cell['rows'], cell['receipts']['plans'], strict=True):
            base = row['Base']
            require(base['tasks'] == receipt['arms']['native']['tasks'], 'Base placement drift')
            if 1 in cell['stage']['sps']:
                require(0 < row['Stage1_Plan']['forecast']['active_j'] <= base['forecast']['active_j'],
                        f'{name}: active energy regression')
                for arm in r72.ARMS[1:3]:
                    for t in row[arm]['tasks']:
                        if t['args']['task_type'] == 'DIT' and t['args']['sp'] == 1:
                            require(int(t['name'].split('_')[1]) < longest, f'{name}: longest clip on SP1')
        results[name] = stats
    return dict(r76.shared.verify_matrix(plan, 16), FLOP_r='1.0000', cells=results, gpu_executed=False)


def build(extra, out, workers, *, memoize=False):
    out = r76.shared.output(out)
    require(not out.exists() and workers > 0, 'need a fresh directory and positive workers')
    doc, data, paths = r76.audit(extra)
    require(not doc['groups'], f"missing sparse knots: {doc['totals']['union']}")
    os.environ['GA_NUM_CORES'] = '1'
    builder = r76._private(r72)
    builder.g = r76.adapter().g
    builder.load_profiles = lambda paths, world: (data, doc)
    builder.build_cell = partial(build_one, memoize=memoize)
    plan, report, sources = builder.build(paths, world=16, workers=workers)
    report['r76'] = r76.shared.verify_matrix(plan, 16)
    report['r93'] = dict(inclusive_dit='W16 SP1-capable cells', memoize=memoize,
                         placement_guard='Boost active J <= Base in repriced cells')
    modules = [r76, r76.shared, r72, core, r72.sparse, r72.g, r72.g.planner, r72.r9,
               r72.d, r76.r45, r76.r61, r72.feedback]
    sources.extend(module.__file__ for module in modules)
    sources.extend([__file__, HERE.parent / 'common/closed_loop_l2_r68.py'])
    if memoize:
        sources.append(HERE.parent / 'common/explore_16h100_sp16_regimes_r82.py')
    sources.extend(r72.sparse.UPSTREAM / 't2v_flow' / name for name in r72.sparse.UPSTREAM_SHA)
    core.save_bundle(out, plan, report, sources)
    return dict(check(out), bundle=str(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument('--build', action='store_true')
    mode.add_argument('--check', type=Path, nargs='?', const=BUNDLE, metavar='BUNDLE')
    ap.add_argument('--profiles', type=Path, nargs='+', default=[RETRY], help='additional R45 receipts')
    ap.add_argument('--out', type=Path, default=BUNDLE)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--memoize', action='store_true', help='reuse R82 two-host fitness subproblems')
    args = ap.parse_args(argv)
    result = check(args.check) if args.check else build(
        args.profiles, args.out, args.workers, memoize=args.memoize)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""R58. Offline R45 -> R37 DP4 -> equal-seed D46 -> sparse R41 U1/U4.

Only --execute (called by the emitted, gated launch.sh) imports the replay worker.
A forecast YAML can be audited on CPU even when R37 exact admission is blocked.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import lru_cache
from importlib import util
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arachne_clockstrider_v2_u1_u4 as r41  # noqa: E402
import generate_hunyuan_aligned_arachne_d46_r37 as r37  # noqa: E402
import plan_arachne_d46 as planner  # noqa: E402
import profile_arachne_stratified_r45 as r45  # noqa: E402

d, r9 = r41.d46, r41.d46.r9
require, sha = r45.require, r45.sha
ROOT = r45.R37
MANIFEST = ROOT / 'manifest.json'
IDLE = r41.H / 'h100_atc42e_rl_phase_dvfs_cal_176.json'
ARMS = ('Native', 'L1', 'L2', 'sequential', 'native_cap', 'pooled_25pct')
FIT = 'r58-linear-frame-matched-anchor-v1'
MISSING, OOM, READY = 'BLOCKED_MISSING_CAL', 'BLOCKED_OOM', 'READY'


def digest(path):
    return sha(path.read_bytes())


def replay_hashes():
    paths = [Path(m.__file__) for m in (d, r9, d.v4, r41, r37, planner, r45)]
    paths += [HERE/'arachne_d46_worker.py', HERE/'arachne_d46_models.py']
    return {p.name: digest(p) for p in paths}


def write(path, obj):
    # JSON is the YAML subset consumed by the stock R16 preflight.
    with path.open('x') as stream:
        json.dump(obj, stream, sort_keys=True, allow_nan=False, separators=(',', ':'))
        stream.write('\n')
    return digest(path)


def trace(manifest, cell):
    hw, model, name = cell.split('__')
    spec = manifest['cells'][cell]
    stage = r45.checked_file(ROOT, manifest, spec['trace'])
    widths = r37.WIDTHS[model]
    require(stage['stage'] == model + '__' + name and stage['world_size'] == r45.PLATFORMS[hw]
            and stage['sps'] == spec['sps'] == widths and manifest['seeds'] == list(r9.SEEDS)
            and spec['arm_sps'] == {arm: widths for arm in r45.ARMS}, 'T35: asymmetric domain or seeds')
    rows = stage['iters']
    require(len(rows) == len({row['iter'] for row in rows}) == 60, 'need 60 distinct source iterations')
    for row in rows:
        r45.validate_hw(r45.STAGE_NAMES[name], row['h'], row['w'])
        require(len(row['clips']) == 4, 'expected DP4')
    if spec['r16_supported']:
        require(r9.digest(d.config_for(stage)) == spec['config_sha256'], 'R9 config drift')
    return stage


def key_dict(key):
    return dict(zip(r45.KEY, key, strict=True))


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def window(records, samples, activation, gradient, first=False):
    """Split the longest rank's *inclusive* wall time. Sum joules across ranks."""
    counters = []
    for rank in records:
        require(positive(rank['energy_mj']) and positive(rank['window_ms']), 'invalid energy/time')
        times = {}
        for direction, enabled in [('activation_d2h', activation), ('activation_h2d', activation),
                                   ('gradient_d2h', gradient), ('cpu_add', gradient and not first)]:
            stat = rank['pcie'][direction]
            if first and direction == 'cpu_add' and stat == dict(bytes=0, calls=0, ms=0):
                continue
            if enabled:
                require(stat and all(positive(stat[k]) for k in ('bytes', 'ms', 'calls')), 'missing PCIe evidence')
                times[direction + '_ms'] = stat['ms'] / samples
            else:
                require(stat is None, 'unexpected PCIe counter')
        times['residual_ms'] = rank['window_ms'] / samples - math.fsum(times.values())
        require(positive(times['residual_ms']), 'PCIe counters exceed window')
        counters.append(times)
    slow = max(range(len(records)), key=lambda i: records[i]['window_ms'])
    return dict(counters[slow], energy_j=math.fsum(r['energy_mj'] for r in records) / (1000 * samples))


def measurement(row):
    records = row['rank_records']
    require(row['kind'] == 'measured_knot' and row['status'] == 'ok' and row['oom'] is False,
            'failed knot')
    require(type(row['samples']) is int and row['samples'] > 0 and records, 'invalid samples')
    grad = row['gradient_offload']
    for rec in records:
        require(rec['status'] == 'ok' and rec['oom'] is False and rec['clock_ack'] is True
                and rec['gradient_offload'] is grad and rec['samples'] == row['samples']
                and positive(rec['observed_mhz']) and positive(rec['nvml_used_snapshot_bytes'])
                and positive(rec['capacity_bytes']), 'invalid rank or clock')
    audit = r45.receipt(row, records)
    require(audit['status'] == 'ok' and audit['within_memory_guard'] is True
            and row['within_memory_guard'] is True, 'invalid_window or 95% guard')
    for field in ('ms', 'energy_j', 'peak_reserved_bytes', 'peak_allocated_bytes'):
        require(positive(row[field]) and math.isclose(row[field], audit[field]), 'inconsistent ' + field)
    values = dict(steady=window(records, row['samples'], row['cpu_offload'], grad))
    if grad:
        values['first'] = window([r['first_call'] for r in records], 1, row['cpu_offload'], True, True)
    return values


def read_profiles(paths, manifest, hw, offload=False):
    """Keep successful rows from partial runs for [C] only. Never mix execution modes."""
    world = r45.PLATFORMS[hw]
    device = manifest['devices'][hw]
    tags = {op: r45.mode_tags(device['mode'], op, offload) for op in ('DIT', 'VAE')}
    valid, rejected, runs = {}, {}, []
    allowed = {key for model in r45.MODELS for name in r45.STAGE_NAMES
               for key in r37.all_keys(trace(manifest, f'{hw}__{model}__{name}'))}
    for path in paths:
        raw = path.read_bytes()
        events = [json.loads(line) for line in raw.splitlines() if line.strip()]
        require(events, f'empty stream: {path}')
        header = events.pop(0)
        require(header['kind'] == 'run_header' and header['schema'] == 'arachne-r45-v1'
                and header['hardware'] == hw and header['world'] == world
                and header['manifest_sha256'] == digest(MANIFEST)
                and header['contract_sha256'] == manifest['contract_sha256'] and header['tags'] == tags
                and header['gradient_policy'] == 'R16' and header['arms'] == list(r45.ARMS)
                and re.fullmatch('[0-9a-f]{64}', header['script_sha256']), 'R45 header, platform or mode mismatch')
        models = header['arm_sps']
        require(models and all(m in r45.MODELS and models[m] == r37.WIDTHS[m] for m in models), 'T35 header')
        end = events.pop() if events and events[-1]['kind'] == 'run_end' else {}
        expected = header['budget']['knots']
        complete = end.get('complete') is True and end.get('reset_ack') is True and expected == len(events)
        run = dict(path=str(path), sha256=sha(raw), script_sha256=header['script_sha256'],
                   design=header['design'], expected=expected, rows=len(events), trailer=end, usable=complete)
        runs.append(run)
        for n, row in enumerate(events, 2):
            key = tuple(row[k] for k in r45.KEY)
            model, res, h, w, op, b, f, sp, mhz = key
            r45.validate_hw(res, h, w)
            require(key in allowed, f'key outside R37 trace or T35 domain: {key}')
            require(key not in valid and key not in rejected, f'duplicate calibration {key}')
            require(model in models and op in tags and sp in models[model] and mhz in r37.grid(world, op)
                    and row['hardware'] == hw and row['world'] == world and all(row[k] == v for k, v in tags[op].items())
                    and row['target_mhz'] == d.target(world, mhz)
                    and row['gradient_offload'] is (op == 'DIT' and r45.gradient_offload(world, model))
                    and row['gradient_mode'] == (('micro_grad_buffer' if world == 8 else 'post_accumulate_hooks')
                                                 if op == 'DIT' else 'none'), f'T35 or mode mismatch: {key}')
            require(all(type(x) is int for x in (b, f, sp, mhz)) and b > 0 and f > 0,
                    'invalid calibration key')
            source = dict(stream=len(runs)-1, line=n, ranks=row['ranks'], concurrent_lanes=row['concurrent_lanes'])
            records = row.get('rank_records', [])
            oom = (row.get('oom') or row.get('status') == 'oom' or row['kind'] == 'oom'
                   or any(r.get('oom') or r.get('status') == 'oom' for r in records))
            unsafe = row.get('within_memory_guard') is False or any(
                positive(r.get('capacity_bytes')) and max(r.get('peak_reserved_bytes') or 0,
                r.get('nvml_used_snapshot_bytes') or 0) > .95 * r['capacity_bytes'] for r in records)
            try:
                require(not oom and not unsafe, 'unsafe memory')
                require(row['kind'] == 'measured_knot' and row['status'] == 'ok', row.get('status', row['kind']))
                require(tuple(row['ranks']) in r45.lanes(world, sp) and 1 <= row['concurrent_lanes'] <= world // sp,
                        'bad lane')
                valid[key] = dict(parts=measurement(row), source=source)
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                reason = 'oom' if oom else 'memory_guard' if unsafe else str(exc)
                rejected[key] = dict(reason=reason, source=source)
                run['usable'] = False
    return valid, rejected, runs


def totals(parts):
    return dict(ms=math.fsum(x for k, x in parts.items() if k.endswith('_ms')), energy_j=parts['energy_j'])


def combine(points, fn):
    """Fit residual, each blocking transfer, CPU add and joules independently."""
    return {phase: {name: fn(*(p[phase][name] for p in points)) for name in terms}
            for phase, terms in points[0].items()}


class Fit:
    def __init__(self, stage, valid, rejected):
        keys = list(r37.all_keys(stage))
        self.keys = keys
        self.direct = {k: valid[k] for k in keys if k in valid}
        self.bad = {k: rejected[k] for k in keys if k in rejected}
        self.boundaries = [k for k, v in self.bad.items() if v['reason'] in ('oom', 'memory_guard')]
        self.boost = r37.GRIDS[stage['world_size']][0]
        self.lines = defaultdict(list)
        for k in self.direct:
            if not self.unsafe(k):
                self.lines[k[:6]+k[7:]].append(k)
        self.holdout = []
        for line in self.lines.values():
            line.sort()
            for lo, key, hi in zip(line, line[1:], line[2:]):
                fit = self.linear(lo, key, hi)
                actual = totals(self.direct[key]['parts']['steady'])
                pred = totals(fit['parts']['steady'])
                self.holdout.append(dict(key=key, sources=[lo, hi],
                                         **{k+'_ape_pct': abs(r41.delta(pred[k], actual[k])) for k in actual}))

    def unsafe(self, key):
        # A failed shape vetoes the dominated B,F orthant for that op and SP at every clock.
        return any(k[:5] == key[:5] and k[7] == key[7] and key[5] >= k[5] and key[6] >= k[6]
                   for k in self.boundaries)

    def linear(self, lo, key, hi):
        t = (key[6] - lo[6]) / (hi[6] - lo[6])
        return dict(method='frame_linear', sources=[lo, hi], weight=t,
                    parts=combine([self.direct[k]['parts'] for k in (lo, hi)], lambda a, b: a + t * (b-a)))

    def bracket(self, key):
        if self.unsafe(key) or key in self.bad:
            return None
        if key in self.direct:
            return dict(method='observed', sources=[key], parts=self.direct[key]['parts'])
        line = self.lines[key[:6]+key[7:]]
        for lo, hi in zip(line, line[1:]):
            if lo < key < hi:
                return self.linear(lo, key, hi)
        return None

    def anchor(self, key):
        # Exploratory separable main effects only. No cross-B borrowing, no extra MHz,
        # no width x clock interaction and no extension past the measured frame range.
        model, res, _, _, _, _, f, sp, mhz = key
        primary = 3 if model == 'cogvideox_5b' else 4
        frames = r45.STAGES[res][2]
        anchor = frames[(len(frames)-1)//2]
        base = self.bracket(key[:6] + (f, primary, self.boost))
        ref = key[:6] + (anchor, primary, self.boost)
        width = key[:6] + (anchor, sp, self.boost)
        clock = key[:6] + (anchor, primary, mhz)
        knots = (ref, width, clock)
        if not base or any(k not in self.direct or self.unsafe(k) for k in knots):
            return None
        parts = combine([base['parts']] + [self.direct[k]['parts'] for k in knots],
                        lambda x, r, w, c: x * (w/r) * (c/r))
        return dict(method='separable_anchor', sources=base['sources'] + list(knots), parts=parts,
                    weight=base.get('weight'))

    def predict(self, key):
        if self.unsafe(key):
            return dict(provenance='missing', reason='OOM_boundary')
        if key in self.bad:
            return dict(provenance='missing', reason=self.bad[key]['reason'])
        fit = self.bracket(key) or self.anchor(key)
        if not fit:
            return dict(provenance='missing', reason='no_matched_support')
        provenance = 'direct' if key in self.direct else 'interpolated'
        if provenance == 'direct':
            fit['source'] = self.direct[key]['source']
        return dict(provenance=provenance, **fit, **totals(fit['parts']['steady']))

    def report(self):
        prices = {key: self.predict(key) for key in self.keys}
        counts = Counter(x['provenance'] for x in prices.values())
        report = dict(fit=FIT, label='[C]', key_fields=r45.KEY, counts=counts, holdout=self.holdout,
                      boundaries=self.boundaries, rejected=[dict(key=k, **v) for k, v in self.bad.items()],
                      costs=[dict(**key_dict(k), **v) for k, v in prices.items()])
        return prices, report


def index(prices):
    by_task = defaultdict(dict)
    for (_, _, h, w, op, b, f, sp, mhz), p in prices.items():
        if p['provenance'] != 'missing':
            by_task[op, sp, (b, f, h, w)][mhz] = p
    return by_task


def ga_prices(stage, table, native, layers):
    """Use upstream Native prices and the ATC47 effective-duration objective for CS."""
    dit, vae = native
    world = stage['world_size']
    peak = r37.GRIDS[world][0]

    @lru_cache(None)
    def options(op, q):
        b, f, h, w = q
        result = []
        for sp in stage['sps']:
            if op == 'DIT':
                upstream = dit.predict(bs=b, frame=f, h=h, w=w, sp=sp, layers=layers)
            else:
                upstream = vae.predict(bs=b, f=f, h=h, w=w, sp=sp)
            menu = table[op, sp, q]
            # EDP knee across available rungs, then ATC47's SP energy weight.
            require(peak in menu, 'missing Boost price in GA')
            freq = min(menu, key=lambda m: menu[m]['ms'] * menu[m]['energy_j'])
            result.append((sp, float(upstream), freq, menu[freq]))
        floor = min(p['energy_j'] for _, _, _, p in result)
        return [(sp, upstream, d.target(world, freq), (p['ms']/1000) * (p['energy_j']/floor)**.05)
                for sp, upstream, freq, p in result]

    def price(row):
        genes, clocks = {arm: [] for arm in r9.ARMS}, {}
        for i, (clip, ident) in enumerate(zip(row['clips'], r9.dataset_ids(row), strict=True)):
            for arm in genes:
                genes[arm].append(dict(task_id=i, dataset_id=ident, dit=[], vae=[]))
            for op in ('DIT', 'VAE'):
                for sp, upstream, freq, cost in options(op, (*clip, row['h'], row['w'])):
                    genes['native'][i][op.lower()].append([sp, upstream])
                    genes['cs'][i][op.lower()].append([sp, cost])
                    clocks[i, op, sp] = freq
        return genes, clocks
    return price


@lru_cache(None)
def legacy_planner(world):
    if world == 8:
        import atc47_step2_ga_replan_8g as legacy
    else:
        import atc48_step2_fit_predictor_and_ga_dags as legacy
        legacy._patch_topo(legacy._fit_topo(d.read(legacy.SWEEP_PATH)))
    return legacy


@contextmanager
def cache_fitness(scheduler):
    """Memoize only deterministic makespans, local to one platform and price pair.

    The stock GA still draws every chromosome and produces every final trace.
    R9 deep-copies genes on every seed, so compare by value once per GA call.
    """
    original = scheduler.evaluate_chromosome_wrapper
    last = None
    cache = {}
    def evaluate(chromosome, tasks, world, topo, enabled):
        nonlocal last, cache
        if last is None or tasks is not last[0]:
            key = (tasks, world, enabled)
            # Retain both arms for all eight seeds, then discard on a new row.
            if last is None or last[0][0]['dataset_id'] != tasks[0]['dataset_id'] or len(cache) > 2:
                cache.clear()
            last = key
            evaluate.values = cache.setdefault(r9.digest(key), {})
        chrom = tuple(chromosome)
        if chrom not in evaluate.values:
            evaluate.values[chrom] = original(chromosome, tasks, world, topo, enabled)
        return evaluate.values[chrom]
    scheduler.evaluate_chromosome_wrapper = evaluate
    try:
        yield
    finally:
        scheduler.evaluate_chromosome_wrapper = original


class NativePriceError(ValueError):
    """A nonpositive upstream price cannot enter the R9 search space."""


def check_native(config, prices):
    invalid = {}
    for row in config['plans']:
        genes, _ = prices(row)
        for clip, gene in zip(row['clips'], genes['native'], strict=True):
            for op in ('dit', 'vae'):
                for sp, value in gene[op]:
                    if not positive(value):
                        invalid[(*clip, op, sp)] = repr(value)
    if invalid:
        raise NativePriceError([dict(b=b, f=f, op=op, sp=sp, seconds=value)
                                for (b, f, op, sp), value in invalid.items()])


def reuse_placements(path, stage, prices):
    """Reuse only paired R9 trials, never old arm decisions, clocks or predictions."""
    prior = d.read(path)
    require(prior['schema'] == 'arachne-r58-v1' and prior['stage'] == stage, 'unmatched cached stage')
    _, pairs = d.preflight(prior, stage['world_size'])
    for row, record in pairs:
        inputs, _ = prices(row)
        for arm in r9.ARMS:
            require(inputs[arm] == record['arms'][arm]['tasks_in'], 'cached GA price drift')
    return dict(stage=stage, receipts=prior['receipts'])


def placements(stage, table, reuse=None):
    world = stage['world_size']
    model, name = stage['stage'].split('__')
    # ATC47/48 refer to the F57 comparator predictor as Stage3_1080p.
    if model != r37.HY:
        name = name.removesuffix('_F57')
    saved = Path.cwd()
    try:
        legacy = legacy_planner(world)
        os.chdir(legacy.ARACHNE_ROOT)
        if world == 8:
            params = next(e[2:5] for e in legacy.STAGE_LOGS if e[:2] == (model, name))
        else:
            params = legacy.PRED_MAP[model, name]
        predictor = legacy._load_upstream_predictors(*params[:2])
        prices = ga_prices(stage, table, predictor, params[2])
        config = d.config_for(stage)
        check_native(config, prices)
        if reuse is not None:
            return reuse_placements(reuse, stage, prices)
        with cache_fitness(legacy.scheduler):
            return planner.plan(stage, config, legacy.scheduler, prices)
    finally:
        os.chdir(saved)


@lru_cache(None)
def solver(world):
    if world == 8:
        return r41
    # Isolate R41's world-dependent Graph and Action checks from the H100 module.
    require(world == 16, 'unsupported world')
    spec = util.spec_from_file_location('_r58_r41_16', r41.__file__)
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.WORLD = world
    return module


def phase_cost(p, first_fraction):
    if not first_fraction or 'first' not in p['parts']:
        return p['ms']/1000, p['energy_j']
    first = totals(p['parts']['first'])
    # Synchronized gang time. Mixed first/add lanes use the slower of the two
    # windows and a rank-weighted share of the measured gang joules.
    ms = first['ms'] if first_fraction == 1 else max(first['ms'], p['ms'])
    return ms/1000, first_fraction*first['energy_j'] + (1-first_fraction)*p['energy_j']


def sparse_layout(engine, graph, layout, table, idle, warmed):
    """Build R41 Actions over D46-executable requests. No invented rungs or tail parks."""
    peak = r37.GRIDS[engine.WORLD][0]
    options, seen = [], set()
    for op, sp, q, ranks in graph.tasks:
        first = len(set(ranks) - seen) / sp
        if op == 'DIT':
            seen.update(ranks)
        choices = table[op, sp, q]
        boost = phase_cost(choices[peak], first)
        # R16 never admits a phase without a matching Boost warmup. Its live
        # observed-duration check still applies independently during replay.
        enabled = (op, sp, q) in warmed and d.v4.admit_phase(1000*boost[0], 15.)
        options.append({freq: phase_cost(p, first) for freq, p in choices.items() if freq == peak or enabled})

    def score(freqs):
        starts, ends = [], []
        active = energy = sync = handoff = tail = 0.
        for i, parents in enumerate(graph.parents):
            seconds, joules = options[i][freqs[i]]
            starts.append(max((ends[j] for j in parents), default=0.))
            ends.append(starts[i] + seconds)
            active += graph.tasks[i][1]*seconds
            energy += joules
        wall = max(ends)
        requests = []
        for chain in graph.chains:
            last, clock = 0., peak
            requests.append(tuple(d.target(engine.WORLD, freqs[i]) for i in chain))
            for i in chain:
                dep = max((ends[j] for j in graph.dependencies[i]), default=0.)
                handoff += max(0., dep-last)
                sync += max(0., starts[i]-max(last, dep))
                energy += (starts[i]-last)*idle[clock]
                last, clock = ends[i], freqs[i]
            tail += wall-last
            energy += (wall-last)*idle[clock]
        slack = [wall-t for t in ends]
        for i in reversed(range(len(ends))):
            for j in graph.parents[i]:
                slack[j] = min(slack[j], slack[i]+starts[i]-ends[j])
        bubble = engine.Bubble(sync, handoff, tail, 0., active)
        zero = all(slack[i] <= .01 for i, task in enumerate(graph.tasks) if task[0] == 'DIT')
        return engine.Action(layout, wall, energy, bubble, graph.signature, tuple(requests), zero_slack=zero), slack

    best, slack = score((peak,)*len(options))
    actions = [best]
    for freqs in product(*options):
        if all(f == peak for f in freqs):
            continue
        candidate, final = score(freqs)
        for i, f in enumerate(freqs):
            if f == peak or graph.tasks[i][0] == 'VAE' or min(slack[i], final[i]) > .01:
                continue
            t, e = options[i][f]
            t0, e0 = options[i][peak]
            if f == 1350 or not (t < t0 or (t <= 1.002*t0 and e <= .96*e0)):
                break
        else:
            actions.append(candidate)
    return best, actions


def choose(engine, menus):
    # Windows reset at the warmup boundary. The last two IDs are their own pool.
    def solve(mode):
        return engine.paired(menus[:10], mode) + engine.paired(menus[10:], mode)
    seq, cap = solve(engine.SEQ), solve(engine.CAP)
    require(all(a.joules <= s.joules for a, s in zip(cap, seq, strict=True)), 'U1 energy regression')
    l2 = tuple(min((a for a in m.actions if a.layout == 'N' and a.seconds <= m.native.seconds + engine.EPS
                    and a.joules <= m.native.joules), key=lambda a: (a.joules, a.seconds, a.writes)) for m in menus)
    return dict(Native=tuple(m.native for m in menus), L1=tuple(m.cs_peak for m in menus), L2=l2,
                sequential=seq, native_cap=cap, pooled_25pct=solve(engine.POOL))


def metrics(actions, native, world):
    """D49 measured-ID means. Shares are ratios of sums, signed changes are opt-base."""
    n = len(actions)
    t, e, b = r41.totals(actions)
    t0, e0, b0 = r41.totals(native)
    terms = {k: math.fsum(getattr(a.bubble, k) for a in actions)/n for k in vars(actions[0].bubble)}
    require(math.isclose(sum(terms.values()), world*t/n), 'D49 rank-time conservation')
    return dict(label='[C]', n=n, T_s=t/n, E_j=e/n, B_gpu_s=b/n, bubble_frac=b/(world*t), **terms,
                delta_T_pct=r41.delta(t, t0), delta_E_pct=r41.delta(e, e0), delta_B_gpu_s=(b-b0)/n,
                delta_B_pct=r41.delta(b, b0), delta_bubble_frac_pp=100*(b/t-b0/t0)/world,
                triple_win=t <= t0 and e < e0 and b <= b0, observed_active_timers='unobserved')


def overlay(engine, graph, action, native):
    dispatch = engine.prepare_dispatch(action, native, applied=(0,)*engine.WORLD)
    require(not dispatch['blocked'] and not action.parks, 'cannot dispatch this action')
    clocks = {}
    for chain, reqs in zip(graph.chains, action.requests, strict=True):
        for i, mhz in zip(chain, reqs, strict=True):
            name = graph.signature[1][i][0]
            require(clocks.setdefault(name, mhz) == mhz, 'inconsistent gang clock')
    forecast = action.metrics(native)
    forecast['delta_bubble_frac_pp'] = forecast.pop('delta_B_pp')
    return dict(layout=dispatch['layout'], u4=dispatch['reason'], target_sm_mhz=clocks,
                writes=action.writes, forecast=dict(label='[C]', **forecast))


def optimize(bundle, table, idle):
    world = bundle['stage']['world_size']
    engine = solver(world)
    config, pairs = d.preflight(bundle, world)
    graphs, menus, warmed = [], [], set()
    for row, record in pairs:
        n, f = [engine.graph(row, config['arms'][arm], record['arms'][arm]['tasks']) for arm in r9.ARMS]
        require(n.signature[0] == f.signature[0], 'T35 mismatched graphs')
        graphs.append({'N': n, 'F': f})
        native, left = sparse_layout(engine, n, 'N', table, idle, warmed)
        peak, right = sparse_layout(engine, f, 'F', table, idle, warmed)
        menus.append(engine.Menu(native, peak, tuple(left+right)))
        if row['phase'] == 'warmup':
            warmed.update(task[:3] for g in (n, f) for task in g.tasks)
    selected = choose(engine, menus)
    for i, (_, record) in enumerate(pairs):
        record['policies'] = {}
        for arm, actions in selected.items():
            a = actions[i]
            record['policies'][arm] = overlay(engine, graphs[i][a.layout], a, menus[i].native)
    bundle['forecasts'] = {}
    for arm, actions in selected.items():
        measured = actions[10:]
        summary = metrics(measured, selected['Native'][10:], world)
        summary['placement_changes_vs_sequential'] = sum(
            a.signature != s.signature for a, s in zip(measured, selected['sequential'][10:], strict=True))
        summary['requested_dvfs_iters'] = sum(bool(a.writes) for a in measured)
        bundle['forecasts'][arm] = summary
    return bundle


def schedule(pairs):
    for row, record in pairs:
        policies = record['policies']
        require(set(policies) == set(ARMS), 'incomplete R58 policies')
        for arm in (ARMS if row['iter'] % 2 == 0 else reversed(ARMS)):
            policy = policies[arm]
            layout, clocks = policy['layout'], policy['target_sm_mhz']
            source = record['arms'][{'N': 'native', 'F': 'cs'}[layout]]
            tasks = source['tasks']
            require(set(clocks) == {t['name'] for t in tasks}, 'incomplete task overlay')
            require(arm not in ('Native', 'L2') or layout == 'N', 'wrong baseline layout')
            if arm in ('Native', 'L1') or policy['u4'].startswith('REUSE'):
                require(not any(clocks.values()), 'unexpected clock action')
            if policy['u4'].startswith('REUSE'):
                require(layout == 'N', 'U4 must reuse Native')
            require((policy['u4'] == 'APPLY_CLOCK_PLAN') == bool(policy['writes']) == any(clocks.values()),
                    'U4 request mismatch')
            world = source['contract']['ga']['total_gpus']
            for t in tasks:
                legal = r37.grid(world, t['args']['task_type'])
                require(clocks[t['name']] in {d.target(world, f) for f in legal}, 'unpriced clock request')
            actual = [{**t, 'args': {**t['args'], 'target_sm_mhz': clocks[t['name']]}} for t in tasks]
            require(r9.placement_hash(actual) == r9.placement_hash(tasks), 'changed GA placement')
            d.checked_dag(row, source['contract'], actual, 'native' if arm == 'Native' else 'cs')
            yield row, arm, actual, any(clocks.values())


@contextmanager
def replay_adapter():
    # The unmodified R16 executor calls these two hooks in both dry_run and replay.
    old = d.ARMS, d.schedule
    d.ARMS, d.schedule = ARMS, schedule
    try:
        yield
    finally:
        d.ARMS, d.schedule = old


def verify(bundle, stage):
    require(bundle['stage'] == stage, 'wrong R37 trace')
    config, pairs = d.preflight(bundle, stage['world_size'])
    with replay_adapter():
        proof = d.dry_run(config, pairs)
    require(proof['counts'] == {arm: dict(warmup=10, measure=50) for arm in ARMS}
            and proof['FLOP_r'] == '1.0000', 'R58 dry run failed')
    return config, pairs, proof


def idle_watts(world, supplied):
    if supplied is not None:
        data = d.read(supplied)
        require(data['hardware'] == r37.DEVICES[world], 'wrong idle platform')
        watts = {int(k): v for k, v in data['watts_per_rank'].items()}
        path = supplied
    elif world == 8:
        path = IDLE
        rows = d.read(path)['phases']['rl_idle_park']
        watts = {f: statistics.median(r['avg_power_w'] for r in rows if r['mhz'] == f)/8
                 for f in r37.GRIDS[world]}
    else:
        return None, None
    require(all(positive(watts.get(f)) for f in r37.GRIDS[world]), 'incomplete idle calibration')
    return watts, dict(path=str(path), sha256=digest(path), watts_per_rank=watts)


def build_cell(args):
    cell, manifest, valid, bad, runs, idle, out, reuse = args
    stage = trace(manifest, cell)
    spec = manifest['cells'][cell]
    prices, report = Fit(stage, valid, bad).report()
    require(len(prices) == spec['required'], 'R37 inventory cardinality')
    price_name = cell + '.costs.json'
    hashes = {price_name: write(out / price_name, report)}
    gaps = [k for k, v in prices.items() if v['provenance'] != 'direct']
    streams = {p['source']['stream'] for p in report['costs'] if p['provenance'] == 'direct'}
    reasons = []
    if report['boundaries']:
        reasons.append('OOM or memory guard')
    if gaps:
        reasons.append('R37 requires all direct keys')
    if not all(runs[i]['usable'] for i in streams):
        reasons.append('incomplete stream or failed reset')
    if idle is None:
        reasons.append('need platform idle watts')
    if not spec['r16_supported']:
        reasons.append(spec['blocker'])
    status = OOM if report['boundaries'] else MISSING if reasons else READY
    info = dict(status=status, reasons=reasons, costs=price_name, counts=report['counts'],
                holdout_n=len(report['holdout']), trace_sha256=manifest['files'][spec['trace']],
                sps=stage['sps'], t35_mismatches=0, plan=None, forecast_yaml=None)
    peak = r37.GRIDS[stage['world_size']][0]
    missing_peak = sum(k[-1] == peak and p['provenance'] == 'missing' for k, p in prices.items())
    info['missing_boost'] = missing_peak
    if not missing_peak and not report['boundaries'] and idle and spec['r16_supported']:
        table = index(prices)
        # Only reuse blocked forecasts. A launchable bundle always gets a fresh search.
        cached = reuse / (cell + '.forecast.yaml') if reuse and status != READY else None
        try:
            if cached and cached.is_file():
                info['reused_trials_sha256'] = digest(cached)
                pair = placements(stage, table, cached)
            else:
                pair = placements(stage, table)
        except NativePriceError as exc:
            info['status'] = MISSING
            info['reasons'].append('R9 rejected nonpositive or nonfinite upstream Native price')
            info['invalid_native'] = exc.args[0]
            return cell, info, hashes, gaps
        bundle = optimize(pair, table, idle)
        bundle.update(schema='arachne-r58-v1', cell=cell, status=status, label='[C]',
                      costs_sha256=hashes[price_name], arms=ARMS)
        name = cell + ('.yaml' if status == READY else '.forecast.yaml')
        hashes[name] = write(out / name, bundle)
        _, _, proof = verify(d.read(out / name), stage)
        info.update(forecasts=bundle['forecasts'], verification=proof)
        info['plan' if status == READY else 'forecast_yaml'] = name
    return cell, info, hashes, gaps


def streams(inputs):
    paths = []
    for path in inputs:
        if path.is_dir():
            paths.extend(path / res / 'profile.jsonl' for res in r45.STAGES if (path/res/'profile.jsonl').is_file())
        else:
            paths.append(path)
    require(paths, 'no R45 streams found')
    return paths


def generate(inputs, out, hw='h100_8g', offload=False, idle_file=None, workers=1, cells=None, reuse=None):
    manifest = d.read(MANIFEST)
    require(manifest['schema'] == 'arachne-r37-v1', 'wrong R37 schema')
    valid, bad, runs = read_profiles(streams(inputs), manifest, hw, offload)
    world = r45.PLATFORMS[hw]
    idle, idle_source = idle_watts(world, idle_file)
    chosen = [f'{hw}__{model}__{stage}' for model in r45.MODELS for stage in r45.STAGE_NAMES]
    if cells:
        require(set(cells) <= set(chosen) and len(set(cells)) == len(cells), 'invalid cell selection')
        chosen = cells
    require(workers >= 1, 'jobs must be positive')
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema='arachne-r58-v1', label='[C]', platform=hw, world=world, cpu_offload=offload,
                  gpu_executed=False, hardware_validated=False, r37_sha256=digest(MANIFEST),
                  generator_sha256=digest(Path(__file__)), code_sha256=replay_hashes(), seeds=list(r9.SEEDS), arms=ARMS,
                  streams=runs, valid=len(valid), rejected=len(bad), idle=idle_source, cells={}, files={},
                  fit=FIT, solver='R41.select, restored windows of four, warmup separate',
                  assumptions=['inclusive PCIe windows, first/add by rank', 'separable anchor ratios for [C] only',
                               'no tail park, zero modeled switch cost, 15 ms R16 phase gate',
                               'R37 all-direct launch gate, 95% per-knot guard, whole-plan VRAM unobserved'])
    jobs = [(c, manifest, valid, bad, runs, idle, out, reuse.resolve() if reuse else None) for c in chosen]
    gaps = {}
    def collect(results):
        for cell, info, hashes, missing in results:
            report['cells'][cell] = info
            report['files'].update(hashes)
            gaps[cell] = missing
            print(cell, info['status'], info['counts'], info['forecast_yaml'] or info['plan'], flush=True)
    if workers == 1:
        collect(map(build_cell, jobs))
    else:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context
        with ProcessPoolExecutor(min(len(jobs), workers), mp_context=get_context('spawn')) as pool:
            collect(pool.map(build_cell, jobs))
    report['files']['missing_cal_keys.json'] = write(out/'missing_cal_keys.json', dict(fields=r45.KEY, cells=gaps))
    report['counts'] = dict(Counter(i['status'] for i in report['cells'].values()))
    report['verified_yamls'] = sum(i.get('verification') is not None for i in report['cells'].values())
    wrapper = out / 'launch.sh'
    wrapper.write_text('''#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -z "${PYTHON:-}" ] && [ -x "$HOME/.venvs/svc/bin/python" ]; then PYTHON="$HOME/.venvs/svc/bin/python"; fi
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON:-python3}" -B "${R58_GENERATOR:-papers/atc_clockstrider/scripts/atc47/generate_arachne_r45_u1_u4_d46_r58.py}" --bundle-dir "$base" --launch "$@"
''')
    wrapper.chmod(0o755)
    report['files'][wrapper.name] = digest(wrapper)
    write(out/'manifest.json', report)
    print(json.dumps(dict(rows=len(valid)+len(bad), valid=len(valid), rejected=len(bad),
                          verified_yamls=report['verified_yamls'], counts=report['counts'])))
    return report


def load_ready(folder, cell):
    report = d.read(folder/'manifest.json')
    info = report['cells'][cell]
    require(info['status'] == READY and info['plan'] == cell+'.yaml', f"{cell} {info['status']}")
    require(report['generator_sha256'] == digest(Path(__file__)) and report['r37_sha256'] == digest(MANIFEST)
            and report['code_sha256'] == replay_hashes(), 'generator, executor or R37 changed')
    for name in (info['plan'], info['costs']):
        require(digest(folder/name) == report['files'][name], f'SHA-256 mismatch: {name}')
    stage = trace(d.read(MANIFEST), cell)
    costs = d.read(folder/info['costs'])
    require(not costs['boundaries'] and not costs['rejected'] and
            [tuple(p[k] for k in r45.KEY) for p in costs['costs'] if p['provenance'] == 'direct'] ==
            list(r37.all_keys(stage)), 'missing exact key')
    require(all(report['streams'][p['source']['stream']]['usable'] for p in costs['costs']), 'unusable stream')
    bundle = d.read(folder/info['plan'])
    require(bundle['cell'] == cell and bundle['status'] == READY and
            bundle['costs_sha256'] == report['files'][info['costs']], 'plan or costs mismatch')
    config, pairs, proof = verify(bundle, stage)
    require(info['verification'] == proof, 'verification mismatch')
    return report, bundle, config, pairs


def launch(args):
    report, bundle, config, pairs = load_ready(args.bundle_dir, args.launch)
    if not args.out:
        print(json.dumps(report['cells'][args.launch]['verification']))
        return
    require(not args.out.exists(), 'result already exists')
    world = report['world']
    if args.execute:
        from arachne_d46_worker import execute
        args.save_on_cpu = report['cpu_offload']
        args.switch_ms = 15.
        with replay_adapter():
            execute(world, config, pairs, bundle, args)
        return
    import subprocess
    topology = ['--standalone', '--nnodes=1'] if world == 8 else [
        '--nnodes=2', '--node-rank='+os.environ['NODE_RANK'], '--master-addr='+os.environ['MASTER_ADDR'],
        '--master-port='+os.environ['MASTER_PORT']]
    subprocess.run([sys.executable, '-m', 'torch.distributed.run', *topology, '--nproc-per-node=8',
                    str(Path(__file__).resolve()), '--bundle-dir', str(args.bundle_dir), '--launch', args.launch,
                    '--execute', '--out', str(args.out)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', type=Path, help='R53 directory or individual R45 JSONL streams')
    parser.add_argument('--platform', choices=r45.PLATFORMS, default='h100_8g')
    parser.add_argument('--out', type=Path, help='fresh output directory, or result JSON for a gated launch')
    parser.add_argument('--cpu-offload', action='store_true', help='require separate activation-offloaded receipts')
    parser.add_argument('--idle', type=Path, help='platform idle calibration JSON (required for RTX plans)')
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--reuse-placements', type=Path, help='recheck prior R58 trial receipts for forecasts only')
    parser.add_argument('--cell', action='append', help='plan only the specified R37 cell, repeatable')
    parser.add_argument('--bundle-dir', type=Path)
    parser.add_argument('--launch', metavar='CELL', help='verify READY cell, add --out RESULT to launch')
    parser.add_argument('--execute', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.launch:
            require(args.bundle_dir and not args.profiles, 'launch requires --bundle-dir')
            launch(args)
        else:
            require(args.profiles and args.out and not args.execute, 'need --profiles and a fresh --out')
            generate(args.profiles, args.out, args.platform, args.cpu_offload, args.idle, args.jobs,
                     args.cell, args.reuse_placements)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

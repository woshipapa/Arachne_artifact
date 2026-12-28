#!/usr/bin/env python3
"""R76 CPU receipt audit and frozen Arachne plans for two 8-GPU 5090 hosts."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'atc47'), str(HERE.parent / 'common')]
import finish_h100_arachne_9of9_r76 as shared  # noqa: E402
from arachne_closed_loop_exec_r68 import _private  # noqa: E402

r72, r37, r45, r61 = shared.r72, shared.r37, shared.r45, shared.r61
core, require = shared.core, shared.require
WAN, COG, HY = shared.MODELS
HW = 'rtx5090_16g'
NOTES = r72.NOTES
R53 = NOTES / 'r53_evidence/r45-5090-pilot-cogvideox_5b-wan22_5b-wan21_1_3b-base'
R61 = NOTES / 'r61_evidence'
PILOTS = [R53 / res / 'profile.jsonl' for res in ('360p', '720p')]
PARTIAL = R53 / 'r53-r45-1080p-80e2b89604e1/profile_partial.jsonl'
HISTORY = R61 / '5090/r45_merged_5090.jsonl'
NO_OFFLOAD = R61 / 'r61-5090-hunyuan-sp4plus-1da7f533b640/profile.jsonl'
OFFLOAD = R61 / 'r61-5090-hunyuan-sp4plus-offload-e6786b58d82f/profile.jsonl'
DEFAULTS = [*PILOTS, PARTIAL, HISTORY, NO_OFFLOAD, OFFLOAD]
GAP = shared.OUT / '5090_missing_knots_r76.json'
BUNDLE = shared.OUT / '5090_arachne_9of9_bundle_r76'


def widths(model):
    return [sp for sp in r37.WIDTHS[model] if model != HY or sp >= 4]


def contract(model, world, sps):
    """The pinned D46 model factory already has a real 30 x 12 x 128 Wan builder.

    Instantiate the Wan contract with its own geometry and the W16 platform's
    machine count and VAE. Keep R9's validation for all other contracts.
    """
    original = r72.r9.contract_for
    if world != 16 or model != WAN:
        return original(model, world, sps)
    require(type(world) is int and sps == widths(WAN) and r72.r9.MODELS[WAN] == (30, 12, 128),
            'unexpected W16 Wan domain or geometry')
    result = original(WAN, 8, sps)
    result['ga']['total_gpus'] = 16
    result['space']['vae_model'] = 'DefaultWan22VAEEncoder'
    return result


def trace(manifest, name):
    stage = r72.g.trace(manifest, name)
    hardware, model, _ = name.split('__')
    require(hardware == HW and model in shared.MODELS, 'outside W16 main matrix')
    return dict(stage, sps=widths(model))


@lru_cache(maxsize=1)
def adapter():
    """Isolate all bindings including paired_search's second contract check."""
    a = _private(r72)
    a.r9, a.d, a.g = _private(r72.r9), _private(r72.d), _private(r72.g)
    a.g.planner = _private(r72.g.planner)
    a.r9.contract_for = contract
    a.d.r9 = a.g.r9 = a.g.planner.r9 = a.r9
    a.g.d = a.g.planner.d = a.d
    a.g.trace = trace
    return a


def matrix():
    shared.guard()
    manifest = core.read(r72.g.MANIFEST)
    for model in shared.MODELS:
        for res in shared.FRAMES:
            name = f'{HW}__{model}__{r45.STAGES[res][0]}'
            stage = trace(manifest, name)
            design = r72.anchor_design(stage, res)
            require(design['typical_frames'] == shared.FRAMES[res] and
                    all(k[-1] == 0 for k in design['baseline']), 'non-typical or locked baseline')
            yield name, stage, res, design


def key(row):
    return tuple(row[k] for k in r45.KEY)


def offload(model, res):
    # R53 recorded a DiT SP1 OOM on Cog 1080p. Preserve the same SP domain
    # and calibrate all DiT anchors for that cell under one matched policy.
    return model == HY or (model == COG and res == '1080p')


def inventory(paths, *, historical=False):
    """Validate each campaign separately. Never combine conflicting R61 runs implicitly."""
    data, sources, blocked = {}, [], {}
    for path in paths:
        events, report, _ = r61.merge([path])
        header, *rows, end = events
        require(header['hardware'] == HW and header['world'] == 16 and header['design'] == 'pilot'
                and header['contract_sha256'] == shared.FINGERPRINT, 'wrong platform, design or contract')
        cpu = header['tags']['DIT']['cpu_offload']
        info = report['inputs'][0]
        info['path'] = str(path.relative_to(shared.ROOT) if path.is_relative_to(shared.ROOT) else path)
        info.update(cpu_offload=cpu, models=sorted(header['arm_sps']))
        sources.append(info)
        require(end['reset_ack'] is True, f'unreset profile: {path}')
        if path == HISTORY:
            original = core.read(path.parent / 'report.json')
            require(original['merged_sha256'] == info['sha256'], 'R61 profile hash drift')
            for item in original['inputs']:
                require(core.sha(shared.ROOT / item['path']) == item['sha256'], 'R53 input drift')
        status = Counter()
        info['oom_keys'] = report['oom_keys']
        for row in rows:
            k = key(row)
            model, res, op = k[0], k[1], k[4]
            policy = (model == HY) if historical else offload(model, res)
            if model not in shared.MODELS or k[7] not in widths(model) or row['cpu_offload'] != (op == 'DIT' and policy):
                status['outside_policy'] += 1
                continue
            if row['status'] != 'ok':
                blocked[k] = row['status']
                status[row['status']] += 1
                continue
            try:
                parts = r72.g.measurement(row)
            except ValueError as error:
                status[str(error)] += 1
                blocked[k] = str(error)
                continue
            if k in data:
                require(path == HISTORY or data[k] == parts, f'conflicting measured knot: {k}')
                status['superseded'] += 1
                continue
            data[k] = parts
            status['accepted'] += 1
        info['audit'] = dict(status)
    return data, sources, blocked


def audit(extra=()):
    paths = DEFAULTS + [Path(p).resolve() for p in extra]
    cells = list(matrix())
    prior, _, _ = inventory(DEFAULTS, historical=True)
    data, sources, blocked = inventory(paths)
    table, gaps = {}, {}
    for name, stage, res, design in cells:
        model = name.split('__')[1]
        required = set(design['baseline']) | set(design['cs'])
        missing = sorted(required - data.keys())
        cpu = offload(model, res)
        entry = dict(model=model, resolution=res, sps=stage['sps'], cpu_offload=cpu,
                     historical_valid=len(required & prior.keys()),
                     typical_frames=design['typical_frames'], frequency_aware_frames=design['cs_frames'],
                     baseline_locked_rows=0, missing=[list(k) for k in missing])
        for arm, subset in [('baseline', set(design['baseline'])), ('cs', set(design['cs'])), ('union', required)]:
            entry[arm] = dict(required=len(subset), valid=len(subset & data.keys()), missing=len(subset - data.keys()))
        table[name] = entry
        unsafe = [k for k in required if blocked.get(k) in ('oom', 'invalid_window or 95% guard')]
        require(not unsafe, f'matched-policy memory boundary, cannot retry or replay: {unsafe}')
        if missing:
            gaps.setdefault((model, cpu), []).extend(missing)
    groups = {}
    for (model, cpu), keys in gaps.items():
        requests = [dict(r72.g.key_dict(k), reason=blocked.get(k, 'missing')) for k in sorted(keys)]
        retry = dict(hardware=HW, design='pilot', cpu_offload=cpu, requests=requests,
                     manifest_sha256=core.sha(r72.g.MANIFEST), contract_sha256=shared.FINGERPRINT)
        meta, rounds = r61.targeted_plan(retry)
        require(meta['world'] == 16 and sum(map(len, rounds)) == len(keys), 'invalid R61 group')
        groups[model + ('_offload' if cpu else '_resident')] = retry
    totals = {arm: {field: sum(cell[arm][field] for cell in table.values())
                    for field in ('required', 'valid', 'missing')} for arm in ('baseline', 'cs', 'union')}
    doc = dict(schema='arachne-r76-5090-v1', gpu_executed=False, fingerprint=shared.FINGERPRINT,
               sources=sources, cells=table, totals=totals, groups=groups)
    return doc, data, paths


def write_requests(path, doc):
    for group, retry in doc['groups'].items():
        shared.emit(path.parent / f'5090_{group}_retry_r76.json', retry)
    shared.emit(path, doc)


def build_one(job):
    # Top-level entry for spawn workers. Construct the private bindings per process.
    name, bundle, info = adapter().build_cell(job)
    info['cpu_offload'] = bundle['cpu_offload'] = offload(info['model'], info['resolution'])
    return name, bundle, info


def check(directory):
    shared.guard()
    result = adapter().check_bundle(directory)
    plan, report = core.load_bundle(directory)
    receipt = shared.verify_matrix(plan, 16)
    require(result['status'] == {'READY_CPU': 9} and report['r76'] == receipt, 'incomplete R76 bundle')
    for name, stage, res, _ in matrix():
        cell = plan['cells'][name]
        require(cell['stage'] == stage and cell['cpu_offload'] is offload(cell['model'], res),
                f'{name}: asymmetric domain or activation policy')
    return plan


def build(extra, out, workers):
    require(workers > 0, 'positive worker count required')
    out = shared.output(out)
    require(not out.exists(), 'choose a fresh bundle directory')
    doc, data, paths = audit(extra)
    require(not doc['groups'], f"missing sparse knots: {doc['totals']['union']}")
    os.environ.setdefault('GA_NUM_CORES', '1')
    # The stock R72 loader requires one activation policy for the entire
    # platform. Supply independently validated per-cell rows to its build loop.
    builder = _private(r72)
    builder.g = adapter().g
    builder.load_profiles = lambda paths, world: (data, doc)
    builder.build_cell = build_one
    plan, report, sources = builder.build(paths, world=16, workers=workers)
    report['r76'] = shared.verify_matrix(plan, 16)
    sources.extend([__file__, shared.__file__, r72.__file__, core.__file__, r72.sparse.__file__,
                    r72.g.__file__, r72.g.planner.__file__, r72.r9.__file__, r45.__file__, r61.__file__,
                    r72.feedback.__file__, HERE.parent / 'common/closed_loop_l2_r68.py'])
    sources.extend(r72.sparse.UPSTREAM / 't2v_flow' / name for name in r72.sparse.UPSTREAM_SHA)
    core.save_bundle(out, plan, report, sources)
    check(out)
    return dict(report['r76'], bundle=str(out), gpu_executed=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--audit', action='store_true', help='default, emit R61 groups')
    mode.add_argument('--build', action='store_true')
    mode.add_argument('--check', type=Path, metavar='BUNDLE')
    ap.add_argument('--profiles', type=Path, nargs='+', default=[], help='additional R45 JSONLs')
    ap.add_argument('--out', type=Path, help='audit JSON or fresh build directory')
    ap.add_argument('--workers', type=int, default=3)
    args = ap.parse_args(argv)
    if args.check:
        result = shared.verify_matrix(check(args.check), 16)
    elif args.build:
        result = build(args.profiles, args.out or BUNDLE, args.workers)
    else:
        doc, _, _ = audit(args.profiles)
        path = args.out or GAP
        write_requests(path, doc)
        result = dict(audit=str(path), totals=doc['totals'], groups=list(doc['groups']),
                      historical_valid=sum(e['historical_valid'] for e in doc['cells'].values()),
                      fingerprint=doc['fingerprint'], gpu_executed=False)
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

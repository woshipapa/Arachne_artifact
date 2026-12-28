"""D46 CPU preflight and measured-only output for ATC47 and ATC48.

Replay the very same tasks that R9 audits. JSON task documents are a YAML subset.
No device imports until explicit torchrun --execute, after every plan passes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_arachne_d46_equal_seed as r9
import h100_atc47_exec_ga_dags_v4 as v4

require = r9.require
ARMS = ('Native', 'L1', 'L2', 'L1+L2')
DEVICES = {8: 'H100', 16: '5090'}
UNKNOWN = 'unobserved'


def read(path):
    return json.loads(Path(path).read_text())


def save(path, doc):
    text = json.dumps(doc, allow_nan=False, indent=2)
    with Path(path).open('x') as f:
        f.write(text + '\n')


def target(world, mhz):
    require(type(mhz) is int, 'clock must be integer MHz')
    if world == 8:
        return v4._clock_target(mhz)
    require(world == 16 and mhz in (0, 1650, 1800, 2100), 'invalid 5090 clock')
    return mhz  # Only zero unlocks. 2100 is a real locked rung.


def config_for(stage, warmup=10, measured=50, prefix=None):
    require(type(warmup) is int and warmup >= 0 and r9.positive(measured), 'invalid iteration counts')
    if prefix is not None:
        require((warmup, measured) == (10, 10), 'topup requires 10 matching warmups and 10 new plans')
        return r9.prepare(stage, prefix)
    if (warmup, measured) == (10, 50):
        return r9.prepare(stage)
    if (warmup, measured) == (10, 40):
        return r9.prepare(stage, base40=True)
    # Use R9's full source and integer-work checks for nonstandard diagnostics too.
    config = r9._config(stage, range(warmup + measured), 'custom')
    config['warmup_ids'] = list(range(warmup))
    config['measured_ids'] = list(range(warmup, warmup + measured))
    for row in config['plans']:
        row['phase'] = 'warmup' if row['iter'] < warmup else 'measure'
    return config


def documents(row):
    # The source logs identify clip shapes, not global video IDs. Ignore rank/order.
    return sorted(f"{b}_{f}_{row['w']}_{row['h']}" for b, f in row['clips'])


def checked_dag(row, contract, tasks, arm):
    expected = r9.check_work(row, contract, tasks)
    world = contract['ga']['total_gpus']
    dag = v4._Dag(tasks, world)
    for task in dag.ordered:
        args = task['args']
        require(args['task_type'] in ('VAE', 'DIT'), 'invalid operation')
        require('dependencies' in task and 'args' in task and 'gpus' in task, 'malformed task')
        require(type(args['sp']) is int and task['gpus'] == sorted(task['gpus']), 'invalid SP or rank order')
        if args['task_type'] == 'DIT':
            require(args['data_source_task'] in task['dependencies'], 'missing producer dependency')
        freq = target(world, args['target_sm_mhz'])
        require(arm != 'native' or (freq == 0 and args['target_sm_mhz'] == 0), 'Native must use Boost')
        if arm == 'native':
            target(world, args['l2_sm_mhz'])
        require('phase_ms' not in args, 'phase admission uses observed warmups')
    return dag, expected


def validate_block(config, evidence):
    r9.audit(config, evidence)
    for row, record in zip(config['plans'], evidence['plans'], strict=True):
        for arm, receipt in record['arms'].items():
            for item in receipt['trials']:
                require(type(item['seed']) is int, 'invalid seed')
            checked_dag(row, config['arms'][arm], receipt['tasks'], arm)


def check_prefix(stage, base):
    config = r9.prepare({**stage, 'iters': stage['iters'][:50]}, base40=True)
    prefix = base['receipts']
    validate_block(config, prefix)
    require(base['cell_id'] == stage['stage'] and base['n_warmup_iters'] == 10 and
            base['n_iters'] == 40 and set(base['arms']) == set(ARMS), 'invalid base40 cell')
    measured = config['plans'][10:]
    require(base['iter_indices'] == [p['source_iter'] for p in measured] and
            base['doc_multisets'] == [documents(p) for p in measured], 'base40 identities differ')
    for arm in base['arms'].values():
        for key in ('iter_ts', 'iter_es', 'iter_FLOP_r'):
            values = arm[key]
            require(len(values) == 40 and all(type(v) in (int, float) and math.isfinite(v) and v > 0
                                              for v in values), 'incomplete base40 measurements')
        require(all(v == 1 for v in arm['iter_FLOP_r']), 'base40 FLOP_r mismatch')
    old = {tuple(doc) for doc in base['doc_multisets']}
    require(all(tuple(documents(row)) not in old for row in stage['iters'][50:]),
            'overlapping document multisets between block40 and topup10')
    return prefix


def preflight(bundle, world, warmup=10, measured=50, base=None):
    stage = bundle['stage']
    require(stage['world_size'] == world and world in DEVICES, 'wrong platform')
    require(set(stage) == {'stage', 'world_size', 'sps', 'iters'}, 'unexpected stage fields')
    prefix = check_prefix(stage, base) if base is not None else None
    config = config_for(stage, warmup, measured, prefix)
    receipts = bundle['receipts']
    validate_block(config, receipts)
    if prefix is not None:
        require(bundle['base_sha256'] == r9.digest(base), 'wrong completed prefix')
        first = r9.prepare({**stage, 'iters': stage['iters'][:50]}, base40=True)
        pairs = list(zip(first['plans'][:10], prefix['plans'][:10], strict=True))
    else:
        pairs = []
    pairs.extend(zip(config['plans'], receipts['plans'], strict=True))
    require(len(pairs) == warmup + measured and len({p['source_iter'] for p, _ in pairs}) == len(pairs),
            'incomplete or repeated source plans')
    return config, pairs


def schedule(pairs):
    for row, record in pairs:
        order = ARMS if row['iter'] % 2 == 0 else reversed(ARMS)
        for name in order:
            arm = 'native' if name in ('Native', 'L2') else 'cs'
            tasks = record['arms'][arm]['tasks']
            if name == 'L2':
                tasks = [{**t, 'args': {**t['args'], 'target_sm_mhz': t['args']['l2_sm_mhz']}} for t in tasks]
            yield row, name, tasks, name in ('L2', 'L1+L2')


def dry_run(config, pairs):
    # Walk the same order, direct dependencies, phase gate and rank-work guard as replay.
    world = config['arms']['native']['ga']['total_gpus']
    layers, heads, width = r9.MODELS[config['arms']['native']['space']['model']]
    counts = {arm: dict(warmup=0, measure=0) for arm in ARMS}
    for row, arm, tasks, dvfs in schedule(pairs):
        dag = v4._Dag(tasks, world)
        work = 0
        for rank in range(world):
            for task, _ in phases(dag, rank, world, dvfs, {}, 15.0):
                if task['args']['task_type'] == 'DIT':
                    work += v4._rank_flops(task, layers, heads, width)
        flop_ratio(work, row['attn_flops'])
        counts[arm][row['phase']] += 1
    return dict(dry_run=True, gpu_executed=False, stage=config['stage'], world_size=world,
                block=config['block'], counts=counts, source_iters=[p['source_iter'] for p, _ in pairs],
                FLOP_r='1.0000', seeds=list(r9.SEEDS))


def phases(dag, rank, world, dvfs, estimates, switch_ms):
    result = []
    for task in dag.ordered:
        if rank not in task['gpus']:
            continue
        ms = estimates.get(v4._phase_key(task), 0.0)
        admitted = dvfs and v4.admit_phase(ms, switch_ms)
        request = target(world, task['args']['target_sm_mhz']) if dvfs else 0
        result.append((task, dict(phase=task['name'], phase_ms=ms, requested_mhz=request,
                                  target_mhz=request if admitted else 0, admitted=admitted,
                                  t_switch_ms=switch_ms)))
    return result


def flop_ratio(work, expected):
    require(expected > 0 and math.isfinite(work) and math.isclose(work, expected, rel_tol=1e-12),
            f'attention FLOP_r mismatch: {work} vs {expected}')
    return 1.0


def observation(row, ranks, world):
    require([r['rank'] for r in ranks] == list(range(world)), 'missing or duplicate rank')
    ratio = flop_ratio(math.fsum(r['attn_flops'] for r in ranks), row['attn_flops'])
    active = [r['rank'] for r in ranks if r['phases']]
    require(active, 'empty execution')
    for r in ranks:
        for key in ('time_s', 'energy_j', 'sm_mhz', 'power_w', 'c4_frac'):
            v = r[key]
            if v == UNKNOWN and key in ('sm_mhz', 'power_w', 'c4_frac'):
                continue
            require(type(v) in (float, int) and math.isfinite(v) and
                    (0 <= v <= 1 if key == 'c4_frac' else v > 0), f'invalid {key}')

    def combine(key, fn):
        values = [rank[key] for rank in ranks]
        return UNKNOWN if UNKNOWN in values else fn(values)

    return dict(iter=row['iter'], source_iter=row['source_iter'], clips=row['clips'],
                time_s=combine('time_s', max), energy_j=combine('energy_j', math.fsum),
                requested_mhz=[[p['target_mhz'] for p in r['phases']] for r in ranks],
                delivered_mhz=[r['sm_mhz'] for r in ranks], sm_mhz=combine('sm_mhz', statistics.mean),
                power_w=combine('power_w', math.fsum), c4_frac=combine('c4_frac', statistics.mean),
                switch_latency_ms=[[t['request_to_ack_ms'] for t in r['transitions'] if t['ack']]
                                   for r in ranks], active_gpu_indices=active, FLOP_r=ratio,
                attn_flops=row['attn_flops'], ranks=ranks,
                switch_wait_ms=max(sum(p['cw_wait_ms'] for p in r['phases']) for r in ranks),
                code_path='arachne_d46_worker.replay/compute',
                clip_frame_skew=max(f for _, f in row['clips']) / min(f for _, f in row['clips']),
                duration_cv=statistics.pstdev(f for _, f in row['clips']) / statistics.mean(f for _, f in row['clips']))


def result(bundle, config, pairs, samples):
    rows = [p for p, _ in pairs if p['phase'] == 'measure']
    ids = [p['iter'] for p in rows]
    require(ids == config['measured_ids'] and set(samples) == set(ARMS), 'wrong measured block')
    arms = {}
    for arm, records in samples.items():
        require([(r['iter'], r['source_iter']) for r in records] == [(p['iter'], p['source_iter']) for p in rows],
                'missing or misaligned arm measurements')
        require(all(r['FLOP_r'] == 1.0 and r['attn_flops'] == p['attn_flops']
                    for p, r in zip(rows, records, strict=True)), 'per-iteration FLOP_r mismatch')
        arm_out = {'iterations': records}
        for key, field in [('iter_ts', 'time_s'), ('iter_es', 'energy_j'), ('iter_sm_mhz', 'sm_mhz'),
                           ('iter_power_w', 'power_w'), ('iter_c4_frac', 'c4_frac'),
                           ('iter_requested_mhz', 'requested_mhz'), ('iter_delivered_mhz', 'delivered_mhz'),
                           ('iter_switch_latency_ms', 'switch_latency_ms'), ('iter_switch_wait_ms', 'switch_wait_ms'),
                           ('iter_FLOP_r', 'FLOP_r'),
                           ('iter_active_gpu_indices', 'active_gpu_indices')]:
            arm_out[key] = [r[field] for r in records]
        arm_out['attn_flops_ratio_vs_nat'] = flop_ratio(sum(r['attn_flops'] for r in records),
                                                       sum(p['attn_flops'] for p in rows))
        arms[arm] = arm_out
    evidence = dict(bundle['receipts'], completed_warmup_ids=config['warmup_ids'], completed_measured_ids=ids)
    return dict(cell_id=config['stage'], block=config['block'], n_iters=len(rows),
                n_warmup_iters=len(config['warmup_ids']), iter_indices=[p['source_iter'] for p in rows],
                doc_multisets=[documents(p) for p in rows], plan_ids=ids, arms=arms, receipts=evidence,
                prefix_sha256=config.get('prefix_sha256'), base_sha256=bundle.get('base_sha256'),
                telemetry=dict(time_s='max rank', energy_j='sum all ranks', power_w='sum rank means',
                               switch_latency_ms='request to acknowledgment, including setup',
                               active_gpu_indices='global ranks with VAE or DiT work'))


def main(world):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plans', required=True, type=Path)
    parser.add_argument('--prefix', type=Path, help='completed base40 result')
    parser.add_argument('--warmup-iters', '--warmup_iters', type=int, default=10)
    parser.add_argument('--meas-iters', '--meas_iters', type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--execute', action='store_true', help='explicit torchrun worker mode')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--switch-ms', type=float, default=15.0)
    parser.add_argument('--save-on-cpu', action='store_true', help='offload saved activations in every arm')
    args = parser.parse_args()
    try:
        v4.admit_phase(0, args.switch_ms)
        bundle = read(args.plans)
        base = read(args.prefix) if args.prefix else None
        if args.prefix:
            require(base is not None, 'invalid prefix')
        measured = args.meas_iters if args.meas_iters is not None else (10 if args.prefix else 50)
        config, pairs = preflight(bundle, world, args.warmup_iters, measured, base)
        if args.execute:
            require(args.out and not args.out.exists(), 'need a new --out path')
            from arachne_d46_worker import execute
            execute(world, config, pairs, bundle, args)
        else:
            summary = dry_run(config, pairs)
            if args.out:
                save(args.out, summary)
            print(json.dumps(summary, allow_nan=False))
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
        parser.error(str(exc))

#!/usr/bin/env python3
"""Offline D45/D46 stage config and paired GA receipt audit. JSON only.

    python prepare_arachne_d46_equal_seed.py stage.json > fresh.json
    python prepare_arachne_d46_equal_seed.py stage.json --base40 > prefix-config.json
    python prepare_arachne_d46_equal_seed.py stage.json --prefix first50.json > extra.json
    python prepare_arachne_d46_equal_seed.py stage.json [--prefix first50.json] --audit receipts.json

Stage input: {stage: model__stage, world_size: 8|16, sps: [shared widths],
iters: [{iter: upstream ID, h, w, clips: [[batch, frames], ...]}, ...]}.
Use the first 60 real _parse_iters records, in order. The caller must supply
widths with matched upstream and calibrated implementations on both arms.
No planner imports, accelerator access, schedule discovery or in-place writes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import re


SEEDS = (101, 211, 307, 409, 521, 631, 743, 857)
ARMS = ('native', 'cs')
# Full layers, attention heads and head dimension, as returned by the v4 builders.
MODELS = {'wan22_5b': (30, 24, 128), 'wan21_1_3b': (30, 12, 128),
          'wan21_14b': (40, 40, 128), 'cogvideox_5b': (42, 48, 64),
          'hunyuan_60l': (60, 24, 128)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def positive(n):
    return type(n) is int and n > 0


def policy(stage):
    model, sep, name = stage['stage'].partition('__')
    require(model in MODELS and sep and name and name.isidentifier(), 'invalid stage')
    return contract_for(model, stage['world_size'], stage['sps'])


def contract_for(model, world, sps):
    require(model in MODELS, 'unsupported model')
    require(type(world) is int and world in (8, 16), 'expected 8 or 16 GPUs')
    require(world == 8 or model != 'wan21_1_3b', 'missing ATC46b executor builder')
    require(isinstance(sps, list) and sps and all(positive(s) and s <= world for s in sps)
            and sps == sorted(set(sps)), 'invalid, duplicate or unordered SP choices')
    return dict(ga=dict(seeds=list(SEEDS), total_gpus=world, population_size=50,
                        num_generations=50, mutation_rate=0.12, elitism_size=4,
                        machine_size=8, use_topology=True),
                space=dict(dit=sps.copy(), vae=sps.copy(), recompute='non_reentrant_per_block',
                           vae_model='DefaultWan22VAEEncoder' if world == 16 else 'atc47_v4._VAE',
                           vae_pass='eval_no_grad', precision='bf16', model=model))


def dataset_ids(row):
    return [f"{b}_{f}_{row['w']}_{row['h']}_r{i}" for i, (b, f) in enumerate(row['clips'])]


def work(row, model):
    layers, heads, dim = MODELS[model]
    area = (row['h'] // 16) * (row['w'] // 16)
    return [4 * layers * heads * dim * b * (((f - 1) // 4 + 1) * area) ** 2
            for b, f in row['clips']]


def _config(stage, indices, block):
    shared = policy(stage)
    rows = stage['iters']
    require(len(rows) == indices.stop, f'need exactly {indices.stop} source iterations')
    plans = []
    prev = -1
    for i, row in enumerate(rows):
        require(set(row) == {'iter', 'h', 'w', 'clips'}, 'expected upstream _parse_iters fields')
        require(type(row['iter']) is int and row['iter'] > prev, 'duplicate or unordered source iter')
        prev = row['iter']
        require(all(positive(row[k]) and row[k] >= 16 for k in ('h', 'w')), 'invalid resolution')
        require(1 <= len(row['clips']) <= 4 and all(positive(b) and positive(f)
                for b, f in row['clips']), 'invalid clips')
        if i in indices:
            plans.append(dict(iter=i, source_iter=row['iter'], h=row['h'], w=row['w'],
                              clips=row['clips'], phase='warmup' if i < 10 else 'measure',
                              attn_flops=sum(work(row, shared['space']['model']))))
    return dict(schema='arachne-d46-1', stage=stage['stage'], block=block,
                arms={arm: copy.deepcopy(shared) for arm in ARMS},
                native_selection='min_upstream_ga_objective_s',
                cost_models={'native': 'upstream_DitPredictor_VaeSystemPredictor',
                             'cs': 'frequency_aware'},
                ga_entry='scheduler.genetic_algorithm_schedule_v2',
                warmup_ids=list(range(10)), measured_ids=list(range(max(10, indices.start), indices.stop)),
                plans=plans, FLOP_r_required='1.0000')


def prepare(stage, prefix=None, *, base40=False):
    """A top-up requires paired search receipts tied to the exact first 50 records."""
    require(set(stage) == {'stage', 'world_size', 'sps', 'iters'}, 'unexpected stage fields')
    require(not (base40 and prefix is not None), 'conflicting block requests')
    if base40:
        return _config(stage, range(50), 'base40')
    if prefix is None:
        return _config(stage, range(60), 'fresh')
    require(len(stage['iters']) == 60, 'top-up needs all 60 upstream IDs')
    base = prepare({**stage, 'iters': stage['iters'][:50]}, base40=True)
    audit(base, prefix)
    require(prefix.get('completed_measured_ids') == base['measured_ids'] and
            prefix.get('completed_warmup_ids') == base['warmup_ids'], 'incomplete prior measurement')
    extra = _config(stage, range(50, 60), 'topup10')
    extra['prefix_sha256'] = digest(prefix)
    extra['aggregate'] = dict(blocks=[list(range(10, 50)), list(range(50, 60))],
                              separate_block_check=True, measured_count=50)
    return extra


def check_inputs(row, space, tasks):
    """Costs may differ. Compare each actual upstream gene, including its order."""
    ids = dataset_ids(row)
    require(len(tasks) == len(ids), 'GA task count mismatch')
    for i, (task, name) in enumerate(zip(tasks, ids)):
        require(set(task) == {'task_id', 'dataset_id', 'vae', 'dit'} and
                task['task_id'] == i and task['dataset_id'] == name, 'GA workload mismatch')
        for op in ('dit', 'vae'):
            require([s for s, cost in task[op]] == space[op] and
                    all(positive(s) and type(cost) in (float, int) and math.isfinite(cost)
                        and cost > 0 for s, cost in task[op]), f'{op} search space or cost mismatch')


def paired_search(scheduler, row, contract, inputs):
    """CPU adapter for an already configured upstream scheduler, in a serial worker.

    Return the unmodified upstream traces for existing placement conversion and
    frequency scoring. The caller supplies upstream Native and CS prices separately.
    """
    require(set(inputs) == set(ARMS), 'expected two GA inputs')
    space = contract['space']
    required = contract_for(space['model'], contract['ga']['total_gpus'], space['dit'])
    require(digest(contract) == digest(required), 'invalid paired GA contract')
    for arm in ARMS:
        check_inputs(row, space, inputs[arm])
    kwargs = contract['ga'].copy()
    seeds = kwargs.pop('seeds')
    results = {arm: [] for arm in ARMS}
    state = random.getstate()
    try:
        for seed in seeds:
            for arm in ARMS:
                random.seed(seed)
                trace, objective = scheduler.genetic_algorithm_schedule_v2(
                    copy.deepcopy(inputs[arm]), **kwargs)
                results[arm].append(dict(seed=seed, ga_objective_s=objective, trace=trace))
    finally:
        random.setstate(state)
    return results


def placement_hash(tasks):
    """Bind selection to the pre-DVFS GA placement, including order and edges."""
    return digest([[t['name'], t['gpus'], t.get('dependencies') or [],
                    t['args'].get('data_source_task')] for t in tasks])


def search_receipt(row, contract, tasks_in, trials, convert, selected_seed, tasks):
    """Capture pre-overlay placements via the same trace conversion as the planner.

    `convert` includes trace_to_yaml_with_correct_deps and the planner's name fix.
    `tasks` is the final replay DAG, with any frequency overlay already applied.
    """
    scores = []
    for trial in trials:
        raw = convert(trial['trace'])
        check_work(row, contract, raw)
        scores.append(dict(seed=trial['seed'], ga_objective_s=float(trial['ga_objective_s']),
                           placement_sha256=placement_hash(raw)))
    return dict(contract=copy.deepcopy(contract), tasks_in=tasks_in, trials=scores,
                selected_seed=selected_seed, tasks=tasks)


def check_work(row, contract, tasks):
    """Validate the actual DAG against source shapes. Sum logical rank work exactly."""
    space = contract['space']
    expected = work(row, space['model'])
    ids = dataset_ids(row)
    require(len(tasks) == 2 * len(ids), 'missing or extra VAE/DiT work')
    producers = {}
    consumers = {}
    edges = {}
    actual = 0
    for task in tasks:
        args, ranks, name = task['args'], task['gpus'], task['name']
        op, sp = args['task_type'].lower(), len(ranks)
        require(op in ('vae', 'dit') and sp in space[op] and args['sp'] == sp and
                len(set(ranks)) == sp and all(type(r) is int and 0 <= r < contract['ga']['total_gpus']
                                              for r in ranks), 'invalid operation, SP or ranks')
        suffix = f"_{op.upper()}_g{''.join(map(str, ranks))}"
        clip = name.removesuffix(suffix)
        require(name.endswith(suffix) and clip in ids and name not in edges, 'wrong work ID or shape')
        for key in ('model', 'recompute', 'vae_model', 'vae_pass', 'precision'):
            require(args.get(key, space[key]) == space[key], f'{key} execution mismatch')
        deps = set(task.get('dependencies') or [])
        source = args.get('data_source_task')
        if op == 'vae':
            require(not source and clip not in producers, 'duplicate or invalid VAE')
            producers[clip] = name
        else:
            require(source and clip not in consumers, 'duplicate DiT or missing VAE source')
            consumers[clip] = source
            deps.add(source)
            # Reconstruct work from the scheduled dimensions, independent of row order.
            b, frames, width, height = map(int, name.split('_')[:4])
            tokens = ((frames + 3) // 4) * (height // 16) * (width // 16)
            layers, heads, dim = MODELS[space['model']]
            actual += b * 4 * layers * heads * dim * tokens ** 2
        edges[name] = deps
    require(producers == consumers and set(producers) == set(ids), 'VAE producer mismatch')
    pending = set(edges)
    while pending:
        ready = {k for k in pending if edges[k] <= edges.keys() - pending}
        require(ready, 'missing dependency or cycle')
        pending -= ready
    require(actual == sum(expected) == row['attn_flops'] and actual > 0, 'FLOP_r mismatch')
    return actual


def audit(config, evidence):
    """Validate against the trusted generated config, never an arm-supplied ratio."""
    require(evidence['config_sha256'] == digest(config), 'wrong stage, inputs or budget')
    require(len(evidence['plans']) == len(config['plans']), 'incomplete plan block')
    checked = 0
    for row, record in zip(config['plans'], evidence['plans']):
        require(record['iter'] == row['iter'] and record['source_iter'] == row['source_iter']
                and set(record['arms']) == set(ARMS), 'wrong plan or arm IDs')
        for arm in ARMS:
            receipt = record['arms'][arm]
            contract = config['arms'][arm]
            require(digest(receipt['contract']) == digest(contract), f'{arm} GA or space mismatch')
            check_inputs(row, contract['space'], receipt['tasks_in'])
            trials = receipt['trials']
            require([trial['seed'] for trial in trials] == contract['ga']['seeds'],
                    f'{arm} missing, duplicate or unequal seeds')
            for trial in trials:
                require(re.fullmatch('[0-9a-f]{64}', trial['placement_sha256']), 'invalid placement digest')
                score = trial['ga_objective_s']
                require(type(score) in (float, int) and math.isfinite(score) and score > 0,
                        'invalid GA objective')
            selected = receipt['selected_seed']
            if arm == 'native':
                best = min(trials, key=lambda t: t['ga_objective_s'])
                require(selected == best['seed'], 'Native must minimize upstream objective')
                require(all(t['args'].get('target_sm_mhz', 0) == 0 for t in receipt['tasks']),
                        'Native baseline must be unlocked')
                native_hash = best['placement_sha256']
            if arm == 'cs' and selected is None:
                winner = native_hash  # only the unchanged Native placement may be reused
            else:
                require(selected in SEEDS, 'unbudgeted seed')
                winner = trials[SEEDS.index(selected)]['placement_sha256']
            tasks = receipt['tasks']
            require(winner == placement_hash(tasks), 'post-GA placement change')
            check_work(row, contract, tasks)
            checked += 1
    return dict(stage=config['stage'], block=config['block'], plans=len(config['plans']),
                arm_plans_checked=checked, FLOP_r='1.0000')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', type=Path, help='one upstream stage JSON with 60 iterations')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--base40', action='store_true', help='reconstruct a completed 50-record block')
    mode.add_argument('--prefix', type=Path, help='auditable 10w+40m receipts for a disjoint top-up')
    parser.add_argument('--audit', type=Path, help='check paired receipts against generated config')
    args = parser.parse_args()
    try:
        stage = json.loads(args.stage.read_text())
        prefix = json.loads(args.prefix.read_text()) if args.prefix else None
        if args.prefix and prefix is None:
            raise ValueError('empty prefix')
        result = prepare(stage, prefix, base40=args.base40)
        if args.audit:
            result = audit(result, json.loads(args.audit.read_text()))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, KeyError, IndexError, AttributeError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

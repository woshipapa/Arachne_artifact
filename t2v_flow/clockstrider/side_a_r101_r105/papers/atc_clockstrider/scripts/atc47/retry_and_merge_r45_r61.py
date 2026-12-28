#!/usr/bin/env python3
"""Merge one platform's R45 receipts on CPU. Plan exact retries or the 5090
Hunyuan pilot on CPU too. Only explicit --execute delegates to R45 workers.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_arachne_stratified_r45 as r45  # noqa: E402

require, sha = r45.require, r45.sha
RTX, HY = 'rtx5090_16g', 'hunyuan_60l'
# R53's staged 360p/720p SHA256SUMS, before the R45 sampling-window update.
STAGED = '1e9ea8cb5d663fd478068ee3ed0d35278bad4ad2df75e07088040918ac82fc69'
PILOT_COMMAND = (
    'torchrun --nnodes=2 --nproc-per-node=8 --node-rank="${NODE_RANK:?}" '
    '--master-addr="${MASTER_ADDR:?}" --master-port="${MASTER_PORT:?}" '
    'papers/atc_clockstrider/scripts/atc47/retry_and_merge_r45_r61.py '
    '--hunyuan-5090 --execute --out r45-results/r61-5090-hunyuan-sp4plus.jsonl')


def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':'))


def knot(row):
    require(all(type(row[k]) is int for k in ('h', 'w', 'b', 'f', 'sp', 'mhz')), 'non-integer R45 key')
    return r45.Knot(*(row[k] for k in r45.KEY))


def allowed(hw, k):
    return hw != RTX or k.model != HY or k.sp >= 4


def targeted_plan(retry=None, cpu_offload=False):
    """Select before scheduling. Retain R37 arm domains and declare the actual subset."""
    if retry is None:
        meta, batches = r45.plan(RTX, [HY], list(r45.STAGES), activation_offload=cpu_offload)
        keys = [k for batch in batches for _, k in batch if allowed(RTX, k)]
    else:
        keys = [knot(row) for row in retry['requests']]
        require(keys and len(set(keys)) == len(keys), 'empty or duplicate retry requests')
        hw = retry['hardware']
        meta, batches = r45.plan(hw, sorted({k.model for k in keys}),
                                 sorted({k.resolution for k in keys}), retry['design'], retry['cpu_offload'])
        require(all(meta[f] == retry[f] for f in ('manifest_sha256', 'contract_sha256')),
                'retry hash mismatch')
        require(set(keys) <= {k for batch in batches for _, k in batch} and
                all(allowed(hw, k) for k in keys), 'unplanned or unsafe retry key')
    rounds = list(r45.schedule(keys, meta['world']))
    meta['budget'] = r45.estimate(rounds, meta['world'], meta['budget']['basis'])
    meta['r61_keys'] = [asdict(k) for k in keys]
    meta['r61_sha256'] = sha(Path(__file__).read_bytes())
    return meta, rounds


def read_stream(path):
    raw = path.read_bytes()
    digest = sha(raw)
    done = path.with_name('done.json')
    pinned = done.exists() and path.name == 'profile.jsonl'
    if pinned:
        require(json.loads(done.read_bytes())['files'][path.name] == digest, f'{path}: done.json SHA256 mismatch')
    events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    require(events and events[0]['kind'] == 'run_header', f'{path}: missing R45 header')
    header = events.pop(0)
    end = events.pop() if events and events[-1]['kind'] == 'run_end' else {}
    source = dict(path=str(path), sha256=digest, done_verified=pinned, bytes=len(raw),
                  script_sha256=header['script_sha256'], trailer=end, rows=len(events),
                  runtime={f: header.get(f) for f in ('device', 'torch_version', 'cuda_version')})
    return header, events, source


def scope(header, rows, meta, inventory, stage_dir):
    for field in ('schema', 'hardware', 'world', 'design', 'manifest_sha256', 'contract_sha256',
                  'tags', 'arms', 'gradient_policy'):
        require(header[field] == meta[field], f'R45 header mismatch: {field}')
    require(header['script_sha256'] in (STAGED, meta['script_sha256']), 'unknown R45 script_sha256')
    models = header['arm_sps']
    require(models and all(meta['arm_sps'][m] == widths for m, widths in models.items()), 'SP domain drift')
    seen = {knot(row) for row in rows}
    n = header['budget']['knots']
    if 'r61_keys' in header:
        keys = {knot(row) for row in header['r61_keys']}
        require(len(keys) == len(header['r61_keys']), 'duplicate declared keys')
    else:
        # Original R45 has no stages field. An interrupted multi-stage run can
        # lack entire stages. Infer those only if its budget gives a unique match.
        stages = {k.resolution for k in seen}
        if not stages and stage_dir in r45.STAGES:
            stages.add(stage_dir)
        candidates = [set(group) for size in range(1, len(r45.STAGES) + 1)
                      for group in combinations(r45.STAGES, size) if stages <= set(group)]
        plans = [{k for k in inventory if k.model in models and k.resolution in group}
                 for group in candidates]
        matches = [plan for plan in plans if len(plan) == n]
        if len(matches) == 1:
            keys = matches[0]
        else:  # A complete, externally targeted retry may have a smaller budget.
            require(n == len(seen), 'ambiguous R45 stage budget')
            keys = seen
    require(n == len(keys) > 0 and seen <= keys <= inventory.keys() and
            all(k.model in models for k in keys), 'ambiguous budget or unplanned R45 key')
    return keys


def classify(row, expected):
    require(row['kind'] in ('measured_knot', 'failed_knot'), 'unexpected R45 event')
    # Placement and round numbers are run-local. Keep them verbatim after rescheduling.
    for field, value in expected.items():
        if field not in ('round', 'ranks', 'concurrent_lanes'):
            require(row[field] == value, f'R45 row mismatch: {field}')
    records = row['rank_records']
    require(tuple(row['ranks']) in r45.lanes(row['world'], row['sp']) and
            [r['rank'] for r in records] == row['ranks'], 'bad rank placement')
    if any(r.get('oom') or r.get('status') == 'oom' for r in [row, *records]):
        require(row['kind'] == 'failed_knot', 'OOM marked measured')
        return 'oom'
    if row['kind'] == 'failed_knot':
        require(row['status'] != 'ok', 'failed knot marked ok')
        return row['status']
    audit = r45.receipt(row, records)
    require(audit['status'] == 'ok' and audit == row, 'invalid measured receipt')
    return 'ok'


def merge(paths):
    sources, expected, workers = [], set(), set()
    attempts = defaultdict(dict)
    for path in sorted(map(Path, paths)):
        header, rows, source = read_stream(path)
        workers.update(header.get('source_script_sha256s', [header['script_sha256']]))
        if not sources:
            hw, cpu = header['hardware'], header['tags']['DIT']['cpu_offload']
            meta, rounds = r45.plan(hw, r45.MODELS, list(r45.STAGES), header['design'], cpu)
            inventory = {knot(r): r for i, batch in enumerate(rounds) for r in r45.describe(meta, i, batch)}
        keys = scope(header, rows, meta, inventory, path.parent.name)
        expected.update(keys)
        counts = Counter()
        for row in rows:
            key = knot(row)
            status = classify(row, inventory[key])
            counts[status] += 1
            variants = attempts[key]
            extra = row.pop('r61_additional_oom', [])
            for record in extra:
                require(status == 'oom' and knot(record) == key and classify(record, inventory[key]) == 'oom',
                        'inconsistent additional OOM')
                variants[encode(record)] = ('oom', record)
            text = encode(row)
            if status == 'ok' and text not in variants and any(s == 'ok' for s, _ in variants.values()):
                raise ValueError(f'conflicting ok receipts: {key}')
            variants[text] = (status, row)
        source.update(expected=len(keys), counts=dict(counts), stages=sorted({k.resolution for k in keys}))
        sources.append(source)

    merged, requests, oom, blocked = [], [], [], []
    totals = Counter()
    ordered = sorted(expected, key=lambda k: tuple(asdict(k).values()))
    priority = {'oom': 0, 'ok': 1, 'invalid_window': 2}
    for key in ordered:
        variants = attempts.get(key, {})
        if variants:
            # An OOM is a boundary even if a later file reports success at the same key.
            ranked = sorted(variants, key=lambda text: (priority.get(variants[text][0], 3), text))
            status, row = variants[ranked[0]]
            other_ooms = [variants[t][1] for t in ranked[1:] if variants[t][0] == 'oom']
            if other_ooms:
                row = dict(row, r61_additional_oom=other_ooms)
            merged.append(row)
        else:
            status = 'missing'
        totals[status] += 1
        if status == 'ok':
            continue
        if status == 'oom':
            oom.append(asdict(key))
            continue
        request = dict(asdict(key), reason=status)
        if status == 'invalid_window':
            request['min_window_ms'] = min(r['window_ms'] for r in row['rank_records'])
        (requests if allowed(hw, key) else blocked).append(request)

    models = {k.model for k in expected}
    require(workers and workers <= {STAGED, meta['script_sha256']}, 'unknown R45 source revision')
    workers = sorted(workers)
    meta.update(kind='run_header', budget={'knots': len(expected)},
                arm_sps={m: meta['arm_sps'][m] for m in models},
                replay_blocked_models=[m for m in meta['replay_blocked_models'] if m in models],
                script_sha256=workers[0] if len(workers) == 1 else meta['script_sha256'],
                source_script_sha256s=workers, r61_sha256=sha(Path(__file__).read_bytes()),
                r61_keys=[asdict(k) for k in ordered])
    reset = all(s['trailer'].get('reset_ack') is True for s in sources)
    end = dict(kind='run_end', reset_ack=reset, complete=reset and totals['ok'] == len(expected))
    retry = dict(hardware=hw, design=meta['design'], cpu_offload=cpu, requests=requests,
                 manifest_sha256=meta['manifest_sha256'], contract_sha256=meta['contract_sha256'])
    report = dict(hardware=hw, inputs=sources, expected=len(expected), counts=dict(totals),
                  rows=len(merged), retries=len(requests), oom_keys=oom, excluded_sp_lt_4=blocked,
                  duplicate_rows=sum(s['rows'] for s in sources) - len(merged),
                  r61_sha256=meta['r61_sha256'], trailer=end)
    if hw == RTX:
        report['safe_pilot_command'] = PILOT_COMMAND
    return [meta, *merged, end], report, retry


def write_merge(args):
    outputs = [args.out_merged, args.out_retry, args.out_report]
    targets = {p.resolve() for p in outputs}
    require(len(targets) == 3 and targets.isdisjoint(p.resolve() for p in args.inputs), 'output path collision')
    require(all(not p.exists() and not p.is_symlink() for p in outputs), 'choose fresh output files')
    events, report, retry = merge(args.inputs)
    data = (''.join(encode(row) + '\n' for row in events)).encode()
    retry_data = (json.dumps(retry, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    report.update(merged_sha256=sha(data), retry_sha256=sha(retry_data))
    report_data = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()
    for path, raw in zip(outputs, (data, retry_data, report_data)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            stream.write(raw)
        require(sha(path.read_bytes()) == sha(raw), f'output SHA256 mismatch: {path}')
    print(report['hardware'], report['counts'], 'retries', report['retries'], report['merged_sha256'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--inputs', nargs='+', type=Path)
    mode.add_argument('--hunyuan-5090', action='store_true', help='Hunyuan pilot, SP >= 4, all three stages')
    mode.add_argument('--retry-requests', type=Path, help='select only requests from an R61 retry JSON')
    for name in ('out-merged', 'out-report', 'out-retry', 'out'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--execute', action='store_true', help='explicit torchrun worker only, requires --out')
    parser.add_argument('--cpu-offload', action='store_true', help='enable symmetric DIT activation offload for --hunyuan-5090')
    args = parser.parse_args(argv)
    outputs = (args.out_merged, args.out_report, args.out_retry)
    try:
        if args.inputs:
            require(all(outputs) and not args.execute and not args.out and not args.cpu_offload,
                    'merge requires --out-merged, --out-report and --out-retry only (fresh files)')
            write_merge(args)
        else:
            require(not any(outputs) and args.execute == bool(args.out), 'use --execute and --out together')
            require(not (args.retry_requests and args.cpu_offload), 'retry JSON already specifies cpu_offload')
            retry = json.loads(args.retry_requests.read_bytes()) if args.retry_requests else None
            require(args.hunyuan_5090 or isinstance(retry, dict), 'expected a retry document')
            meta, rounds = targeted_plan(retry, cpu_offload=args.cpu_offload)
            if args.execute:
                return r45.execute(meta, rounds, args.out)
            print(encode(dict(meta, kind='plan', gpu_executed=False)))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

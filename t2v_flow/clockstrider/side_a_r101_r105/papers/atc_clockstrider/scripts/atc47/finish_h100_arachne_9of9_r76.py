#!/usr/bin/env python3
"""CPU-only R76 H100 one-knot request, R61 merge and R72 rebuild."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_arachne_3model_monotonic_r72 as r72  # noqa: E402 - isolated Python

core, r37, r45, r61 = r72.core, r72.r37, r72.r45, r72.sparse.r61
require = core.require
FINGERPRINT = '11489c082f920c50798d11a36b346de778bf5841505d9b502250e0f0c31a35fb'
MODELS = ('wan21_1_3b', 'cogvideox_5b', 'hunyuan_60l')
FRAMES = {'360p': [13, 33, 65], '720p': [5, 25, 49], '1080p': [5, 17, 33]}
ROOT = HERE.parents[3]
OUT = r72.NOTES / 'r76_arachne_turnkey'
RETRY = OUT / 'h100_cogvideox_720p_1knot_retry.json'
BASE = r72.DEFAULT_PROFILES[8]
OLD = r72.NOTES / 'r72_evidence/arachne_main'
KEY = ('cogvideox_5b', '720p', 1280, 720, 'VAE', 1, 5, 3, 1980)
COMMAND = ('PYTHONPATH=/mnt/nvme_pool/yp/clockstrider_h100_f1_atc08:'
           '/mnt/nvme_pool/yp/clockstrider_h100_curves_atc11/common:${PYTHONPATH:-} '
           'PYTHONDONTWRITEBYTECODE=1 torchrun --standalone --nnodes=1 --nproc-per-node=8 '
           f'{Path(r61.__file__).relative_to(ROOT)} --retry-requests {RETRY.relative_to(ROOT)} '
           f'--execute --out {OUT.relative_to(ROOT)}/h100_1knot_r76.jsonl')


def guard():
    require(r37.fingerprint() == FINGERPRINT, 'R37 fingerprint drift')
    require(r72.MODELS == MODELS and r72.RESOLUTIONS == tuple(FRAMES), 'canonical scope drift')


def output(path):
    path = Path(path).resolve()
    require(not any(p in {f'r{i}_evidence' for i in (53, 57, 58, 61, 66, 67, 69, 72)}
                    for p in path.parts), 'protected evidence directory')
    return path


def emit(path, doc):
    path = output(path)
    if path.exists():
        require(core.read(path) == doc, f'{path} differs, choose a fresh destination')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as stream:
        json.dump(doc, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def request():
    guard()
    marker = core.read(OLD.parent / 'arachne_missing_knot.json')
    require(marker == dict(fields=list(r45.KEY), missing={a: [list(KEY)] for a in ('baseline', 'cs')}),
            'R72 missing knot drift')
    require(core.sha(BASE) == core.read(BASE.parent / 'report.json')['merged_sha256'], 'R61 base drift')
    _, report, retry = r61.merge([BASE])
    require(report['counts'] == {'ok': 241, 'invalid_window': 1} and
            retry == core.read(BASE.parent / 'retry_requests.json'), 'unexpected R61 input')
    meta, rounds = r61.targeted_plan(retry)
    require(meta['world'] == 8 and meta['design'] == 'pilot' and not retry['cpu_offload'] and
            meta['contract_sha256'] == FINGERPRINT and
            [k for batch in rounds for _, k in batch] == [r45.Knot(*KEY)], 'wrong retry scope')
    return retry


def verify_matrix(plan, world):
    guard()
    hw = 'h100_8g' if world == 8 else 'rtx5090_16g'
    cells = {f'{hw}__{m}__{r45.STAGES[r][0]}': (m, r) for m in MODELS for r in FRAMES}
    require(plan['world_size'] == world and set(plan['cells']) == set(cells), 'expected canonical 9 cells')
    for name, (model, res) in cells.items():
        cell = plan['cells'][name]
        require(cell['status'] == 'READY_CPU' and (cell['model'], cell['resolution']) == (model, res),
                f'{name} not ready: {cell.get("reason", cell["status"])}')
        stage = cell['stage']
        design = r72.anchor_design(stage, res)
        require(stage['world_size'] == world and name == hw + '__' + stage['stage'] and
                cell['anchors'] == {a: [list(k) for k in design[a]] for a in ('baseline', 'cs')},
                f'{name}: anchor drift')
        base = design['baseline']
        require(sorted({k[6] for k in base}) == FRAMES[res] and
                all(k[-1] == r37.GRIDS[world][0] for k in base), f'{name}: baseline leak')
        require(any(k[-1] != r37.GRIDS[world][0] for k in design['cs']), 'missing frequency pair')
        require(len(cell['rows']) == 60, 'expected 10+50 rows')
        for i, row in enumerate(cell['rows']):
            require(row['iter'] == i and row['warmup'] is (i < 10) and
                    row['source']['phase'] == ('warmup' if i < 10 else 'measure'), 'wrong 10+50 split')
            require(all(t['args']['target_sm_mhz'] == 0 for t in row['Base']['tasks']), 'locked baseline')
    return dict(READY_CPU=len(cells), baseline_locked_rows=0, typical_frames=FRAMES, fingerprint=FINGERPRINT)


def incremental(paths):
    """Reuse only hash-verified unaffected cells. R72 builds each cell in isolation."""
    require(r72.check_bundle(OLD)['status'] == {'READY_CPU': 8, 'BLOCKED_MISSING_KNOTS': 1},
            'unexpected previous bundle')
    plan, report = core.load_bundle(OLD)
    require(report['sources'][str(BASE)] == core.sha(BASE), 'different previous profile')
    sources = [*report.pop('sources'), OLD / 'plans.json', OLD / 'summary.json', *paths]
    data, report['inputs'] = r72.load_profiles(paths, 8)
    name = 'h100_8g__cogvideox_5b__Stage2_720p'
    stage = r72.g.trace(core.read(r72.g.MANIFEST), name)
    require(plan['cells'][name]['missing_knots'] == {a: [list(KEY)] for a in ('baseline', 'cs')},
            'different previous gap')
    _, cell, info = r72.build_cell((name, stage, KEY[1], {k: v for k, v in data.items() if k[:2] == KEY[:2]}))
    plan['cells'][name] = cell
    report['cells'][name] = info
    report['rebuilt'] = [name]
    pooled = [c for c, value in report['cells'].items() if value.get('oracle_complete')]
    report['pooled_cells'] = pooled
    report['pooled_oracle'] = core.summarize([r for c in pooled for r in plan['cells'][c]['rows']]) if pooled else None
    return plan, report, sources


def rebuild(path, out):
    retry = request()
    out = output(out)
    require(not out.exists(), 'choose a fresh bundle directory')
    header, rows, src = r61.read_stream(path)
    meta, _ = r61.targeted_plan(retry)
    require(all(header[k] == v for k, v in meta.items()) and len(rows) == 1 and
            r61.knot(rows[0]) == r45.Knot(*KEY) and src['trailer'].get('reset_ack') is True and
            src['trailer'].get('complete') is True, 'expected one complete, reset R61 retry')
    paths = [BASE, path.resolve()]
    events, merged, remaining = r61.merge(paths)
    require(merged['counts'] == {'ok': 242} and events[-1]['complete'] and not remaining['requests'],
            'retry did not close the H100 gap')
    os.environ.setdefault('GA_NUM_CORES', '1')
    plan, report, sources = incremental(paths)
    result = verify_matrix(plan, 8)
    raw = ''.join(r61.encode(row) + '\n' for row in events).encode()
    report.update(r76=result, merged_sha256=r45.sha(raw))
    core.save_bundle(out, plan, report, [*sources, __file__, r61.__file__, r45.__file__])
    with (out / 'merged_h100_r76.jsonl').open('xb') as stream:
        stream.write(raw)
    require(r72.check_bundle(out)['status'] == {'READY_CPU': 9}, 'R72 bundle admission failed')
    return dict(result, bundle=str(out), merged=merged['counts'], gpu_executed=False)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--merge-and-rebuild', type=Path, metavar='NEW_KNOT_JSONL')
    ap.add_argument('--out', type=Path, default=OUT / 'h100_arachne_9of9_bundle')
    args = ap.parse_args(argv)
    if args.merge_and_rebuild:
        print(json.dumps(rebuild(args.merge_and_rebuild, args.out)))
    else:
        emit(RETRY, request())
        print('Verified', RETRY, '\nOn non-privileged H100 from the staged repository root:\n' + COMMAND)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

"""CPU-only R72 admission, frozen-action reporting and file receipts."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

ARMS = ('Base', 'Stage1_Plan', 'Stage2_JointDVFS', 'Stage3_ClosedLoop')
METRICS = ('T_ms', 'E_j', 'B_gpu_s')


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    with Path(path).open('x') as out:
        json.dump(data, out, sort_keys=True, allow_nan=False, separators=(',', ':'))
        out.write('\n')
    return sha(path)


def anchor_sets(baseline, cs, held):
    for values in (baseline, cs, held):
        require(values and len(values) == len(set(values)) and all(type(x) is int and x > 0 for x in values),
                'anchors must be distinct positive integers')
    require(len(baseline) >= 3 and len(cs) >= 3, 'need at least three calibration anchors')
    require(not (set(baseline) | set(cs)) & set(held), 'calibration/validation anchor overlap')


def weak(candidate, base):
    return all(candidate[k] <= base[k] for k in METRICS)


def strict(candidate, base, stage1, energy_guard=0.):
    return (candidate['T_ms'] <= min(base['T_ms'], stage1['T_ms'])
            and candidate['E_j'] < min(base['E_j'], stage1['E_j']) - max(1e-8, 1e-12 * base['E_j'])
            and candidate['B_gpu_s'] <= base['B_gpu_s']
            and candidate['E_j'] <= (1 - energy_guard) * min(base['E_j'], stage1['E_j']))


def select(base, boost_menu, joint_menu, *, energy_guard=0., balanced=False):
    """Menus contain sparse-model forecasts only. Fallback is not a strict win."""
    base_s = base['forecast']
    stage1 = min((p for p in boost_menu if weak(p['forecast'], base_s)
                  and (not balanced or p['forecast']['E_j'] <= (1-energy_guard)*base_s['E_j'])),
                 key=lambda p: (p['forecast']['T_ms'], p['forecast']['E_j'], p['forecast']['B_gpu_s']),
                 default=base)
    candidates = [p for p in joint_menu if strict(p['forecast'], base_s, stage1['forecast'], energy_guard)]
    stage2 = min(candidates, key=lambda p: (p['forecast']['T_ms']*p['forecast']['E_j'],
                                           p['forecast']['B_gpu_s']), default=stage1)
    return dict(zip(ARMS, map(copy.deepcopy, (base, stage1, stage2, stage2)))), dict(
        stage1_abstained=stage1 is base, stage2_abstained=not candidates,
        stage2_strict=bool(candidates), energy_guard_frac=energy_guard,
        stage3_projection='Stage2 frozen action; online benefit unobserved')


def signature(plan):
    if 'groups' in plan:
        layout = [(g['sp'], g['ranks'], g['seq_ids']) for g in plan['groups']]
        clocks = [(r, g['target_sm_mhz']) for g in plan['groups'] for r in g['ranks']]
    else:
        layout = [(t['name'], t['gpus'], t.get('dependencies', []), t['args']['sp']) for t in plan['tasks']]
        clocks = [(t['name'], t['args']['target_sm_mhz']) for t in plan['tasks']]
    return layout, clocks


def changes(rows, arm, reference='Base'):
    counts = dict(n=len(rows), k=0, I=0, P=0, B=0, clock_only=0)
    for row in rows:
        p, f = signature(row[arm])
        q, h = signature(row[reference])
        placement, clock = p != q, f != h
        counts['k'] += placement
        counts['B' if placement and clock else 'P' if placement else 'clock_only' if clock else 'I'] += 1
    return counts


def summarize(rows):
    rows = [r for r in rows if not r['warmup']]
    result = dict(n=len(rows), changes={a: changes(rows, a) for a in ARMS[1:]},
                  transitions={a: changes(rows, a, ARMS[i-1]) for i, a in enumerate(ARMS) if i},
                  stage2_abstentions=sum(r['guard']['stage2_abstained'] for r in rows))
    for view in ('forecast', 'oracle'):
        totals = {a: {k: math.fsum(r[a][view][k] for r in rows) for k in METRICS} for a in ARMS}
        pairs = {}
        for i, arm in enumerate(ARMS[1:], 1):
            prev = ARMS[i-1]
            lhs, rhs = totals[arm], totals[prev]
            pairs[arm] = dict(reference=prev,
                delta_T_pct=100*(lhs['T_ms']/rhs['T_ms']-1) if rhs['T_ms'] else None,
                delta_E_pct=100*(lhs['E_j']/rhs['E_j']-1) if rhs['E_j'] else None,
                delta_B_gpu_s=lhs['B_gpu_s']-rhs['B_gpu_s'],
                weak_count=sum(weak(r[arm][view], r[prev][view]) for r in rows),
                strict_joint_count=sum(strict(r[arm][view], r['Base'][view], r['Stage1_Plan'][view]) for r in rows),
                pooled_weak=weak(lhs, rhs),
                pooled_joint_strict=strict(lhs, totals['Base'], totals['Stage1_Plan']))
        result[view] = dict(totals=totals, transitions=pairs,
                           stage2_joint_strict_count=sum(strict(r['Stage2_JointDVFS'][view], r['Base'][view],
                                                                r['Stage1_Plan'][view]) for r in rows))
    return result


def hook_config(kind, world):
    name = 'FlexSP' if kind == 'flexsp' else 'Arachne'
    module = 'flexsp_closed_loop_l2_r68' if kind == 'flexsp' else 'arachne_closed_loop_l2_r68'
    return dict(module=module, factory=name+'ClosedLoopL2', world_size=world,
                enabled=True, zero_extra_cuda_sync=True, observations='existing completed timing records',
                guard_fallback='clear history; preserve Stage2 clocks', reset='per cell and arm block',
                offline_projection='identical to Stage2; no fabricated feedback gain')


def save_bundle(out, plan, report, sources):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    report = dict(report, sources={str(Path(p).resolve()): sha(p) for p in sources})
    report['plans_sha256'] = write(out/'plans.json', plan)
    write(out/'summary.json', report)
    with (out/'SHA256SUMS').open('x') as f:
        for name in ('plans.json', 'summary.json'):
            f.write(f'{sha(out/name)}  {name}\n')
    return report


def load_bundle(directory):
    directory = Path(directory)
    lines = (directory/'SHA256SUMS').read_text().splitlines()
    require(len(lines) == 2, 'bundle manifest cardinality')
    names = set()
    for line in lines:
        digest, name = line.split('  ')
        require(name in ('plans.json', 'summary.json') and name not in names, 'invalid bundle manifest')
        require(sha(directory/name) == digest, 'bundle SHA-256 mismatch: '+name)
        names.add(name)
    plan, report = read(directory/'plans.json'), read(directory/'summary.json')
    require(report['plans_sha256'] == sha(directory/'plans.json'), 'plan receipt mismatch')
    for path, expected in report['sources'].items():
        require(sha(path) == expected, 'source drift: '+path)
    return plan, report


def parse_anchors(value):
    return tuple(int(x) for x in value.split(','))

#!/usr/bin/env python3
"""Preflight the entire R103 matrix locally, then optionally resume one R53 site."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
NOTES = HERE.parents[2] / 'icml27_clockstrider/notes'
TURNKEY = NOTES / 'r76_arachne_turnkey'
sys.path[:0] = [str(HERE), str(HERE.parent / 'atc48')]
import analyze_ring_vs_ulysses_r104 as analysis  # noqa: E402
import bench_matched_sp_ring_vs_ulysses_r104 as bench  # noqa: E402
import exec_arachne_upstream_flow_w16_r104 as w16  # noqa: E402
import launch_profiles_r53 as site  # noqa: E402

upstream = w16.upstream
require = w16.require
MODELS = ('cogvideox_5b', 'wan21_1_3b', 'hunyuan_60l')
ARMS = {'4arm': upstream.d.ARMS, 'cl': ('CS_L1L2_ClosedLoop',)}
WORLD = {'5090': 16, 'h100': 8}
PREFIX = {'5090': 'rtx5090_16g', 'h100': 'h100_8g'}
MANIFEST = {
    '5090': '4eec8d4fa05458bb6840aca4ea37c38cbf6eb57453350591c48c03c4d02adf16',
    'h100': '3808ba51f691c3705c3ec3e5602ba3377eda9d2347718bc577bcb9ed27502f25',
}
PYTHON = [sys.executable, '-IB']


@dataclass(frozen=True)
class Block:
    family: str
    plan: Path
    digest: str
    mode: str
    offload: bool

    @property
    def cell(self):
        return self.plan.stem.split('__', 1)[1]

    @property
    def world(self):
        return WORLD[self.family]

    def command(self):
        runner = w16 if self.world == 16 else upstream
        cmd = [*PYTHON, runner.__file__, '--world-size', str(self.world), '--device-family', self.family,
               '--plans', str(self.plan), '--sha256', self.digest]
        if self.offload:
            cmd.append('--save-on-cpu')
        if self.mode == 'cl':
            cmd.append('--closed-loop-l2')
        return cmd


def audit_bundle(path, family, cell, offload, forecast):
    bundle = json.loads(path.read_bytes())
    stage = bundle['stage']
    require(stage['stage'] == cell and stage['world_size'] == WORLD[family]
            and bundle['status'] == 'READY' and bundle['save_on_cpu'] is offload
            and bundle['cpu_offload'] is offload, f'{path.name}: wrong bundle or offload')
    heads = upstream.d.r9.MODELS[cell.split('__')[0]][1]
    tasks = pure = nat_nz = 0
    locks = Counter()
    for pair in bundle['receipts']['plans']:
        for arm, label, field in (('native', 'L2', 'l2_sm_mhz'), ('cs', 'Joint', 'target_sm_mhz')):
            for task in pair['arms'][arm]['tasks']:
                args = task['args']
                sp = args['sp']
                require(sp == len(task['gpus']) and sp in stage['sps'], 'invalid task width')
                tasks += 1
                pure += sp // math.gcd(sp, heads) == 1
                nat_nz += arm == 'native' and args['target_sm_mhz'] != 0
                if args[field]:
                    locks[f'{label}_MHz_{args[field]}'] += 1
    expected = {k: v for k, v in forecast['counts'].items() if '_MHz_' in k}
    require(tasks == pure == forecast['audit']['tasks'] and nat_nz == 0 and dict(locks) == expected,
            f'{cell}: Ulysses, Native or guarded clocks disagree with R103')
    l2_count = sum(v for k, v in locks.items() if k.startswith('L2_MHz_'))
    print(f'{cell} r=1 {pure}/{tasks} nat_nz={nat_nz} l2_sm_mhz_nonzero={l2_count} '
          f'locks={dict(sorted(locks.items()))}')


def matrix(family):
    folder = TURNKEY / f'{family}_9of9_r103_inputs/per_cell_s2'
    raw = (folder / 'SHA256SUMS').read_bytes()
    require(sha256(raw).hexdigest() == MANIFEST[family], f'{family}: SHA256SUMS changed')
    hashes = {name: h for h, name in map(str.split, raw.decode().splitlines())}
    cells = [(model, stage) for model in MODELS for stage in w16.STAGES]
    names = [f'{PREFIX[family]}__{m}__{s}.json' for m, s in cells]
    require(set(names) == hashes.keys() == {p.name for p in folder.glob('*.json')}, 'wrong cell matrix')
    forecasts = json.loads((NOTES / 'r103_optimal_method_hardening/sealed.json').read_bytes())['cells']
    blocks = []
    for (model, stage), name in zip(cells, names, strict=True):
        path = folder / name
        require(not path.is_symlink() and sha256(path.read_bytes()).hexdigest() == hashes[name],
                f'{name}: SHA256SUMS mismatch')
        offload = family == '5090' and w16.needs_offload(model, stage)
        audit_bundle(path, family, f'{model}__{stage}', offload, forecasts[path.stem])
        blocks.extend(Block(family, path, hashes[name], mode, offload) for mode in ARMS)
    print(f'{family} SHA256SUMS 9/9 OK')
    return blocks


def check_block(block):
    # Exercising the packaging path matters for the private W16 Wan contract.
    with TemporaryDirectory() as temp:
        stage = Path(temp) / 'stage'
        cmd = [*block.command(), '--check', '--stage-dir', str(stage)]
        proof = json.loads(subprocess.check_output(cmd))
        argv = json.loads((stage / 'argv.json').read_bytes())
        require(proof['check'] == 'PASS' and proof['staged'] and proof['dry_run']
                and proof['gpu_executed'] is False and proof['transport_calls'] == 0
                and proof['stage'] == block.cell and proof['plans_sha256'] == block.digest
                and proof['fingerprint'] == upstream.PIN and proof['FLOP_r'] == '1.0000'
                and proof['world_size'] == block.world and proof['device_family'] == block.family
                and proof['transport']['multi_broker'] is True and proof['allow_ring_fallback'] is False
                and proof['counts'] == {arm: {'warmup': 10, 'measure': 50} for arm in ARMS[block.mode]}
                and ('--save-on-cpu' in argv) == block.offload
                and ('--closed-loop-l2' in argv) == (block.mode == 'cl')
                and argv.count('--execute') == 1 and '--run' not in argv and '--allow-ring-fallback' not in argv,
                f'failed preflight for {block.cell} {block.mode}')
        # Confirm the self-contained worker sees the very same bundle and transport policy.
        argv[argv.index('--execute')] = '--check'
        isolated = json.loads(subprocess.check_output([*PYTHON, *argv], cwd=stage))
        require(isolated == dict(proof, staged=False), f'{block.cell} {block.mode}: staged proof drift')
    print(f'--check {block.cell} {block.mode} PASS FLOP_r={proof["FLOP_r"]} '
          f'save_on_cpu={block.offload} multi_broker=True ring_fallback=False isolated_check=PASS')
    return proof['transport']


def verify_nodes(folder, family):
    nodes = range(WORLD[family] // 8)
    codes = 'NODE_RCS=' + ','.join('0' for _ in nodes)
    require((folder / 'node_rcs.txt').read_text().strip() == codes, f'{folder}: node failure')
    expected = {folder / f'post_reset_{rank}.csv' for rank in nodes}
    require(set(folder.glob('post_reset_*.csv')) == expected, f'{folder}: incorrect reset set')
    for path in expected:
        site.idle(path.read_text(), family)


def verify_result(folder, block, transport):
    verify_nodes(folder, block.family)
    doc = json.loads((folder / upstream.RESULT).read_bytes())
    require(doc['device'] == block.family and doc['world_size'] == block.world
            and doc['cell_id'] == block.cell and doc['plans_sha256'] == block.digest
            and doc['fingerprint'] == upstream.PIN and doc['save_on_cpu'] is block.offload
            and doc['allow_ring_fallback'] is False and doc['switch_ms'] == 15
            and doc['transport'] == transport and doc['transport']['multi_broker'] is True
            and set(doc['arms']) == set(ARMS[block.mode]), f'{folder}: wrong result identity or policy')
    # Rebuild the official receipt, including completed IDs, per-arm vectors and plan evidence.
    model = block.cell.split('__')[0]
    flow = w16.executor(model) if block.world == 16 else upstream
    bundle = json.loads(block.plan.read_bytes())
    config, pairs = flow.d.preflight(bundle, block.world)
    api = upstream.Replay(block.world, closed_loop=block.mode == 'cl').api
    samples = {arm: data['iterations'] for arm, data in doc['arms'].items()}
    expected = api.result(bundle, config, pairs, samples)
    require(all(doc[key] == value for key, value in expected.items()), f'{folder}: receipt mismatch')
    for arm, rows in samples.items():
        for row in rows:
            require(row['code_path'] == 'exec_arachne_upstream_flow_r102._replay'
                    and all(isinstance(r['transport'], dict) for r in row['ranks']), 'missing broker records')
            source = config['plans'][row['iter']]
            observed = upstream.d.observation(source, row['ranks'], block.world)
            for key in ('time_s', 'energy_j', 'requested_mhz', 'clips'):
                require(row[key] == observed[key], f'{folder}: {arm} rank mismatch for {key}')
            if arm in ('Native', 'L1'):
                require(not any(mhz for rank in row['requested_mhz'] for mhz in rank), 'Boost arm locked')


def resume(parent, pattern, verify, launch):
    """Keep failed attempts. Never accept a stale receipt for a new invocation."""
    require(parent.resolve() == parent, f'output path contains symlink: {parent}')
    before = set(parent.glob(pattern))
    for folder in sorted(before):
        require(not folder.is_symlink(), f'linked attempt: {folder}')
        try:
            verify(folder)
        except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError) as exc:
            print(f'INCOMPLETE {folder.name}: {exc}')
        else:
            print(f'SKIP verified {folder}')
            return
    print(f'RUN {parent}')
    launch()
    new = set(parent.glob(pattern)) - before
    require(len(new) == 1, f'{parent}: expected exactly one fresh attempt')
    folder = new.pop()
    verify(folder)
    print(f'PASS {folder}')


def run_block(root, block, transport):
    parent = root / block.plan.stem / block.mode
    cmd = [*block.command(), '--output-parent', str(parent), '--run']
    resume(parent, 'r102-arachne-*', lambda folder: verify_result(folder, block, transport),
           lambda: subprocess.run(cmd, check=True))


def micro_package(family):
    # R53 redirects --out to profile.jsonl on the two-node site. Use the same name on H100.
    script = Path(bench.__file__)
    flags = ['--world-size', str(WORLD[family]), '--device-family', family]
    plan = json.loads(subprocess.check_output([*PYTHON, script, *flags, '--check']))
    require(plan['world_size'] == WORLD[family] and plan['device_family'] == family
            and plan['measured'] is False and plan['pairs'], 'wrong microbenchmark plan')
    prefix = upstream.r75.PREFIX
    argv = [prefix + 'common/' + script.name, *flags, '--execute', '--out', 'profile.jsonl']
    files = {'node.sh': site.NODE.read_bytes(), 'argv.json': (json.dumps(argv) + '\n').encode(),
             argv[0]: script.read_bytes()}
    if family == 'h100':
        files['worker.py'] = site.WORKER
    for name, digest in plan['source_sha256'].items():
        path = ('atc47/' if name == 'arachne_d46_models.py' else 'atc48/') + name
        raw = (HERE.parent / path).read_bytes()
        require(sha256(raw).hexdigest() == digest, f'microbenchmark source drift: {name}')
        files[prefix + path] = raw
    files['SHA256SUMS'] = ''.join(f'{sha256(raw).hexdigest()}  {name}\n'
                                for name, raw in sorted(files.items())).encode()
    print(f'--check matched-SP {family} PASS pairs={len(plan["pairs"])}')
    return files, argv, plan


def verify_micro(folder, family, plan):
    verify_nodes(folder, family)
    path = folder / 'matched_sp.json'
    analysis.matched(path)  # R104 checks rank coverage, both paths, aggregates and loaded reset clocks.
    data = json.loads(path.read_bytes())
    data.pop('post_reset')
    data['measured'] = False
    for pair in data['pairs']:
        pair['arms'] = [{k: arm[k] for k in ('method', 'u', 'r')} for arm in pair['arms']]
    require(data == plan, 'incomplete or different matched-SP matrix')


def run_micro(family, package):
    files, argv, plan = package
    parent = NOTES / 'r104_ring_vs_ulysses_comparison' / f'{family}_matched_sp'

    def launch():
        folder = parent / ('r105-matched-' + secrets.token_hex(8))
        upstream.r75.stage(folder / 'stage', files)
        site.launch(family, folder, files, argv, ['profile.jsonl'])
        (folder / 'profile.jsonl').rename(folder / 'matched_sp.json')

    resume(parent, 'r105-matched-*', lambda folder: verify_micro(folder, family, plan), launch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('family', choices=WORLD)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='CPU checks only (default)')
    mode.add_argument('--execute', action='store_true', help='run remaining blocks on the R53 site')
    parser.add_argument('--with-microbench', action='store_true')
    args = parser.parse_args(argv)
    os.environ.update(ENABLE_MULTI_BROKER='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', GA_NUM_CORES='1')
    family = args.family
    require(len(site.HOSTS[family]) * 8 == WORLD[family], 'unexpected site size')
    checked = [(block, check_block(block)) for block in matrix(family)]
    require(len(checked) == 18, 'incomplete campaign')
    micro = micro_package(family) if args.with_microbench else None
    print(f'{family} preflight PASS 18/18 blocks')
    if not args.execute:
        return
    root = TURNKEY / f'{family}_9of9_r103_broker_live'
    require(root.resolve() == root, 'linked campaign root')
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.r105.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for block, transport in checked:
            run_block(root, block, transport)
        if micro:
            run_micro(family, micro)
    print(f'{family} campaign verified 18/18 blocks')


if __name__ == '__main__':
    main()

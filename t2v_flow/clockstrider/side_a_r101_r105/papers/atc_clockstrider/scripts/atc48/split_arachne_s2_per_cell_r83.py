#!/usr/bin/env python3
"""Split READY_CPU R72 cells into checked, Stage2-clocked R75 plans (CPU only)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'atc47'), str(HERE.parent / 'common')]
import arachne_closed_loop_exec_r68 as r68  # noqa: E402
import exec_arachne_3model_monotonic_r75 as r75  # noqa: E402

require = r75.d.require
SCHEMA = 'arachne-3model-monotonic-r72-v1'


def executor(world, model):
    """Use R76's W16 Wan contract in a private R75 module, including on staged workers."""
    if (world, model) != (16, 'wan21_1_3b'):
        return r75
    # The R76 build adapter imports the CPU planner and profile inventory, which
    # aren't staged by R75. Reproduce only its contract with staged R37 widths.
    isolated = r68._private(r75)
    isolated.d = r68._private(r75.d)
    r9 = isolated.d.r9 = r68._private(r75.d.r9)
    original = r9.contract_for

    def contract_for(name, size, sps):
        if (size, name) != (16, 'wan21_1_3b'):
            return original(name, size, sps)
        require(type(size) is int and sps == r75.r37.WIDTHS[name] and r9.MODELS[name] == (30, 12, 128),
                'unexpected W16 Wan domain or geometry')
        contract = original(name, 8, sps)
        contract['ga']['total_gpus'] = 16
        contract['space']['vae_model'] = 'DefaultWan22VAEEncoder'
        return contract

    r9.contract_for = contract_for
    # R75 normally stages its own CLI. Bind the same private adapter on each
    # worker before R75.main revalidates the receipt, and hash the extra files.
    package = isolated.package

    def wan_package(*args, **kwargs):
        files, argv, proof, digest = package(*args, **kwargs)
        require(proof['world_size'] == 16 and proof['stage'].split('__')[0] == model,
                'expected a W16 Wan package')
        folder = r75.PREFIX + 'atc48/'
        files[folder + Path(__file__).name] = Path(__file__).read_bytes()
        argv[0] = folder + 'worker_r83.py'
        files[argv[0]] = (
            b'from split_arachne_s2_per_cell_r83 import executor\n'
            b'raise SystemExit(executor(16, "wan21_1_3b").main())\n'
        )
        files['argv.json'] = (json.dumps(argv) + '\n').encode()
        del files['SHA256SUMS']
        files['SHA256SUMS'] = ''.join(
            f'{hashlib.sha256(raw).hexdigest()}  {path}\n' for path, raw in sorted(files.items())
        ).encode()
        return files, argv, proof, digest

    isolated.package = wan_package
    return isolated


def overlay(cell):
    # The receipts belong to this freshly decoded cell. Keep the native DAG,
    # L2 lookup and paired GA evidence intact. Only CS receives the joint action.
    receipts = cell['receipts']
    for row, plan in zip(cell['rows'], receipts['plans'], strict=True):
        require(row['iter'] == plan['iter'] and row['source']['source_iter'] == plan['source_iter'],
                'Stage2 row and receipt IDs differ')
        native, cs = plan['arms']['native'], plan['arms']['cs']
        if 'Base' in row:
            require(row['Base']['tasks'] == native['tasks'], 'Native DAG differs from the frozen baseline')
        tasks = row['Stage2_JointDVFS']['tasks']
        digest = r75.d.r9.placement_hash(tasks)
        if digest == r75.d.r9.placement_hash(native['tasks']):
            cs['selected_seed'] = None
        else:
            seeds = [trial['seed'] for trial in cs['trials'] if trial['placement_sha256'] == digest]
            require(seeds, f"iter {row['iter']}: Stage2 placement outside paired GA budget")
            if cs['selected_seed'] not in seeds:
                cs['selected_seed'] = seeds[0]
        cs['tasks'] = tasks
    return dict(stage=cell['stage'], receipts=receipts, status='READY')


def validate(path, world, save_on_cpu):
    model = path.stem.split('__')[1]
    run = executor(world, model)
    _, config, pairs = run.load_plans(path, world)
    require(config['stage'] == path.stem.split('__', 1)[1], 'unexpected replay stage')
    counts = {}
    for closed, arms in ((False, run.d.ARMS), (True, (r68.CLOSED_LOOP,))):
        _, _, proof, _ = run.package(path, world, closed_loop=closed, save_on_cpu=save_on_cpu)
        require(proof['FLOP_r'] == '1.0000' and proof['counts'] == {
            arm: dict(warmup=10, measure=50) for arm in arms
        }, 'R75 work or arm coverage mismatch')
        counts.update(dict.fromkeys(arms, 0))
        schedule = r68.schedule if closed else run.d.schedule
        for _, arm, tasks, _ in schedule(pairs):
            for task in tasks:
                mhz = task['args']['target_sm_mhz']
                require(mhz in r68.RUNGS[world] and run.d.target(world, mhz) == mhz, 'invalid clock rung')
                counts[arm] += int(mhz != 0)
    require(counts['Native'] == 0, 'Native must be unlocked')
    require(counts['L1+L2'] == counts[r68.CLOSED_LOOP], 'closed-loop initial targets differ')
    return dict(cell=path.stem, world_size=world, stage=config['stage'], save_on_cpu=save_on_cpu,
                FLOP_r=proof['FLOP_r'], nat_nz=counts['Native'], nonzero=counts)


def split(plans, out):
    plan = r75.d.read(plans)
    world = plan['world_size']
    require(plan['schema'] == SCHEMA and world in (8, 16), 'expected an R72 W8/W16 bundle')
    r75.check_fingerprint()
    require(not out.exists() or (out.is_dir() and not any(out.iterdir())), 'choose an empty output directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    # Publish only after both replay modes pass for every ready cell.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        for name, cell in sorted(plan['cells'].items()):
            if cell['status'] != 'READY_CPU':
                continue
            stage = cell['stage']
            require(name == r75.r37.DEVICES[world] + '__' + stage['stage'] and Path(name).name == name,
                    'cell name/platform mismatch')
            path = Path(tmp) / (name + '.json')
            r75.d.save(path, overlay(cell))
            reports.append(validate(path, world, cell.get('cpu_offload', False)))
        require(reports, 'no READY_CPU cells')
        out.mkdir(exist_ok=True)
        for path in Path(tmp).iterdir():
            (out / path.name).hardlink_to(path)
    return reports


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--plans', type=Path, required=True, help='R72 bundle plans.json')
    parser.add_argument('--out', type=Path, required=True, help='new or empty per-cell directory')
    args = parser.parse_args(argv)
    for report in split(args.plans, args.out):
        print(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    main()

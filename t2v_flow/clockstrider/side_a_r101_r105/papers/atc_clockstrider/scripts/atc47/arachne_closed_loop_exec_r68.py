#!/usr/bin/env python3
"""Isolated D46 replay adapters. Default to CPU. Each feedback block starts cold."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from importlib import util
import json
from pathlib import Path
import sys
import time

# ruff: noqa: E402  (isolated Python resolves sibling modules explicitly)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arachne_d46 as d
import arachne_d46_worker as worker
from arachne_closed_loop_l2_r68 import ArachneClosedLoopL2, RUNGS

CLOSED_LOOP = 'CS_L1L2_ClosedLoop'
H100_COMMON = Path('/mnt/nvme_pool/yp/clockstrider_h100_atc07')


def schedule(pairs):
    for row, record in pairs:
        source = record['arms']['cs']
        world = source['contract']['ga']['total_gpus']
        tasks = source['tasks']
        d.require(all(d.target(world, t['args']['target_sm_mhz']) in RUNGS[world] for t in tasks),
                  'unsupported R68 clock')
        yield row, CLOSED_LOOP, tasks, row['phase'] == 'measure'


def clock_device(world, index, nv, handle):
    if world != 8:
        return worker.clock_device(world, index, nv, handle)
    sys.path.insert(0, str(H100_COMMON))
    import clockstrider_h100_common as common
    d.require(Path(common.__file__).resolve().parent == H100_COMMON, 'unexpected daemon client')
    # v4 resets only the local rank via NVML. A daemon zero may be a no-op.
    return d.v4._ClockDevice(common.ClockDaemonClient(), index, nv, handle)


class Offsets(worker.Telemetry):
    @contextmanager
    def measure(self):
        with super().measure():
            self.origin = time.perf_counter()
            yield

    def summary(self, phases):
        # v4 already recorded these timestamps. The parent consumes them below.
        for p in phases:
            p['start_ms'] = (p['start_s'] - self.origin) * 1000
            p['end_ms'] = (p['end_s'] - self.origin) * 1000
        return super().summary(phases)


def _private(module):
    """Use private module globals so concurrent users of the pinned imports see no hooks."""
    spec = util.spec_from_file_location('_r68_' + module.__name__, module.__file__)
    copy = util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    return copy


class Replay:
    def __init__(self, world, *, closed_loop=False, arms=d.ARMS, order=d.schedule):
        api, engine = _private(d), _private(worker)
        engine.d, engine.clock_device = api, clock_device
        api.ARMS, api.schedule = arms, order
        if closed_loop:
            loop = ArachneClosedLoopL2(world)
            api.ARMS, api.schedule = (CLOSED_LOOP,), schedule
            engine.Telemetry = Offsets

            def phases(dag, rank, world, dvfs, estimates, switch_ms):
                rows = d.phases(dag, rank, world, dvfs, estimates, switch_ms)
                if dvfs:
                    loop.apply(dag, rank, rows)
                return rows

            def observation(row, ranks, world):
                sample = d.observation(row, ranks, world)
                if row['phase'] == 'measure':
                    loop.observe(self.dags[row['iter']], sample)
                return sample

            api.phases, api.observation = phases, observation
        self.api, self.engine, self.world = api, engine, world

    def dry_run(self, config, pairs):
        return self.api.dry_run(config, pairs)

    def _prepare(self, pairs):
        if self.api.ARMS == (CLOSED_LOOP,):
            self.dags = {row['iter']: d.v4._Dag(tasks, self.world) for row, _, tasks, _ in schedule(pairs)}

    def replay(self, config, pairs, *args):
        self._prepare(pairs)
        return self.engine.replay(self.world, config, pairs, *args)

    def execute(self, config, pairs, bundle, args):
        d.require(bundle.get('status', 'READY') == 'READY', 'blocked forecast bundle')
        d.require(args.out and not args.out.exists(), 'need a new --out path')
        self.dry_run(config, pairs)
        self._prepare(pairs)
        # Bind arm selection into the stock cross-rank policy digest.
        self.engine.execute(self.world, config, pairs, dict(bundle, replay_arms=self.api.ARMS), args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plans', type=Path, required=True)
    parser.add_argument('--world-size', type=int, choices=(8, 16), default=8)
    parser.add_argument('--warmup-iters', type=int, default=10)
    parser.add_argument('--meas-iters', type=int, default=50)
    parser.add_argument('--switch-ms', type=float, default=15.)
    parser.add_argument('--save-on-cpu', action='store_true')
    parser.add_argument('--closed-loop-l2', action='store_true')
    parser.add_argument('--out', type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    try:
        d.v4.admit_phase(0, args.switch_ms)
        bundle = d.read(args.plans)
        config, pairs = d.preflight(bundle, args.world_size, args.warmup_iters, args.meas_iters)
        replay = Replay(args.world_size, closed_loop=args.closed_loop_l2)
        if args.execute:
            replay.execute(config, pairs, bundle, args)
        else:
            proof = replay.dry_run(config, pairs)
            if args.out:
                d.save(args.out, proof)
            print(json.dumps(proof, allow_nan=False))
    except (OSError, KeyError, TypeError, AttributeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()

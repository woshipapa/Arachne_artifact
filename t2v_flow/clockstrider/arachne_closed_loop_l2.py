"""Opt-in D46 feedback using the existing v4 phase boundaries and end barrier."""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import sys

from .closed_loop_l2 import RungFeedback

# D46 normalizes the H100 1980 reference to unlock. 5090 2100 is a real lock.
RUNGS = {8: (0, 1650, 1500, 1350), 16: (0, 2100, 1800, 1650)}


def _keys(dag, rank, phases):
    # Dataset IDs change across plans. Keep repeated equal-shaped tasks distinct.
    seen = Counter()
    for phase in phases:
        task = dag.by_name[phase['phase']]
        args = task.get('args', {})
        shape = (args.get('task_type'), args.get('batch_size'), args.get('num_frames'), args.get('height'), args.get('width'), len(task['gpus'])), tuple(task['gpus'])
        seen[shape] += 1
        yield (rank, shape, seen[shape], phase['requested_mhz']), phase


def handoff_slack(dag, ranks):
    """Return ms to the first dependent launch, local reuse or finish barrier.

    Offsets share a post-Gloo origin per rank. Never subtract absolute host
    clocks across nodes. A small negative gap from start skew gives no credit.
    """
    deadlines = {}
    for record in ranks:
        for p in record['phases']:
            start = p['start_ms'] - p['cw_wait_ms']
            for parent in dag.parents[p['phase']]:
                deadlines[parent] = min(deadlines.get(parent, math.inf), start)
    for record in ranks:
        local = record['time_s'] * 1000
        # One ULP for the ms -> seconds -> ms round-trip at the barrier.
        upper = math.nextafter(local, math.inf)
        for p in reversed(record['phases']):
            if not 0 <= p['start_ms'] <= p['end_ms'] <= upper:
                raise ValueError('invalid phase offsets')
            limit = min(local, deadlines.get(p['phase'], math.inf))
            p['handoff_slack_ms'] = max(0.0, limit - p['end_ms'])
            local = p['start_ms'] - p['cw_wait_ms']


class ArachneClosedLoopL2:
    """One instance per cell. All workers see the same already-gathered sample."""

    def __init__(self, world):
        self.rungs = RUNGS[world]
        self.previous = {}

    def apply(self, dag, rank, phases):
        """Overlay only newly allocated, admitted phase rows before the first submit."""
        for key, p in _keys(dag, rank, (p for _, p in phases)):
            if p['admitted'] and key in self.previous:
                p['target_mhz'] = self.previous[key].target

    def observe(self, dag, sample):
        """Persist decisions alongside the measured phases, including rollbacks."""
        handoff_slack(dag, sample['ranks'])
        current = {}
        for record in sample['ranks']:
            for key, p in _keys(dag, record['rank'], record['phases']):
                if not p['admitted']:
                    continue
                state = self.previous.get(key) or RungFeedback(self.rungs, p['requested_mhz'])
                if state.target != p['target_mhz']:
                    raise ValueError('feedback target differs from executed phase')
                p['r68'] = state.observe(sample['time_s'] * 1000, p['handoff_slack_ms'])
                current[key] = state
        # A missing, gated or differently shaped phase breaks the streak.
        self.previous = current

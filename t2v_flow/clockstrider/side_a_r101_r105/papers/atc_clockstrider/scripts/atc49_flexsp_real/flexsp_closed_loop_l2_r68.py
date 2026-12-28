"""Opt-in, per-cell FlexSP feedback. No device calls or new collectives."""

from __future__ import annotations

import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'common'))
from closed_loop_l2_r68 import RungFeedback  # noqa: E402

# D55 target_sm_mhz, descending. 0 is a real unlock, including on rollback.
RUNGS = {8: (0, 1650, 1500, 1350), 16: (0, 2400, 2100, 1800, 1650)}


class FlexSPClosedLoopL2:
    """One instance per rank per cell in a separate persistent CS replay block.

    targets() reads only previous feedback. observe() accepts a completed D49
    iteration on every worker. measure() joins the two at the R67 window seam.
    """

    def __init__(self, world=8):
        self.world = world
        self.rungs = RUNGS[world]
        self.previous = {}
        self.index = None

    def _states(self, groups, index, phase):
        if type(index) is not int or (self.index is not None and index <= self.index):
            raise ValueError('repeated or stale D49 iteration')
        previous = self.previous if self.index is not None and index == self.index + 1 else {}
        current = {}
        for group in groups:
            width, ranks, base = group['sp'], group['ranks'], group['target_sm_mhz']
            if width != len(ranks) or width not in (1, 2, 4, 8, 16):
                raise ValueError('invalid SP width')
            if type(base) is not int or base not in self.rungs:
                raise ValueError('unsupported target')
            for rank in ranks:
                if rank in current or type(rank) is not int:
                    raise ValueError('invalid rank')
                shape = phase, width, base
                old_shape, state = previous.get(rank, (None, None))
                current[rank] = (shape, state if shape == old_shape else RungFeedback(self.rungs, base))
        if current.keys() != set(range(self.world)):
            raise ValueError('incomplete rank coverage')
        return current

    def targets(self, groups, index, *, phase=None):
        states = self._states(groups, index, phase)
        return tuple(states[r][1].target for r in range(self.world))

    def observe(self, groups, d49, *, phase=None):
        index, wall, active = d49['index'], d49['T_iter_ms'], d49['active_ms']
        if (
            not math.isfinite(wall)
            or wall <= 0
            or len(active) != self.world
            or not all(0 <= x <= wall for x in active)
        ):
            raise ValueError('invalid D49 iteration')
        current = self._states(groups, index, phase)
        # Common communication time can leave even the busiest rank with a bubble.
        busiest = max(active)
        events = [
            current[r][1].observe(wall, wall - x, critical=x == busiest) for r, x in enumerate(active)
        ]
        self.index, self.previous = index, current
        return events

    def measure(self, row, gates, timer, sampler, work, pool, *, phase=None):
        """After timer.prepare, run one *separate* R68 measurement of a CS_Joint layout.

        Caller owns the existing block confirmation/reset. Keep guard fallbacks
        at their original clocks and discard stale feedback across a fallback.
        """
        import exec_flexsp_v2_sparse_h100_r67 as ex

        if not gates.persistent or self.world != ex.WORLD or row.get('warmup') or row['iter'] < 10:
            raise ValueError('R68 needs a measured R67 persistent-lock window')
        plan, index = row['CS_Joint'], row['iter']
        groups = plan['groups']
        fallback = row['guard']['fallback']['CS_Joint']
        if fallback:
            self.previous.clear()
        vector = self.targets(groups, index, phase=phase)
        records = ex.measure_vector(gates, timer, sampler, plan, work, pool, vector)
        bubble = ex.d49.iteration(index, [r['timer'] for r in records], groups)
        if fallback:
            self.index, events = index, None
        else:
            events = self.observe(groups, bubble, phase=phase)
        return dict(arm='FlexSPClosedLoopL2', ranks=records, d49=bubble, feedback=events)

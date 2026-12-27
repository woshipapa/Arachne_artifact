"""CPU feedback for one rank and one comparable phase. Rungs run from Boost to slowest."""

from __future__ import annotations

import math


class RungFeedback:
    def __init__(self, rungs, base_mhz):
        if type(base_mhz) is not int or base_mhz not in rungs:
            raise ValueError(f'unsupported clock {base_mhz!r}')
        self.rungs = rungs
        self.base = self.position = rungs.index(base_mhz)
        self.time_ema_ms = self.slack_ema = None
        self.streak = 0

    @property
    def target(self):
        return self.rungs[self.position]

    def observe(self, time_ms, slack_ms, *, critical=False):
        if not (math.isfinite(time_ms) and 0 < time_ms and 0 <= slack_ms <= time_ms):
            raise ValueError('invalid iteration time or slack')
        before = self.position
        baseline = self.time_ema_ms
        # Compare to the previous EMA. A slower trial must not raise its own guard.
        overshoot = baseline is not None and time_ms > baseline + 0.005 * baseline
        slack = slack_ms / time_ms
        if before == self.base:
            self.time_ema_ms = ema(baseline, time_ms)
        self.slack_ema = ema(self.slack_ema, slack)
        reason = 'hold'
        if overshoot or critical or slack < 0.01:
            self.streak = 0
            if before > self.base:
                # The original plan is the known-safe ceiling for this phase.
                self.position = self.base
                reason = 'overshoot' if overshoot else 'critical' if critical else 'narrow'
        elif slack > 0.03 and before + 1 < len(self.rungs):
            self.streak += 1
            if self.streak >= 2 and self.slack_ema > 0.03:
                self.position += 1
                self.streak = 0
                reason = 'step_down'
        else:
            self.streak = 0
        return dict(
            target_mhz=self.rungs[before],
            next_mhz=self.target,
            reason=reason,
            rollback=self.position < before,
            slack_ms=slack_ms,
            slack_ema=self.slack_ema,
            baseline_ms=baseline,
            overshoot=overshoot,
        )


def ema(previous, value):
    # Span two, alpha = 2 / (span + 1).
    return value if previous is None else previous + (value - previous) * (2 / 3)

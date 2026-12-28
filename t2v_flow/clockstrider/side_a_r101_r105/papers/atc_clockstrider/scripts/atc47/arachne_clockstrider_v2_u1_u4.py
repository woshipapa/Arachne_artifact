#!/usr/bin/env python3
"""R41: read-only 8xH100 CPU planner. No GA, worker, device access or plan writes.

``plan`` takes an audited pair of retained DAGs per input. ``select`` also accepts
pre-priced menus. The CLI replays the archived ATC47 and equal-budget D46 pairs.
All times, joules and rank occupancy are forecasts, not device observations.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import statistics
import sys

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ICML = ROOT / 'papers/icml27_clockstrider'
sys.path[:0] = [str(HERE), str(ICML / 'scripts')]
import arachne_d46 as d46  # noqa: E402 (local CPU preflight under python -I)

DATA = HERE.parents[1] / 'data'
H = DATA / 'h100_8gpu_curves_atc11'
GA = H / 'atc47_ga_yamls_v2'
R31 = DATA / 'arachne_d46_plans_r31/h100_8g'
COG = 'cogvideox_5b__Stage2_720p'
WAN = 'wan22_5b__Stage1_360p'
SEQ = 'sequential_incumbent_hidden'
CAP = 'strict_native_cap'
POOL = 'pooled_budget_25pct'
EDP = 'edp_unconstrained'
POLICIES = (SEQ, CAP, POOL, EDP)
PEAK = 1980  # predictor convention, physically unlocked (0), not a locked rung
RUNGS = (PEAK, 1650, 1500, 1350)
WORLD = 8
EPS = 1e-4  # R22 forecast resolution (s), once per cap, not per DP transition
require = d46.require


@dataclass(frozen=True)
class Bubble:
    sync_gpu_s: float
    handoff_gpu_s: float
    tail_gpu_s: float
    cw_wait_gpu_s: float
    active_gpu_s: float

    @property
    def bubble_gpu_s(self):
        return math.fsum((self.sync_gpu_s, self.handoff_gpu_s, self.tail_gpu_s, self.cw_wait_gpu_s))

    @property
    def bubble_frac(self):
        return self.bubble_gpu_s / (self.active_gpu_s + self.bubble_gpu_s)


@dataclass(frozen=True)
class Action:
    layout: str
    seconds: float
    joules: float
    bubble: Bubble
    signature: tuple  # execution order, assignments, producer/dependencies and memory policy
    requests: tuple  # per rank, physical MHz (0 = unlocked), including park
    parks: tuple = ()
    zero_slack: bool = False
    FLOP_r: float = 1.0

    def __post_init__(self):
        require(self.layout in ('N', 'F') and self.FLOP_r == 1, 'bad arm or FLOP_r')
        require(all(math.isfinite(x) and x > 0 for x in (self.seconds, self.joules)), 'invalid cost')
        require(
            len(self.requests) == WORLD
            and all(math.isfinite(x) and x >= 0 for x in vars(self.bubble).values()),
            'invalid rank accounting',
        )
        require(
            math.isclose(
                self.bubble.active_gpu_s + self.bubble.bubble_gpu_s, WORLD * self.seconds, abs_tol=1e-8
            ),
            'D49 decomposition mismatch',
        )

    @property
    def changed(self):
        return tuple(i for i, trace in enumerate(self.requests) if any(trace))

    @property
    def writes(self):
        # Independent unlocked endpoints, suppress consecutive duplicates, restore once.
        return sum(a != b for trace in self.requests for a, b in zip((0,) + trace, trace + (0,)))

    @property
    def key(self):
        return self.signature, self.requests, self.parks

    def metrics(self, native):
        b, ref = self.bubble, native.bubble
        return dict(
            T_s=self.seconds,
            E_j=self.joules,
            FLOP_r=self.FLOP_r,
            delta_T_pct=delta(self.seconds, native.seconds),
            delta_E_pct=delta(self.joules, native.joules),
            **vars(b),
            bubble_gpu_s=b.bubble_gpu_s,
            bubble_frac=b.bubble_frac,
            delta_B_gpu_s=b.bubble_gpu_s - ref.bubble_gpu_s,
            delta_B_pct=delta(b.bubble_gpu_s, ref.bubble_gpu_s),
            delta_B_pp=100 * (b.bubble_frac - ref.bubble_frac),
        )


def delta(x, ref):
    return 100 * (x / ref - 1) if ref else None


def tiered_switch(k):
    """R22 H200 sensitivity only. One isolated round trip; NOT H100 measurements."""
    require(type(k) is int and 0 <= k <= WORLD, 'bad changed-card count')
    if not k:
        return 0.0, 0.0
    ms = (53.535, 80.178, 122.368, 238.337)[(k - 1).bit_length()]
    return ms / 1000, 0.7 * ms * k


def reprice(a, switch):
    if not switch or not a.changed:
        return a
    # One exposed global fence, not k serial stalls or overlap credit. The callback
    # returns incremental wall seconds and total incremental J for this mask size.
    seconds, joules = switch(len(a.changed))
    require(all(math.isfinite(x) and x >= 0 for x in (seconds, joules)), 'invalid switch price')
    return replace(
        a,
        seconds=a.seconds + seconds,
        joules=a.joules + joules,
        bubble=replace(a.bubble, cw_wait_gpu_s=WORLD * seconds),
    )


def dispatch(a, native, *, applied=(0,) * WORLD, pending=False):
    """U4 before dispatch, never based on a measured write counter or arm timing."""
    if pending or applied is None or len(applied) != WORLD or any(x is None for x in applied):
        return 'FENCE_RESTORE_UNKNOWN'
    if any(applied):
        return 'FENCE_RESTORE_NON_NATIVE'
    if a.parks or a.writes:
        return 'APPLY_CLOCK_PLAN'
    if a.signature != native.signature:
        return 'KEEP_L1_ZERO_WRITES'
    return 'REUSE_NATIVE_ZERO_SLACK' if a.zero_slack else 'REUSE_NATIVE_IDENTICAL_ZERO_WRITES'


def prepare_dispatch(a, native, *, applied=None, pending=False):
    """Produce a CPU dispatch descriptor, not an executor call. No state means fail closed."""
    reason = dispatch(a, native, applied=applied, pending=pending)
    if reason.startswith('FENCE'):
        return dict(reason=reason, layout=None, clock_program=None, blocked=True)
    if reason.startswith('REUSE'):
        return dict(reason=reason, layout='N', clock_program=None, blocked=False)
    return dict(
        reason=reason,
        layout=a.layout,
        clock_program=a.requests if reason == 'APPLY_CLOCK_PLAN' else None,
        blocked=False,
    )


@dataclass(frozen=True)
class Menu:
    native: Action
    cs_peak: Action
    actions: tuple

    def __post_init__(self):
        require(self.native.layout == 'N' and self.cs_peak.layout == 'F', 'wrong layout pair')
        require(not self.native.writes and not self.cs_peak.writes, 'peak must be unlocked')
        require(self.native in self.actions and self.cs_peak in self.actions, 'missing peak')
        for a in self.actions:
            require(
                a.signature == (self.native if a.layout == 'N' else self.cs_peak).signature,
                'unpaired action',
            )


def _frontier(rows):
    """One common terminal state. Sort by (T, objective, writes, stable menu IDs)."""
    best = math.inf
    for row in sorted(rows):
        if row[1] < best:
            yield row
            best = row[1]


def select(menus, mode=CAP, *, bubble_weight=0.0):
    """Return a tuple of Actions. E + weight*B in J; EDP uses E*T per ID.

    Pooled mode requires an already visible window with independent restored
    endpoints. Never borrow future slack for unknown arrivals. Exactly minimize
    energy over the shared finite menu, not all possible upstream placements.
    """
    require(mode in POLICIES and menus, 'unknown policy or empty window')
    require(mode != EDP or not bubble_weight, 'EDP is not a weighted energy policy')
    require(math.isfinite(bubble_weight) and bubble_weight >= 0, 'invalid bubble weight')

    def objective(a):
        return a.joules + bubble_weight * a.bubble.bubble_gpu_s

    def legal(m):
        return [a for a in m.actions if a.seconds <= m.native.seconds + EPS and a.joules <= m.native.joules]

    def pick(actions):
        return min(actions, key=lambda a: (objective(a), a.seconds, a.writes))

    def sequential(m):
        # R22: hide the other placement before scheduling clocks. Native wins exact ties.
        layout = min((m.native, m.cs_peak), key=lambda a: (a.seconds, a.joules)).layout
        return pick([a for a in legal(m) if a.layout == layout] or [m.native])

    if mode == SEQ:
        return tuple(map(sequential, menus))
    if mode == CAP:
        return tuple(pick(legal(m)) for m in menus)
    if mode == EDP:
        return tuple(
            min(m.actions, key=lambda a: (a.joules * a.seconds, a.seconds, a.writes)) for m in menus
        )
    seq = tuple(map(sequential, menus))
    start = math.fsum(a.seconds for a in seq)
    cap = start + 0.25 * (math.fsum(m.native.seconds for m in menus) - start)
    current = [(0.0, 0.0, 0, ())]
    for m in menus:
        step = list(
            _frontier(
                (a.seconds, objective(a), a.writes, i)
                for i, a in enumerate(m.actions)
                if a.seconds <= m.native.seconds + EPS and a.joules <= m.native.joules
            )
        )
        current = list(
            _frontier(
                (t + s, e + j, w + n, ids + (i,))
                for t, e, w, ids in current
                for s, j, n, i in step
                if t + s <= cap + EPS
            )
        )
    require(current, 'infeasible pooled budget')
    return tuple(m.actions[i] for m, i in zip(menus, current[-1][3], strict=True))


@dataclass(frozen=True)
class Graph:
    tasks: tuple
    parents: tuple
    dependencies: tuple
    chains: tuple
    signature: tuple
    archived_dit: tuple


def graph(row, contract, tasks, *, legacy=False):
    """Guard integer work, widths, producer edges and T35 before constructing a menu."""
    space = contract['space']
    require(contract == d46.r9.contract_for(space['model'], WORLD, space['dit']), 'T35 execution contract')
    work = d46.r9.check_work(row, contract, tasks)
    require(work == row['attn_flops'] > 0, 'FLOP_r mismatch')
    # R22's pending scan; D46 uses the validated v4 executor order instead.
    dag = d46.v4._Dag(tasks, WORLD)
    ordered = dag.ordered
    if legacy:
        ordered, seen = [], set()
        while len(ordered) < len(tasks):
            for task in tasks:
                name = task['name']
                if name not in seen and seen.issuperset(dag.parents[name]):
                    ordered.append(task)
                    seen.add(name)
    ids, chains, parents, deps, ops, signature = {}, [[] for _ in range(WORLD)], [], [], [], []
    archived = []
    for i, task in enumerate(ordered):
        name, ranks, args = task['name'], task['gpus'], task['args']
        src = args.get('data_source_task')
        if legacy and args['task_type'] == 'DIT':
            archived.append(args['target_sm_mhz'] or PEAK)
        require(not src or src in task['dependencies'], 'unfenced producer')
        idx = int(name.split('_r')[1].split('_')[0])
        query = (*row['clips'][idx], row['h'], row['w'])
        ops.append((args['task_type'], len(ranks), query, tuple(ranks)))
        deps.append({ids[p] for p in dag.parents[name]})
        parents.append(tuple(deps[-1] | {chains[g][-1] for g in ranks if chains[g]}))
        for g in ranks:
            chains[g].append(i)
        ids[name] = i
        signature.append(
            (name, tuple(ranks), tuple(task['dependencies']), src, args['sp'], args['task_type'])
        )
    return Graph(
        tuple(ops),
        tuple(parents),
        tuple(deps),
        tuple(map(tuple, chains)),
        (d46.r9.digest((contract, row)), tuple(signature)),
        tuple(archived),
    )


def enumerate_layout(g, layout, costs, idle, *, frozen=None):
    """R22 CPM with disjoint GPU-time intervals. Returns peak and all admissible plans."""
    dit = [i for i, t in enumerate(g.tasks) if t[0] == 'DIT']
    inherit = {}
    for i, (op, _, _, ranks) in enumerate(g.tasks):
        if op == 'VAE':
            chain = g.chains[ranks[0]]
            j = chain.index(i)
            inherit[i] = next((k for k in chain[j + 1 :] + chain[:j][::-1] if k in dit), None)
    price = [
        {f: costs[op, sp, f, q] for f in (RUNGS if op == 'DIT' else RUNGS[:2])} for op, sp, q, _ in g.tasks
    ]
    require(
        all(math.isfinite(x) and x > 0 for p in price for pair in p.values() for x in pair), 'invalid fit'
    )

    def score(fs, park):
        f = dict(zip(dit, fs, strict=True))
        for i, k in inherit.items():
            f[i] = 1650 if f.get(k) == 1650 else PEAK
        end, begin = [], []
        energy = active = sync = handoff = tail = 0.0
        for i, ps in enumerate(g.parents):
            t, e = price[i][f[i]]
            begin.append(max((end[k] for k in ps), default=0.0))
            end.append(begin[-1] + t)
            energy += e
            active += t * g.tasks[i][1]
        time = max(end)
        parks = []
        for rank, chain in enumerate(g.chains):
            last = 0.0
            for pos, i in enumerate(chain):
                gap = begin[i] - last
                # Charge precedence up to the last explicit producer, then gang rendezvous.
                dep = max((end[k] for k in g.dependencies[i]), default=0.0)
                wait = max(0.0, dep - last)
                handoff += wait
                sync += gap - wait
                if pos:  # R22 does not price leading idle; D49 still counts it.
                    energy += idle[f[chain[pos - 1]]] * gap
                last = end[i]
            rest = time - last
            tail += rest
            watts = idle[f[chain[-1]] if chain else PEAK]
            energy += rest * watts
            if park and rest >= 1.5:
                parks.append(rank)
                energy -= (rest - 0.02) * (watts - idle[900])
        slack = [time - x for x in end]
        for i in reversed(range(len(end))):
            for k in g.parents[i]:
                slack[k] = min(slack[k], slack[i] + begin[i] - end[k])
        clocks = tuple(
            tuple(0 if f[i] == PEAK else f[i] for i in chain) + ((900,) if r in parks else ())
            for r, chain in enumerate(g.chains)
        )
        a = Action(
            layout,
            time,
            energy,
            Bubble(sync, handoff, tail, 0.0, active),
            g.signature,
            clocks,
            tuple(parks),
            all(slack[i] <= 0.01 for i in dit),
        )
        return a, slack

    peak, slack = score((PEAK,) * len(dit), False)
    if frozen is not None:
        # Replay even requests excluded by the new predicate. They do NOT enter the menu.
        saved, _ = score(g.archived_dit, True)
        for a, ref in zip((peak, saved), frozen, strict=True):
            require(
                abs(a.seconds - ref[0]) < 0.0001 and abs(a.joules - ref[1]) < 0.01,
                'failed to reconstruct frozen R22 forecasts',
            )
    actions = [peak]
    for fs in product(RUNGS, repeat=len(dit)):
        a, final = score(fs, True)
        for i, f in zip(dit, fs, strict=True):
            if f == PEAK or min(slack[i], final[i]) > 0.01:
                continue
            t, e = price[i][f]
            t0, e0 = price[i][PEAK]
            if f == 1350 or not (t < t0 or (t <= 1.002 * t0 and e <= 0.96 * e0)):
                break
        else:
            if a.key != peak.key:
                actions.append(a)
    return peak, actions


def plan(pair, costs, idle, *, switch=None, frozen=None):
    """One immutable paired menu shared by every policy. No arm-specific GA reruns."""
    n, f = pair
    require(n.signature[0] == f.signature[0], 'asymmetric search or T35 mismatch')
    native, left = enumerate_layout(
        n, 'N', costs, idle, frozen=(frozen['0'], frozen['2']) if frozen else None
    )
    cs, right = enumerate_layout(
        f, 'F', costs, idle, frozen=(frozen['1'], frozen['12']) if frozen else None
    )
    return Menu(native, cs, tuple(reprice(a, switch) for a in left + right))


# Read-only archive adapters. Reuse only R22's CPU feature fit / data readers,
# not its selector, observed arm results, subprocesses or working-directory changes.
@lru_cache(None)
def calibration():
    import eval_u1_u4_counterfactual_r22 as r22

    sweep = r22.load(H / 'h100_atc47_f4_predictor_sweep.json')['models']
    rows = r22.load(H / 'h100_atc42e_rl_phase_dvfs_cal_176.json')['phases']['rl_idle_park']
    idle = {
        f: statistics.median(r['avg_power_w'] for r in rows if r['mhz'] == f) / WORLD for f in (900, *RUNGS)
    }
    return r22, sweep, idle


def d46_pairs(bundle):
    _, pairs = d46.preflight(bundle, WORLD, 10, 50)
    for row, receipt in pairs[10:]:
        require(row['phase'] == 'measure', 'warmup contamination')
        arms = receipt['arms']
        require(arms['native']['contract'] == arms['cs']['contract'], 'unequal GA space')
        yield row, tuple(graph(row, arms[tag]['contract'], arms[tag]['tasks']) for tag in ('native', 'cs'))


def legacy_pairs(name, archive):
    r22, _, _ = calibration()
    require(archive['cs_ga_seeds'] == list(d46.r9.SEEDS), 'unexpected archived CS seeds')
    for it in archive['stages'][name]['iters'][:4]:

        def read(folder):
            return yaml.safe_load(r22.raw(GA / name / folder / f'schedule_{it["iter"]}.yaml'))['tasks']

        native, l2, cs = map(read, ('native_ga_8g', 'native_ga_8g_l2', 'cs_freqaware_8g'))
        require(d46.r9.placement_hash(native) == d46.r9.placement_hash(l2), 'Native L2 layout changed')
        # This is a union for checking retained work, NOT proof of equal originating GA widths.
        sps = sorted({t['args']['sp'] for t in native + l2 + cs})
        contract = d46.r9.contract_for(name.split('__')[0], WORLD, sps)
        row = dict(it, attn_flops=sum(d46.r9.work(it, contract['space']['model'])))
        yield row, tuple(graph(row, contract, tasks, legacy=True) for tasks in (l2, cs))


def calibration_view(model, res, graphs):
    """R31 only: expand a fit with no local joule labels to all stages, like R22's sparse fit.

    Do not copy a price from another width or clock. Leave unmatched fits to
    fail in fit_costs. Never duplicate the local rows when extending a group.
    """
    stages = model['stages']
    local = dict(stages[res])
    for op, sp in sorted({(op, sp) for g in graphs for op, sp, _, _ in g.tasks}):
        key = op.lower() + '_rows'
        for f in RUNGS[:2] if op == 'VAE' else RUNGS:

            def samples(stage):
                return [
                    r
                    for r in stage[key]
                    if not r.get('oom')
                    and (r['sp'], r['freq']) == (sp, f)
                    and r.get('ms_scaled', r.get('ms', 0)) > 0
                ]

            train = samples(stages[res])
            if len(train) < (3 if op == 'VAE' else 4):
                continue  # already handled by R22
            if any(
                math.isfinite(y) and y > 0.001
                for y in (r.get('energy_j_scaled', r.get('energy_j', 0)) for r in train)
            ):
                continue
            pooled = [r for stage in stages.values() for r in samples(stage)]
            local[key] = [r for r in local[key] if (r['sp'], r['freq']) != (sp, f)] + pooled
    return {'stages': {**stages, res: local}}


def replay(source, name, *, switch=None):
    r22, sweep, idle = calibration()
    if source == 'v2':
        pairs = list(legacy_pairs(name, r22.load(GA / 'ga_replan_summary_8g_v2.json')))
    else:
        require(source == 'r31' and name in stages(source), 'unknown stage')
        bundle = r22.load(R31 / (name + '.plans.json'))
        require(bundle['stage']['stage'] == name, 'wrong receipt path')
        pairs = list(d46_pairs(bundle))
    model, stage = name.split('__')
    rows = [row for row, _ in pairs]
    layouts = {
        (i, tag): {'tasks': [{'args': {'task_type': op}, 'gpus': ranks} for op, _, _, ranks in g.tasks]}
        for i, (_, pair) in enumerate(pairs)
        for tag, g in enumerate(pair)
    }
    res = stage.split('_')[1]
    profile = sweep[model]
    if source == 'r31':
        profile = calibration_view(profile, res, (g for _, pair in pairs for g in pair))
    costs = r22.fit_costs((profile, res), rows, layouts)

    def reference(row):
        if source == 'v2' and name in (COG, WAN):
            return r22.frozen(row)

    return [
        (row['iter'], plan(pair, costs, idle, switch=switch, frozen=reference(row))) for row, pair in pairs
    ]


def stages(source):
    if source == 'v2':
        return sorted(calibration()[0].load(GA / 'ga_replan_summary_8g_v2.json')['stages'])
    return sorted(p.name.removesuffix('.plans.json') for p in R31.glob('*.plans.json'))


def paired(items, mode, weight=0.0):
    """Every arm sees the same ordered blocks, including the final partial block."""
    return tuple(
        a for i in range(0, len(items), 4) for a in select(items[i : i + 4], mode, bubble_weight=weight)
    )


def totals(plans):
    return tuple(
        math.fsum(f(a) for a in plans)
        for f in (lambda a: a.seconds, lambda a: a.joules, lambda a: a.bubble.bubble_gpu_s)
    )


def summary(menus, selected, seq, weight=0.0):
    n = len(menus)
    native = [m.native for m in menus]
    t0, e0, b0 = totals(native)
    t, e, b = totals(selected)

    def score(a):
        return a.joules + weight * a.bubble.bubble_gpu_s

    subset = [(a, s) for a, s in zip(selected, seq, strict=True) if a.key != s.key]
    return dict(
        n=n,
        T_s=t / n,
        E_j=e / n,
        B_gpu_s=b / n,
        B_frac=b / (WORLD * t),
        dT_pct=delta(t, t0),
        dE_pct=delta(e, e0),
        dB_pct=delta(b, b0),
        dB_gpu_s=(b - b0) / n,
        dB_pp=100 * (b / t - b0 / t0) / WORLD,
        changed=len(subset),
        upgraded=sum(score(a) < score(s) for a, s in subset),
        native_L2=sum(a.layout == 'N' and a.writes > 0 for a in selected),
        bypass=sum(dispatch(a, m.native).startswith('REUSE') for a, m in zip(selected, menus, strict=True)),
    )


def report(source, stage, modes, *, switch=None, weight=0.0, trace=False):
    rows = replay(source, stage, switch=switch)
    menus = [m for _, m in rows]
    seq = paired(menus, SEQ, weight)
    for mode in modes:
        selected = paired(menus, mode, weight)
        if mode == CAP:
            require(
                all(
                    a.joules + weight * a.bubble.bubble_gpu_s <= s.joules + weight * s.bubble.bubble_gpu_s
                    for a, s in zip(selected, seq, strict=True)
                ),
                'joint lost feasible incumbent',
            )
        if trace:
            for (i, m), a, incumbent in zip(rows, selected, seq, strict=True):
                print(
                    json.dumps(
                        dict(
                            stage=stage,
                            source=source,
                            ID=i,
                            policy=mode,
                            selected_layout=a.layout,
                            requests=a.requests,
                            tail_park=a.parks,
                            writes=a.writes,
                            native_s=m.native.seconds,
                            native_j=m.native.joules,
                            native_bubble_gpu_s=m.native.bubble.bubble_gpu_s,
                            changed_vs_seq=a.key != incumbent.key,
                            **prepare_dispatch(a, m.native, applied=(0,) * WORLD),
                            **a.metrics(m.native),
                        ),
                        allow_nan=False,
                    )
                )
        else:
            v = summary(menus, selected, seq, weight)
            db = 'N/A' if v['dB_pct'] is None else f'{v["dB_pct"]:+.5f}'
            print(
                f'| {source} | {stage} | {mode} | {v["n"]} | {v["dT_pct"]:+.5f} | {v["dE_pct"]:+.5f} | '
                f'{db} | {v["dB_gpu_s"]:+.5f} | {v["B_gpu_s"]:.5f} | {100 * v["B_frac"]:.4f} | '
                f'{v["dB_pp"]:+.4f} | {100 * v["upgraded"] / v["n"]:.1f} | {v["changed"]} | '
                f'{v["native_L2"]} | {v["bypass"]} |',
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', choices=('v2', 'r31', 'both'), default='both')
    p.add_argument('--stage', help='exact stage name')
    p.add_argument('--policy', choices=POLICIES)
    p.add_argument('--tiered', action='store_true', help='H200 U2 sensitivity only')
    p.add_argument('--bubble-weight', type=float, default=0.0, help='J per forecast bubble GPU-s (not EDP)')
    p.add_argument('--trace', action='store_true', help='per-action JSON lines to stdout instead of tables')
    args = p.parse_args()
    r22 = calibration()[0]
    modes = (args.policy,) if args.policy else POLICIES[:3]
    count = 0
    for source in ('v2', 'r31') if args.source == 'both' else (args.source,):
        for stage in stages(source):
            if args.stage and stage != args.stage:
                continue
            report(
                source,
                stage,
                modes,
                switch=tiered_switch if args.tiered else None,
                weight=args.bubble_weight,
                trace=args.trace,
            )
            count += 1
    require(count, 'no matching input plans')
    if not args.trace:
        manifest = json.dumps(r22.FILES, sort_keys=True).encode()
        print('Input files:', len(r22.FILES), 'SHA256(sorted path→SHA256):', sha256(manifest).hexdigest())


if __name__ == '__main__':
    main()

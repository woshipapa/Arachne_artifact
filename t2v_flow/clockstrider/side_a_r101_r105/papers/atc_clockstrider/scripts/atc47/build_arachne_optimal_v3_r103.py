#!/usr/bin/env python3
"""R103 CPU builder. Search on sparse rows, seal decisions, then open validation data."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
from copy import deepcopy
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "atc48")]
import build_arachne_insearch_topo_clock_r100 as r100  # noqa: E402
import build_arachne_3model_5090_fixed_r93 as r93  # noqa: E402
import exec_arachne_3model_monotonic_r75 as r75  # noqa: E402

a, g, r37, r9, require = r100.a, r100.g, r100.r37, r100.r9, r100.require
r76 = r93.r76
HW = r100.HARDWARE
NOTES = a.NOTES
ROOT = NOTES / "r103_optimal_method_hardening"
SOURCE = r100.r95.ROOT
ORIGINAL = {8: r100.r95.INPUTS, 16: SOURCE / "5090_9of9_fixed_r93/per_cell_s2"}
PURE = NOTES / "r101_pure_ulysses_arachne"
SWITCH = 15.0


def cells():
    return [(w, m, r) for w in HW for m in a.MODELS for r in a.RESOLUTIONS]


def name(cell):
    world, model, res = cell
    return f"{HW[world]}__{model}__{a.r45.STAGES[res][0]}"


def pure_sps(model, world, offered):
    heads = r9.MODELS[model][1]
    legal = r76.widths(model) if world == 16 else r37.WIDTHS[model]
    return sorted(
        {
            sp
            for sp in offered
            if type(sp) is int and sp in legal and 0 < sp <= world and heads % sp == 0
        }
    )


def stage_for(cell, pure=True):
    world, model, _ = cell
    stage = (g.trace if world == 8 else r76.trace)(a.core.read(g.MANIFEST), name(cell))
    if pure:
        stage["sps"] = pure_sps(model, world, stage["sps"])
    return stage


def inventory(world):
    return [r100.r95.PILOT] if world == 8 else [*r76.DEFAULTS, r93.RETRY]


def rows_for(world, wanted, *, optional=False):
    """R76 precedence and R93 offload policy. Decode only allowlisted windows."""
    out, rejected = {}, {}
    for path in inventory(world):
        with path.open() as stream:
            header = json.loads(next(stream))
            require(
                header["world"] == world
                and header["hardware"] == HW[world]
                and header["contract_sha256"] == r100.PIN
                and header["design"] == "pilot"
                and header["manifest_sha256"] == g.digest(g.MANIFEST)
                and header["gradient_policy"] == "R16",
                "pilot contract",
            )
            seen = set()
            for row in map(json.loads, stream):
                if row["kind"] == "run_end":
                    require(
                        row["reset_ack"] is True and not stream.read().strip(),
                        "bad reset",
                    )
                    require(
                        row["complete"]
                        or path in (r76.PARTIAL, r76.HISTORY, r76.NO_OFFLOAD),
                        "partial pilot",
                    )
                    break
                key = r76.key(row)
                if key not in wanted:
                    continue
                model, res, _, _, op, *_, mhz = key
                cpu = world == 16 and r76.offload(model, res)
                if row["cpu_offload"] != (op == "DIT" and cpu):
                    continue
                tags = a.r45.mode_tags(r37.mode(world), op, cpu)
                require(
                    key not in seen
                    and row["world"] == world
                    and row["hardware"] == HW[world]
                    and all(row[k] == v for k, v in tags.items())
                    and header["tags"][op] == tags
                    and row["target_mhz"] == a.d.target(world, mhz)
                    and row["gradient_offload"]
                    is (op == "DIT" and a.r45.gradient_offload(world, model)),
                    f"inconsistent pilot {key}",
                )
                seen.add(key)
                try:
                    value = g.measurement(row)
                except ValueError as exc:
                    rejected[key] = str(exc)
                    continue
                if key in out:
                    require(
                        path == r76.HISTORY or value == out[key],
                        f"conflicting measurements {key}",
                    )
                else:
                    out[key] = value
            else:
                raise ValueError("missing reset")
    missing = [(k, rejected.get(k, "absent")) for k in sorted(wanted - out.keys())]
    require(optional or not missing, f"missing anchors {missing}")
    return out, missing


def anchors(stage, res):
    world = stage["world_size"]
    design = a.anchor_design(stage, res)
    peak = r37.GRIDS[world][0]
    wanted = set(design["cs"] + design["baseline"])
    require(
        all(k[6] not in design["held_frames"] for k in wanted), "held frame leakage"
    )
    require(all(k[-1] == peak for k in design["baseline"]), "locked baseline")
    for op in ("VAE", "DIT"):
        keys = [k for k in design["cs"] if k[4] == op]
        require(
            len(keys) == len(stage["sps"]) + 3
            and {k[7] for k in keys} == set(stage["sps"]),
            "anchor budget",
        )
        require(
            [(k[6], k[7], k[-1]) for k in keys if k[-1] != peak]
            == [
                (design["cs_frames"][1], design["primary_sp"], r37.grid(world, op)[-1])
            ],
            "lock budget",
        )
    data, _ = rows_for(world, wanted)
    return tuple({k: data[k] for k in design[arm]} for arm in ("baseline", "cs"))


def vae_work(key):
    """Conv3d MACs per input pixel. Fixed H,W within a fit. No communication."""
    b, frames, sp = key[5:8]
    t = math.ceil(math.ceil(frames / 4) / sp)
    late = (t + 1) // 2 if t >= 3 else t
    early_macs = (
        27 * (12 * 96 + 96**2) + (9 * 96 * 192 + 27 * 192**2) / 4 + 9 * 192**2 / 16
    )
    late_macs = (27 * 192 * 384 + (3 * 192**2 if t >= 3 else 0)) / 16 + (
        9 * 384**2 + 384 * 48
    ) / 64
    return b * (t + late * late_macs / early_macs)


class Encoder:
    """Local, per-rank piecewise affine response in convolution work units."""

    def __init__(self, boost):
        repeated = defaultdict(list)
        for k, parts in boost.items():
            v = g.totals(parts["steady"])
            repeated[vae_work(k)].append((v["ms"], v["energy_j"] / k[7]))
        self.points = sorted(
            (x, tuple(map(median, zip(*values, strict=True))))
            for x, values in repeated.items()
        )
        require(len(self.points) >= 2, "insufficient distinct VAE shapes")

    def __call__(self, key):
        x = vae_work(key)
        (lo, a0), (hi, a1) = self.points[0], self.points[-1]
        if x < lo or x > hi:
            # Positive launch intercept and non-negative work slope outside the hull.
            ref, y = (lo, a0) if x < lo else (hi, a1)
            return tuple(
                v + (x - ref) * min(v / ref, max(0, (b - a) / (hi - lo)))
                for v, a, b in zip(y, a0, a1, strict=True)
            )
        for (left, low), (right, high) in zip(self.points, self.points[1:]):
            if x <= right:
                return tuple(
                    v + (u - v) * (x - left) / (right - left)
                    for v, u in zip(low, high, strict=True)
                )
        raise ValueError("invalid VAE work")


class Physics(r100.Physics):
    def __init__(self, train, world):
        super().__init__(train, world)
        boost = r37.GRIDS[world][0]
        self.encoder = Encoder(
            {k: v for k, v in train.items() if k[4] == "VAE" and k[-1] == boost}
        )
        self.train = train

    def predict(self, key):
        if key[4] != "VAE":
            return super().predict(key)
        boost_ms, rank_j = self.encoder(key)
        _, _, alpha, gamma = self.fits["VAE", "steady"]
        ratio = (key[-1] or self.peak) / self.peak
        factor = 1 + alpha * (1 / ratio - 1)
        ms = boost_ms * factor
        joules = min(self.tdp * ms / 1000, rank_j * factor * ratio**gamma) * key[7]
        require(ms > 0 and joules > 0, "invalid VAE prediction")
        return dict(
            parts={"steady": dict(inclusive_ms=ms, energy_j=joules)},
            ms=ms,
            energy_j=joules,
            provenance="r103_shard",
        )


def native_prices(baseline, world):
    require(all(k[-1] == r37.GRIDS[world][0] for k in baseline), "locked Native")
    a.sparse.upstream()  # verifies upstream digests and resolves the predictor package
    return a.sparse.fit_native(
        sorted(
            (op, b, f, h, w, sp, g.totals(parts["steady"])["ms"])
            for (_, _, h, w, op, b, f, sp, _), parts in baseline.items()
        )
    )


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, separators=(",", ":"), sort_keys=True)
        stream.write("\n")


def search(job):
    cell, folder = job
    world, model, res = cell
    stage = stage_for(cell)
    print("search", name(cell), flush=True)
    baseline, train = anchors(stage, res)
    api = r76.adapter() if world == 16 and model == r76.WAN else a
    scheduler, _, _ = a.sparse.upstream()
    native = native_prices(baseline, world)
    prices = a.price_function(stage, native, Physics(train, world))
    config = api.d.config_for(stage)
    g.check_native(config, prices)
    capture = r100.Capture(scheduler)
    # R93's 2x8 deterministic subproblem cache. Both arms still run the
    # upstream GA and final conversion; compare Native trials before sealing.
    if world == 16:
        from explore_16h100_sp16_regimes_r82 import memoized

        fitness = memoized(scheduler, {})
    else:
        fitness = g.cache_fitness(scheduler)
    with chdir(a.sparse.UPSTREAM), fitness:
        bundle = api.g.planner.plan(stage, config, capture, prices)
    api.r9.audit(config, bundle["receipts"])
    save(
        folder / (name(cell) + ".json"),
        dict(bundle=bundle, placements=capture.placements),
    )
    print("done", name(cell), flush=True)


def search_all(folder, workers, world=None):
    r75.check_fingerprint()
    os.environ["GA_NUM_CORES"] = os.environ["OMP_NUM_THREADS"] = "1"
    jobs = [(cell, folder) for cell in cells() if world is None or cell[0] == world]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(search, jobs))


def leave_one_out(physics):
    """Refit Boost duration for each omission. No low pair, validation or replay."""
    train = physics.train
    result = {}
    for op in ("DIT", "VAE"):
        keys = [k for k in train if k[4] == op and k[-1] == r37.GRIDS[physics.world][0]]
        for phase in train[keys[0]]:
            errors = []
            for k in keys:
                others = [j for j in keys if j != k]
                if op == "DIT":
                    x = [r100.boost_features(j, physics.world) for j in others]
                    y = [g.totals(train[j][phase])["ms"] for j in others]
                    pred = math.fsum(
                        a.sparse._regress(x, y) * r100.boost_features(k, physics.world)
                    )
                else:
                    pred = Encoder({j: train[j] for j in others})(k)[0]
                ms = g.totals(train[k][phase])["ms"]
                errors.append(
                    dict(
                        key=k,
                        actual_ms=ms,
                        predicted_ms=pred,
                        relative=abs(pred / ms - 1),
                    )
                )
            result[op, phase] = dict(
                folds=errors, reserve=median(e["relative"] for e in errors)
            )
    return result


def key_for(task, physics, target=0):
    op, b, frames, w, h, sp = a.d.v4._phase_key(task)
    return (
        physics.model,
        "unused",
        h,
        w,
        op,
        b,
        frames,
        sp,
        target or r37.GRIDS[physics.world][0],
    )


def cost(task, physics, target, first):
    seconds, joules = g.phase_cost(
        physics.predict(key_for(task, physics, target)), first
    )
    return seconds * 1000, joules


def safe_cost(boost_ms, locked_ms, relative, switch_ms):
    # Two boundaries per lock, even if a writer can prefetch or delta-skip.
    # Allow for errors on both sides of the estimated stretch.
    require(
        all(
            math.isfinite(x) and x >= 0
            for x in (boost_ms, locked_ms, relative, switch_ms)
        ),
        "invalid margin",
    )
    return max(boost_ms, locked_ms) + 2 * switch_ms + relative * (boost_ms + locked_ms)


class Graph:
    """Static gang execution with producer and rank reuse edges, mixed first calls."""

    def __init__(self, tasks, physics, reserves, warm=None):
        self.world, self.idle = physics.world, mean(physics.idle().values())
        self.tasks = a.d.v4._Dag(tasks, self.world).ordered
        self.parents, self.table, self.errors, self.eligible = [], [], [], []
        names, previous, seen = {}, {}, set()
        for i, t in enumerate(self.tasks):
            ranks = set(t["gpus"])
            op = t["args"]["task_type"]
            parents = {names[n] for n in t["dependencies"]} | {
                previous[r] for r in ranks if r in previous
            }
            self.parents.append(tuple(sorted(parents)))
            previous.update(dict.fromkeys(ranks, i))
            names[t["name"]] = i
            first = len(ranks - seen) / len(ranks) if op == "DIT" else 0
            if op == "DIT":
                seen.update(ranks)
            self.errors.append(
                max(v["reserve"] for (kind, phase), v in reserves.items() if kind == op)
            )
            row = {
                a.d.target(self.world, f): cost(
                    t, physics, a.d.target(self.world, f), first
                )
                for f in r37.grid(self.world, op)
            }
            self.table.append(row)
            self.eligible.append(
                (warm is None or a.d.v4._phase_key(t) in warm)
                and row[0][0] >= SWITCH * 10
            )
        self.zero = (0,) * len(self.tasks)
        self.base = self.score(self.zero)

    def score(self, clocks, switch=SWITCH, guard=False, durations=None):
        ends = []
        active = energy = 0.0
        for i, f in enumerate(clocks):
            ms, j = self.table[i][f]
            if durations is not None:
                ms = durations[i]
            elif f:
                ms = safe_cost(
                    self.table[i][0][0], ms, self.errors[i] if guard else 0, switch
                )
                # Charge full board power at both boundaries, no idle credit for them.
                j += (
                    len(self.tasks[i]["gpus"])
                    * 2
                    * switch
                    * (700 if self.world == 8 else 575)
                    / 1000
                )
            ends.append(max((ends[p] for p in self.parents[i]), default=0.0) + ms)
            active += ms * len(self.tasks[i]["gpus"])
            energy += j
        wall = max(ends)
        bubble = max(0.0, (self.world * wall - active) / 1000)
        return dict(
            T_ms=wall, E_j=energy + self.idle * bubble, active_j=energy, B_gpu_s=bubble
        )

    def slacks(self, durations):
        ends = []
        for i, ms in enumerate(durations):
            ends.append(max((ends[p] for p in self.parents[i]), default=0.0) + ms)
        deadlines = [max(ends)] * len(ends)
        for i in reversed(range(len(ends))):
            for p in self.parents[i]:
                deadlines[p] = min(deadlines[p], deadlines[i] - durations[i])
        return [max(0.0, d - e) for d, e in zip(deadlines, ends, strict=True)]

    def choose(self, switch=SWITCH, guard=True):
        # Recompute the full DAG after every proposal, including interacting locks.
        # A simultaneous bound with every accepted lock inflated also covers vetoes.
        clocks, best = self.zero, self.base
        while True:
            winner = clocks
            for i, row in enumerate(self.table):
                if not self.eligible[i]:
                    continue
                for f, (ms, _) in row.items():
                    if f == clocks[i] or ms < 10 * SWITCH:
                        continue
                    # A peer veto may remove any subset. Each lock must pay its
                    # own transition joules before crediting reduced idle time.
                    board = 700 if self.world == 8 else 575
                    if (
                        f
                        and row[f][1]
                        + 2 * switch * board * len(self.tasks[i]["gpus"]) / 1000
                        >= row[0][1]
                    ):
                        continue
                    option = clocks[:i] + (f,) + clocks[i + 1 :]
                    if self.score(option, switch, guard)["T_ms"] > self.base["T_ms"]:
                        continue
                    score = self.score(option, switch)
                    if (
                        score["E_j"] < best["E_j"]
                        and score["active_j"] <= self.base["active_j"]
                    ):
                        best, winner = score, option
            if clocks == winner:
                return clocks
            clocks = winner

    def overlay(self, raw, clocks, field):
        targets = {t["name"]: f for t, f in zip(self.tasks, clocks, strict=True)}
        for task in raw:
            task["args"][field] = targets[task["name"]]


class SlackGuard:
    """R75 closed-loop policy adapter. Veto only. All peers see the same gathered rows."""

    def __init__(self, world, relative):
        self.world, self.relative = world, relative
        self.veto = set()

    @staticmethod
    def identity(task):
        return a.d.v4._phase_key(task), tuple(task["gpus"])

    def apply(self, dag, rank, phases):
        for task, phase in phases:
            if not phase["admitted"] or self.identity(task) in self.veto:
                phase["target_mhz"] = 0

    def observe(self, dag, sample):
        from arachne_closed_loop_l2_r68 import handoff_slack

        ranks = sample["ranks"]
        handoff_slack(dag, ranks)
        groups = defaultdict(dict)
        for rank in ranks:
            for p in rank["phases"]:
                groups[p["phase"]][rank["rank"]] = p
        for task in dag.ordered:
            rows = groups[task["name"]]
            if set(rows) != set(task["gpus"]) or any(
                not p["admitted"]
                or p["cw_wait_ms"] > SWITCH
                or p["handoff_slack_ms"] <= SWITCH + self.relative * p["active_ms"]
                for p in rows.values()
            ):
                self.veto.add(self.identity(task))


def guarded_replay(world, relative):
    """Opt-in local adapter for the R75 private Replay API, without patching R68."""
    from arachne_closed_loop_exec_r68 import Offsets, Replay, CLOSED_LOOP, schedule

    replay = Replay(world, arms=(CLOSED_LOOP,), order=schedule)
    policy = SlackGuard(world, relative)
    replay.engine.Telemetry = Offsets

    def phases(dag, rank, world, dvfs, estimates, switch_ms):
        require(switch_ms == SWITCH, "switch cost mismatch")
        items = a.d.phases(dag, rank, world, dvfs, estimates, switch_ms)
        if dvfs:
            policy.apply(dag, rank, items)
        return items

    def observation(row, ranks, world):
        sample = a.d.observation(row, ranks, world)
        if row["phase"] == "measure":
            policy.observe(replay.dags[row["iter"]], sample)
        return sample

    replay.api.phases, replay.api.observation = phases, observation
    return replay


def validate_tasks(tasks, model, world, widths):
    require(widths == pure_sps(model, world, widths) and widths, "unsafe SP menu")
    for t in tasks:
        sp = t["args"]["sp"]
        require(
            type(sp) is int
            and sp in widths
            and sp == len(set(t["gpus"])) == len(t["gpus"])
            and all(type(r) is int and 0 <= r < world for r in t["gpus"]),
            "unsafe SP placement",
        )


def check_bundle(bundle, cell, api=a):
    world, model, res = cell
    stage = bundle["stage"]
    require(stage == stage_for(cell), "source drift")
    offload = world == 16 and r76.offload(model, res)
    require(
        bundle["status"] == "READY"
        and bundle["save_on_cpu"] == bundle["cpu_offload"] == offload,
        "offload",
    )
    config, pairs = api.d.preflight(bundle, world)
    audit = api.r9.audit(config, bundle["receipts"])
    checked = nat_nz = 0
    for _, pair in pairs:
        for arm, record in pair["arms"].items():
            validate_tasks(record["tasks"], model, world, stage["sps"])
            for t in record["tasks"]:
                checked += 1
                if arm == "native":
                    nat_nz += t["args"]["target_sm_mhz"] != 0
    require(
        audit["FLOP_r"] == "1.0000" and nat_nz == 0 and len(pairs) == 60,
        "baseline audit",
    )
    require(api.d.dry_run(config, pairs)["FLOP_r"] == "1.0000", "replay dry run")
    return dict(audit, nat_nz=nat_nz, r=1, tasks=checked)


def delta(score, base):
    return {
        k: 100 * (v / base[k] - 1) if base[k] else None
        for k, v in score.items()
        if k in base
    }


def aggregate(rows):
    return {k: math.fsum(row[k] for row in rows) for k in rows[0]}


def ablation(graph, modes, logs):
    for label, (switch, guard) in modes.items():
        clocks = graph.choose(switch, guard)
        # Common scoring with transition charges even for the naive selector.
        logs[label].append(
            dict(
                **graph.score(clocks),
                locks=sum(bool(f) for f in clocks),
                guard_miss=int(
                    graph.score(clocks, SWITCH, True)["T_ms"] > graph.base["T_ms"]
                ),
                slower=int(graph.score(clocks)["T_ms"] > graph.base["T_ms"]),
            )
        )
    return clocks


def plan_cell(cell, cache):
    world, model, res = cell
    src = a.core.read(cache / (name(cell) + ".json"))
    bundle, placements = src["bundle"], src["placements"]
    stage = bundle["stage"]
    require(stage == stage_for(cell), "incorrect domain")
    api = r76.adapter() if world == 16 and model == r76.WAN else a
    baseline, train = anchors(stage, res)
    physics = Physics(train, world)
    reserves = leave_one_out(physics)
    prices = a.price_function(stage, native_prices(baseline, world), physics)
    ref = PURE / HW[world] / "per_cell_s2" / (name(cell) + ".json")
    if not ref.exists() and model != r76.COG:
        ref = ORIGINAL[world] / ref.name
    reference = a.core.read(ref) if ref.exists() else None
    config, pairs = api.d.preflight(bundle, world)
    warm, logs, counts = set(), defaultdict(list), Counter()
    for i, (row, pair) in enumerate(pairs):
        native, cs = (pair["arms"][arm] for arm in r9.ARMS)
        genes, _ = prices(row)
        require(
            native["tasks_in"] == genes["native"] and cs["tasks_in"] == genes["cs"],
            "cached price drift",
        )
        if reference:
            old = reference["receipts"]["plans"][i]["arms"]["native"]
            require(
                all(
                    native[k] == old[k] for k in ("trials", "selected_seed", "tasks_in")
                )
                and r9.placement_hash(old["tasks"])
                == r9.placement_hash(native["tasks"]),
                "Native search drift",
            )
            counts["native_matches"] += 1
        base = Graph(native["tasks"], physics, reserves, warm)
        pool = [(None, native["tasks"], base)]
        known = {r9.placement_hash(native["tasks"])}
        for trial in cs["trials"]:
            key = trial["placement_sha256"]
            if key in known:
                continue
            known.add(key)
            tasks = placements[key]
            validate_tasks(tasks, model, world, stage["sps"])
            graph = Graph(tasks, physics, reserves, warm)
            if all(
                graph.base[k] <= base.base[k]
                for k in ("T_ms", "E_j", "active_j", "B_gpu_s")
            ):
                pool.append((trial["seed"], tasks, graph))

        # Minimize guarded energy-delay product over all feasible GA seeds.
        def objective(candidate):
            graph = candidate[-1]
            score = graph.score(graph.choose())
            return score["T_ms"] * score["E_j"], score["T_ms"]

        seed, tasks, joint = min(pool, key=objective)
        cs["tasks"], cs["selected_seed"] = deepcopy(tasks), seed
        if row["phase"] == "warmup":
            warm.update(
                a.d.v4._phase_key(t)
                for ts in (native["tasks"], cs["tasks"])
                for t in ts
            )
            continue
        counts["placement_changes"] += seed is not None
        logs["Native"].append(base.base)
        logs["L1"].append(joint.base)
        for graph, label, raw, field in [
            (base, "L2", native["tasks"], "l2_sm_mhz"),
            (joint, "Joint", cs["tasks"], "target_sm_mhz"),
        ]:
            modes = {
                label + "_no_guard": (0, False),
                label + "_switch": (SWITCH, False),
                label: (SWITCH, True),
            }
            clocks = ablation(graph, modes, logs)
            graph.overlay(raw, clocks, field)
            counts[label + "_duration_eligible"] += sum(
                x[0][0] >= SWITCH * 10 for x in graph.table
            )
            counts[label + "_warm_eligible"] += sum(graph.eligible)
            counts[label + "_without_warm_gate"] += sum(
                bool(f) for f in Graph(raw, physics, reserves).choose()
            )
            for f in clocks:
                if f:
                    counts[f"{label}_MHz_{f}"] += 1
            require(
                all(
                    graph.score(clocks)[k] <= graph.base[k]
                    for k in ("T_ms", "E_j", "active_j")
                ),
                "unsafe lock",
            )
    offload = world == 16 and r76.offload(model, res)
    bundle.update(status="READY", save_on_cpu=offload, cpu_offload=offload)
    audit = check_bundle(bundle, cell, api)
    scores = {label: aggregate(rows) for label, rows in logs.items()}
    info = dict(
        audit=audit,
        counts=counts,
        sps=stage["sps"],
        workload=workload(stage),
        baseline_rows=len(baseline),
        baseline_locked=0,
        anchors=list(train),
        loo={"/".join(k): v for k, v in reserves.items()},
        totals=scores,
        vs_native_pct={k: delta(v, scores["Native"]) for k, v in scores.items()},
        joint_vs_L1_pct=delta(scores["Joint"], scores["L1"]),
        reference_sha256=g.digest(ref) if reference else None,
    )
    return bundle, info


def workload(stage):
    import statistics

    rows = stage["iters"][10:]
    tokens = [
        b * ((f + 3) // 4) * (row["h"] // 16) * (row["w"] // 16)
        for row in rows
        for b, f in row["clips"]
    ]
    model = stage["stage"].split("__")[0]
    return dict(
        model=model,
        layers_heads_head_dim=r9.MODELS[model],
        hw=[rows[0]["h"], rows[0]["w"]],
        clips=Counter(f"{b}x{f}" for row in rows for b, f in row["clips"]),
        count=len(tokens),
        tokens=dict(
            min=min(tokens),
            median=median(tokens),
            mean=mean(tokens),
            p90=sorted(tokens)[math.ceil(0.9 * len(tokens)) - 1],
            max=max(tokens),
            skew=max(tokens) / min(tokens),
            cv=statistics.pstdev(tokens) / mean(tokens),
        ),
    )


def build(cache, out):
    from tempfile import TemporaryDirectory

    r75.check_fingerprint()
    a.sparse.upstream()
    cells_info = {}
    require(not (out / "per_cell_s2").exists(), "use a fresh output")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        dest = Path(temp)
        for cell in cells():
            bundle, info = plan_cell(cell, cache)
            world, model, _ = cell
            if world == 16 and model == r76.WAN:
                info["export"] = "blocked: stock R75 lacks W16 Wan contract"
            else:
                path = dest / (name(cell) + ".json")
                save(path, bundle)
                loaded, _, _ = r75.load_plans(path, world)
                require(
                    check_bundle(loaded, cell) == info["audit"], "serialization drift"
                )
                info["export"] = g.digest(path)
            cells_info[name(cell)] = info
            print(name(cell), info["export"], flush=True)
        manifest = "".join(
            f"{g.digest(p)}  {p.name}\n" for p in sorted(dest.glob("*.json"))
        )
        (dest / "SHA256SUMS").write_text(manifest)
        save(
            out / "sealed.json",
            dict(
                cells=cells_info,
                manifest=g.digest(dest / "SHA256SUMS"),
                pilots={
                    str(p.relative_to(NOTES)): g.digest(p)
                    for w in HW
                    for p in inventory(w)
                },
                upstream=a.sparse.UPSTREAM_SHA,
                fingerprint=r37.fingerprint(),
                trace=g.digest(g.MANIFEST),
            ),
        )
        dest.rename(out / "per_cell_s2")


def read_seal(out):
    seal = a.core.read(out / "sealed.json")
    folder = out / "per_cell_s2"
    require(
        seal["manifest"] == g.digest(folder / "SHA256SUMS")
        and seal["trace"] == g.digest(g.MANIFEST)
        and seal["fingerprint"] == r75.check_fingerprint(),
        "invalid seal",
    )
    require(
        all(g.digest(NOTES / p) == digest for p, digest in seal["pilots"].items()),
        "pilot drift",
    )
    for cell in cells():
        digest = seal["cells"][name(cell)]["export"]
        path = folder / (name(cell) + ".json")
        if not digest.startswith("blocked"):
            require(g.digest(path) == digest, "plan drift")
            bundle, _, _ = r75.load_plans(path, cell[0])
            check_bundle(bundle, cell)
        else:
            require(not path.exists(), "unexpected export")
    return seal


def fits(cell):
    world, _, res = cell
    _, train = anchors(stage_for(cell, False), res)
    variants = {
        "R72": a.Physics(train, world),
        "R100": r100.Physics(train, world),
        "R103": Physics(train, world),
    }
    if world == 16:
        variants["R93"] = r93.Physics(train, world)
    if cell[1] == r76.COG:
        variants["R103_pure"] = Physics(anchors(stage_for(cell), res)[1], world)
    for p in variants.values():
        p.model = cell[1]
        if not isinstance(p, r100.Physics):
            p.predict = lru_cache(None)(p.predict)
    return variants


def errors(cell, variants):
    world, _, res = cell
    stage = stage_for(cell, False)
    d = a.anchor_design(stage, res)
    wanted = {
        k
        for k in r37.all_keys(stage)
        if k[6] in d["held_frames"]
        and k[7] == d["primary_sp"]
        and k[-1] == r37.GRIDS[world][0]
    }
    require(
        len(wanted) == 2 * len(d["held_frames"])
        and wanted.isdisjoint(d["cs"] + d["baseline"]),
        "bad validation keys",
    )
    measured, missing = rows_for(world, wanted, optional=True)
    result = {}
    for op in ("DIT", "VAE"):
        rows = []
        for k in sorted(measured):
            if k[4] != op:
                continue
            truth = g.totals(measured[k]["steady"])
            est = {m: {q: p.predict(k)[q] for q in truth} for m, p in variants.items()}
            row = dict(key=k, measured=truth, forecast=est)
            if op == "VAE":
                row["conv_work"] = vae_work(k)
                row["same_work_anchors"] = [
                    j
                    for j in variants["R103"].train
                    if j[4] == op and j[-1] == k[-1] and vae_work(j) == vae_work(k)
                ]
            rows.append(row)
        mape = (
            {
                m: {
                    q: mean(
                        100 * abs(r["forecast"][m][q] / r["measured"][q] - 1)
                        for r in rows
                    )
                    for q in ("ms", "energy_j")
                }
                for m in variants
            }
            if rows
            else {}
        )
        result[op] = dict(n=len(rows), knots=rows, mape_pct=mape)
    return dict(ops=result, missing=missing, frames=d["held_frames"])


def rescore(path, physics):
    # Historical full menus (may include Ring) are scored, never exported.
    rows = defaultdict(list)
    for plan in a.core.read(path)["receipts"]["plans"][10:]:
        for arm, unlocked, locked, field in [
            ("native", "Native", "L2", "l2_sm_mhz"),
            ("cs", "L1", "Joint", "target_sm_mhz"),
        ]:
            tasks = plan["arms"][arm]["tasks"]
            graph = Graph(
                tasks,
                physics,
                {("DIT", "steady"): {"reserve": 0}, ("VAE", "steady"): {"reserve": 0}},
            )
            clocks = tuple(t["args"][field] for t in graph.tasks)
            rows[unlocked].append(graph.base)
            rows[locked].append(
                dict(**graph.score(clocks), locks=sum(bool(f) for f in clocks))
            )
    totals = {arm: aggregate(v) for arm, v in rows.items()}
    return dict(
        input_sha256=g.digest(path),
        totals=totals,
        vs_native_pct={k: delta(v, totals["Native"]) for k, v in totals.items()},
        joint_vs_L1_pct=delta(totals["Joint"], totals["L1"]),
    )


def arm_metrics(arm):
    iters = arm["iterations"]
    require(
        [r["iter"] for r in iters] == list(range(10, 60))
        and arm["iter_FLOP_r"] == [1.0] * 50,
        "bad iteration coverage",
    )
    for field, raw in [("iter_ts", "time_s"), ("iter_es", "energy_j")]:
        require(
            arm[field] == [row[raw] for row in iters]
            and all(v > 0 for v in arm[field]),
            "invalid totals",
        )
    return dict(
        T_ms=1000 * math.fsum(arm["iter_ts"]),
        E_j=math.fsum(arm["iter_es"]),
        cw_wait_ms=math.fsum(r["switch_wait_ms"] for r in iters),
    )


def phases(sample, task):
    peers = [
        p
        for r in sample["ranks"]
        if r["rank"] in task["gpus"]
        for p in r["phases"]
        if p["phase"] == task["name"]
    ]
    require(
        len(peers) == len(task["gpus"])
        and all(p["active_ms"] > 0 and p["target_mhz"] == p["ack_mhz"] for p in peers),
        "incomplete or unacknowledged task",
    )
    return peers


def clock_pairs(doc, variants, base_label, lock_label, placement):
    def iterations(arm):
        return doc["arms"][arm]["iterations"]

    curves, groups, gates = defaultdict(list), defaultdict(list), Counter()
    physics = variants["R103"]
    reserves = leave_one_out(physics)
    for plan, ref, obs in zip(
        doc["receipts"]["plans"][10:],
        iterations(base_label),
        iterations(lock_label),
        strict=True,
    ):
        require(
            ref["source_iter"] == obs["source_iter"] == plan["source_iter"]
            and ref["clips"] == obs["clips"],
            "pair drift",
        )
        graph = Graph(plan["arms"][placement]["tasks"], physics, reserves)
        boost = [phases(ref, t) for t in graph.tasks]
        locked = [phases(obs, t) for t in graph.tasks]
        active = [max(p["active_ms"] for p in peers) for peers in boost]
        slack = graph.slacks(active)
        simulated = graph.slacks([row[0][0] for row in graph.table])
        # Counterfactual on this historical placement with its actual warmup gate.
        ungated = graph.choose()
        gates["without_warmup_locks"] += sum(bool(f) for f in ungated)
        gates["without_warmup_energy_delta_mJ"] += 1000 * (
            graph.score(ungated)["E_j"] - graph.base["E_j"]
        )
        graph.eligible = [
            allow and all(p["admitted"] for p in peers)
            for allow, peers in zip(graph.eligible, locked, strict=True)
        ]
        replacement = graph.choose()
        gates["proxy_guarded_energy_delta_mJ"] += 1000 * (
            graph.score(replacement)["E_j"] - graph.base["E_j"]
        )
        gates["proxy_boost_energy_mJ"] += 1000 * graph.base["E_j"]
        gates["proxy_guarded_time_delta_ms"] += (
            graph.score(replacement)["T_ms"] - graph.base["T_ms"]
        )
        gates["proxy_boost_time_ms"] += graph.base["T_ms"]
        hit = set()
        seen = set()
        for i, (t, peers, control) in enumerate(
            zip(graph.tasks, locked, boost, strict=True)
        ):
            op = t["args"]["task_type"]
            ranks = set(t["gpus"])
            first = len(ranks - seen) / len(ranks) if op == "DIT" else 0
            if op == "DIT":
                seen.update(ranks)
            require(all(p["target_mhz"] == 0 for p in control), "locked control")
            target_set = {p["target_mhz"] for p in peers}
            require(len(target_set) == 1, "mixed gang targets")
            (f,) = target_set
            if op == "DIT":
                gates["dit"] += 1
                gates["requested"] += any(p["requested_mhz"] != 0 for p in peers)
                gates["admitted"] += all(p["admitted"] for p in peers)
                gates["unseen"] += all(p["phase_ms"] == 0 for p in peers)
                gates["locked"] += bool(f)
                gates["positive_slack"] += slack[i] > 1e-6
                gates["slack_above_two_switches"] += slack[i] > 2 * SWITCH
                gates["admitted_with_slack"] += (
                    slack[i] > 2 * SWITCH and graph.eligible[i]
                )
                gates["guarded_locks"] += bool(replacement[i])
                if replacement[i]:
                    needed = (
                        safe_cost(
                            graph.table[i][0][0],
                            graph.table[i][replacement[i]][0],
                            graph.errors[i],
                            SWITCH,
                        )
                        - graph.table[i][0][0]
                    )
                    gates["guarded_insufficient_reconstructed_slack"] += (
                        slack[i] < needed
                    )
            if not f:
                continue
            hit.add(f)
            actual = max(p["active_ms"] for p in peers)
            predicted = {}
            for label, model in variants.items():
                if label == "R103_pure":
                    continue
                b = cost(t, model, 0, first)[0]
                locked_ms = cost(t, model, f, first)[0]
                predicted[label] = dict(
                    boost_ms=b, lock_ms=locked_ms, stretch_pct=100 * (locked_ms / b - 1)
                )
            curves[f"{op}/{f}"].append(
                dict(
                    iter=ref["iter"],
                    task=t["name"],
                    sp=len(peers),
                    boost_ms=active[i],
                    lock_ms=actual,
                    stretch_pct=100 * (actual / active[i] - 1),
                    boost_rank_ms=sum(p["active_ms"] for p in control),
                    lock_rank_ms=sum(p["active_ms"] for p in peers),
                    delivered_mhz=mean(
                        p["delivered_mhz"]
                        for p in peers
                        if isinstance(p["delivered_mhz"], (int, float))
                    )
                    if any(isinstance(p["delivered_mhz"], (int, float)) for p in peers)
                    else None,
                    forecast=predicted,
                    boost_slack_proxy_ms=slack[i],
                    predicted_slack_ms=simulated[i],
                    guard_target_mhz=replacement[i],
                )
            )
        label = "+".join(map(str, sorted(hit))) if hit else "unlocked"
        groups[label].append(
            (
                ref["time_s"] * 1000,
                obs["time_s"] * 1000,
                ref["energy_j"],
                obs["energy_j"],
            )
        )
    splits = {}
    for label, values in groups.items():
        bt, lt, be, le = map(math.fsum, zip(*values, strict=True))
        splits[label] = dict(
            n=len(values),
            delta_ms=lt - bt,
            delta_j=le - be,
            T_pct=100 * (lt / bt - 1),
            E_pct=100 * (le / be - 1),
        )
    result = {}
    for k, rows in curves.items():
        metrics = {}
        for m in rows[0]["forecast"]:
            metrics[m] = dict(
                mean_pct=mean(r["forecast"][m]["stretch_pct"] for r in rows),
                mae_pp=mean(
                    abs(r["forecast"][m]["stretch_pct"] - r["stretch_pct"])
                    for r in rows
                ),
                mae_ms=mean(
                    abs(
                        (r["forecast"][m]["lock_ms"] - r["forecast"][m]["boost_ms"])
                        - (r["lock_ms"] - r["boost_ms"])
                    )
                    for r in rows
                ),
            )
        result[k] = dict(
            n=len(rows),
            mean_pct=mean(r["stretch_pct"] for r in rows),
            weighted_pct=100
            * (sum(r["lock_ms"] for r in rows) / sum(r["boost_ms"] for r in rows) - 1),
            rank_weighted_pct=100
            * (
                sum(r["lock_rank_ms"] for r in rows)
                / sum(r["boost_rank_ms"] for r in rows)
                - 1
            ),
            forecast=metrics,
            rows=rows,
        )
    return dict(gates=gates, groups=splits, curves=result)


def feedback_check(doc, physics):
    """Causal shadow veto count on old CL targets, never a counterfactual T/E."""
    reserve = max(
        v["reserve"] for (op, _), v in leave_one_out(physics).items() if op == "DIT"
    )
    loop = SlackGuard(doc["world_size"], reserve)
    counts = Counter()
    (arm,) = doc["arms"].values()
    for plan, sample in zip(
        doc["receipts"]["plans"][10:], arm["iterations"], strict=True
    ):
        tasks = plan["arms"]["cs"]["tasks"]
        dag = a.d.v4._Dag(tasks, doc["world_size"])
        for task in dag.ordered:
            peers = phases(sample, task)
            if not any(p["target_mhz"] for p in peers):
                continue
            counts["historical_locks"] += 1
            counts["veto_from_earlier_sample"] += loop.identity(task) in loop.veto
            counts["any_peer_low_handoff"] += any(
                p["handoff_slack_ms"] <= SWITCH + reserve * p["active_ms"]
                for p in peers
            )
        loop.observe(dag, sample)
    return dict(counts=counts, reserve=reserve)


def hardware(cell, variants):
    from merge_arachne_r75_gate_r81 import reset

    world, _, _ = cell
    root = SOURCE / ("h100_9of9_live_v5" if world == 8 else "5090_9of9_live_r99")
    origin = a.core.read(ORIGINAL[world] / (name(cell) + ".json"))
    data = {}
    for role in ("4arm", "cl"):
        matches = sorted(root.glob(f"**/{name(cell)}/{role}/*/result_r75.json"))
        require(len(matches) <= 1, "ambiguous replicate")
        if not matches:
            continue
        path = matches[0]
        doc = a.core.read(path)
        reset(path.parent, world)
        require(
            doc["world_size"] == world
            and doc["cell_id"] == origin["stage"]["stage"]
            and doc["switch_ms"] == SWITCH
            and doc["worker"] == "arachne_d46_worker.replay"
            and doc["receipts"]["plans"] == origin["receipts"]["plans"]
            and doc["n_iters"] == 50
            and doc["n_warmup_iters"] == 10
            and doc["receipts"]["completed_warmup_ids"] == list(range(10))
            and doc["receipts"]["completed_measured_ids"] == list(range(10, 60))
            and doc["save_on_cpu"] == (world == 16 and r76.offload(cell[1], cell[2]))
            and doc.get("gpu_executed", True) is True
            and not doc.get("dry_run"),
            "receipt mismatch",
        )
        metrics = {k: arm_metrics(arm) for k, arm in doc["arms"].items()}
        data[role] = dict(
            source=str(path.relative_to(NOTES)), sha256=g.digest(path), totals=metrics
        )
        if role == "4arm":
            data[role].update(
                vs_native_pct={
                    k: delta(v, metrics["Native"]) for k, v in metrics.items()
                },
                joint_vs_L1_pct=delta(metrics["L1+L2"], metrics["L1"]),
                joint=clock_pairs(doc, variants, "L1", "L1+L2", "cs"),
                only=clock_pairs(doc, variants, "Native", "L2", "native"),
            )
        elif "4arm" in data:
            (cl,) = metrics.values()
            data[role].update(
                feedback_shadow=feedback_check(doc, variants["R103"]),
                vs_L1_pct=delta(cl, data["4arm"]["totals"]["L1"]),
                vs_native_pct=delta(cl, data["4arm"]["totals"]["Native"]),
            )
    return data or None


def flexsp():
    path = NOTES / "r94_flexsp_5090_full12/merged_12of12.json"
    doc = a.core.read(path)
    require(
        doc["complete"]
        and len(doc["cells"]) == 12
        and doc["Base_nz"] == 0
        and doc["FLOP_r"] == 1,
        "FlexSP contract",
    )
    table = {}
    for cell, record in doc["cells"].items():
        arms = {label: row["measured"] for label, row in record["metrics"].items()}
        table[cell] = {
            label: delta(arms["L1+L2-full"], arms[label])
            for label in ("Base", "L1", "L1+L2-open")
        }
    return dict(
        source=str(path.relative_to(NOTES)),
        sha256=g.digest(path),
        full_vs_pct=table,
        balanced=doc["balanced"],
    )


def split_analysis(data):
    """Retain measured gang pairs in M. Put every inferred duration and policy in C."""
    diagnostics = {}
    if not data or "4arm" not in data:
        return diagnostics
    if "cl" in data:
        diagnostics["feedback_shadow"] = data["cl"].pop("feedback_shadow")
    for arm in ("only", "joint"):
        record = data["4arm"][arm]
        gates = record["gates"]
        diagnostics[arm] = dict(
            gates={
                k: gates.pop(k)
                for k in list(gates)
                if k not in ("dit", "locked", "requested", "admitted", "unseen")
            },
            curves={},
        )
        for key, curve in record["curves"].items():
            model = diagnostics[arm]["curves"][key] = dict(
                forecast=curve.pop("forecast"), rows=[]
            )
            for row in curve["rows"]:
                model["rows"].append(
                    dict(
                        iter=row["iter"],
                        task=row["task"],
                        **{
                            k: row.pop(k)
                            for k in (
                                "forecast",
                                "boost_slack_proxy_ms",
                                "predicted_slack_ms",
                                "guard_target_mhz",
                            )
                        },
                    )
                )
    return diagnostics


def evaluate(out):
    seal = read_seal(out)
    forecasts, validation, measured, diagnostics = {}, {}, {}, {}
    for cell in cells():
        w, model, _ = cell
        key = name(cell)
        models = fits(cell)
        validation[key] = errors(cell, models)
        original = ORIGINAL[w] / (key + ".json")
        prior = r100.ROOT / "per_cell_s2" / original.name
        forecasts[key] = {
            "R72" if w == 8 else "R93": rescore(original, models["R103"]),
            "R100": rescore(prior, models["R103"]) if prior.exists() else None,
            "R103": seal["cells"][key],
        }
        measured[key] = hardware(cell, models)
        diagnostics[key] = split_analysis(measured[key])
    doc = {
        "[M]": dict(arachne=measured, flexsp=flexsp()),
        "[C]": dict(actions=forecasts, heldout=validation, clock_check=diagnostics),
        "seal_sha256": g.digest(out / "sealed.json"),
        "switch_ms": SWITCH,
        "basis": "CPU predictions on frozen plans. No feedback credit. Null means unavailable. Measured arm totals are historical only. Clock-pair forecasts, slack proxies and counterfactual gates are CPU diagnostics.",
    }
    save(out / "comparison.json", doc)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("search", "build", "evaluate"))
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path, default=ROOT)
    p.add_argument("--world", type=int, choices=(8, 16))
    opts = p.parse_args()
    if opts.command == "search":
        search_all(opts.cache, opts.workers, opts.world)
    elif opts.command == "build":
        build(opts.cache, opts.out)
    else:
        evaluate(opts.out)


if __name__ == "__main__":
    main()

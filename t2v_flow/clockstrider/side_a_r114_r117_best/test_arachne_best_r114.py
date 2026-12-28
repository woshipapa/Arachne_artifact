"""CPU-only behavioral, concurrency, paired-executor and isolated-package checks."""
from __future__ import annotations

import ast
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "side_a_r101_r105/papers/atc_clockstrider/scripts"
sys.path[:0] = [str(SCRIPTS / name) for name in ("common", "atc47", "atc48")
                if (SCRIPTS / name).is_dir()]
sys.path.insert(0, str(HERE))
import arachne_best_r114 as best  # noqa: E402
import broker_campaign_best_r114 as campaign  # noqa: E402

CELL = "wan21_1_3b__Stage1_360p"


def controller(world=8, **overrides):
    family = {8: "h100", 16: "5090"}[world]
    return best.BestClosedLoopL2(world, best.v2.profile(world, CELL),
                                config=best.BestConfig.profile(family, **overrides))


def task(frames, ranks, mhz=0, parents=(), kind="DIT"):
    return dict(name=f"1_{frames}_656_352_r0_{kind}_g0", gpus=ranks,
                dependencies=list(parents),
                args=dict(task_type=kind, sp=len(ranks), target_sm_mhz=mhz))


def sample(loop, *, plan=0, active=1000., finish=2000., wall=2010., wait=0.,
           admitted=True, gap=None, warmup=False):
    probe = task(65, [0, 1], plan)
    tasks = [probe, task(129, [2])]
    times = {0: (0., active), 1: (0., active), 2: (0., finish)}
    if gap is not None:
        tasks.append(task(5, [3], parents=[probe["name"]]))
        times[3] = (active + gap, active + gap + 50.)
    dag = best.d.v4._Dag(tasks, loop.world)
    estimates = {best.d.v4._phase_key(t): times[t["gpus"][0]][1] - times[t["gpus"][0]][0]
                 for t in tasks}
    if not admitted:
        estimates[best.d.v4._phase_key(probe)] = 100.
    ranks = []
    for rank in range(loop.world):
        phases = best.d.phases(dag, rank, loop.world, not warmup, estimates, 15.)
        if not warmup:
            loop.apply(dag, rank, phases, estimates)
        for _, p in phases:
            start, end = times[rank]
            p.update(start_ms=start, end_ms=end, active_ms=end - start,
                     cw_wait_ms=wait if rank == 1 else 0., ack_mhz=p["target_mhz"])
        ranks.append(dict(rank=rank, time_s=wall / 1000, energy_j=560 * wall / 1000,
                          phases=[p for _, p in phases]))
    row = dict(time_s=wall / 1000, ranks=ranks)
    loop.observe(dag, row, warmup=warmup)
    assert row["feedback_evals"] == sum(row[k] for k in ("step_downs", "rollbacks_or_vetoes", "holds"))
    return row


def action(row):
    return row["feedback_actions"][0]


@pytest.mark.parametrize("family,lead", [("h100", 20), ("5090", 8)])
def test_profiles_and_independent_toggles(family, lead):
    cfg = best.BestConfig.profile(family)
    assert all(getattr(cfg, flag) for flag in best.FLAG_NAMES)
    assert cfg.pre_unlock_lead_ms == lead
    assert not any(getattr(best.BestConfig.profile(family, "open"), flag) for flag in best.FLAG_NAMES)
    for flag in best.FLAG_NAMES:
        changed = replace(cfg, **{flag: False})
        assert not getattr(changed, flag)
        assert all(getattr(changed, other) for other in best.FLAG_NAMES if other != flag)


@pytest.mark.parametrize("world,rung", [(8, 1650), (16, 2100)])
def test_two_safe_observations_step_down_and_stable_rung(world, rung):
    loop = controller(world)
    assert sample(loop)["step_downs"] == 0
    row = sample(loop)
    assert row["step_downs"] == 1 and action(row)["next_mhz"] == rung
    assert action(row)["wall_stretch_ms"] == 0 and action(row)["net_j"] < 0
    third = sample(loop)
    assert third["applied_step_downs"] == 1
    assert action(third)["reason"] == "rung_dwell"


@pytest.mark.parametrize("wait,expected", [(15., False), (15.01, False), (60., False)])
def test_net_slack_does_not_double_count_clock_wait(wait, expected):
    row = sample(controller(), plan=1350, wait=wait)
    assert (action(row)["reason"] == "clock_wait_slack") is expected
    assert row["rollbacks_or_vetoes"] == 0


def test_low_net_slack_wait_and_severe_two_consecutive():
    row = sample(controller(), plan=1350, wait=16., gap=20.)
    assert action(row)["reason"] == "clock_wait_slack"
    loop = controller()
    assert sample(loop, plan=1350, wait=61.)["rollbacks_or_vetoes"] == 0
    row = sample(loop, plan=1350, wait=61.)
    assert row["rollbacks_or_vetoes"] == 1
    assert action(row)["reason"] == "clock_wait_slack"


def test_severe_wait_streak_breaks_on_healthy_observation():
    loop = controller()
    for wait in (61., 0., 61., 0., 61.):
        assert sample(loop, plan=1350, wait=wait)["rollbacks_or_vetoes"] == 0


def test_task_criticality_does_not_taint_entire_wide_rank():
    loop = controller()
    small, long = task(65, [0], 1350), task(129, [1])
    wide = task(5, [0, 1])
    tasks = [small, long, wide]
    dag = best.d.v4._Dag(tasks, 8)
    estimates = {best.d.v4._phase_key(t): ms for t, ms in zip(tasks, (1000., 2000., 100.))}
    ranks = []
    for rank in range(8):
        phases = best.d.phases(dag, rank, 8, True, estimates, 15.)
        for t, p in phases:
            start, end = (2000., 2100.) if t["name"] == wide["name"] else (0., 1000. if rank == 0 else 2000.)
            p.update(active_ms=end - start, start_ms=start, end_ms=end, cw_wait_ms=0., ack_mhz=p["target_mhz"])
        ranks.append(dict(rank=rank, time_s=2.11, energy_j=1000., phases=[p for _, p in phases]))
    row = dict(time_s=2.11, ranks=ranks)
    loop.observe(dag, row)
    decisions = {a["phase"]: a for a in row["feedback_actions"]}
    assert not decisions[small["name"]]["critical"]
    assert decisions[small["name"]]["next_mhz"] == 1350
    slack, critical_ranks = best.v2.critical_path(dag, {small["name"]: 1000., long["name"]: 2000., wide["name"]: 100.})
    assert 0 in critical_ranks and slack[small["name"]] == 1000.


def test_noise_robust_rollback_cooldown_and_clean_readmission():
    loop = controller()
    sample(loop, plan=1350)
    assert sample(loop, plan=1350, wall=2040.)["rollbacks_or_vetoes"] == 0
    assert action(sample(loop, plan=1350))["overshoot_streak"] == 0
    assert sample(loop, plan=1350, wall=2040.)["rollbacks_or_vetoes"] == 0
    assert action(sample(loop, plan=1350, wall=2040.))["reason"] == "overshoot"
    for remaining in (2, 1, 0):
        row = sample(loop, plan=1350)
        assert action(row)["reason"] == "cooldown"
        assert action(row)["cooldown_left"] == remaining
        assert action(row)["target_mhz"] == 0
    assert action(sample(loop, plan=1350))["reason"] == "readmission_guard"
    assert action(sample(loop, plan=1350))["reason"] == "readmission_trial"
    clean = action(sample(loop, plan=1350))
    assert clean["target_mhz"] == 1350 and clean["baseline_ms"] is None
    assert not loop.veto  # no permanent blacklist


def test_wall_baselines_are_matched_to_executed_rung():
    loop = controller()
    sample(loop)
    sample(loop)
    row = sample(loop, wall=2200.)
    assert action(row)["target_mhz"] == 1650
    assert action(row)["baseline_ms"] is None and not action(row)["overshoot"]
    assert sample(loop, wall=2200.)["rollbacks_or_vetoes"] == 0


def test_strikes_are_bounded_and_require_longer_readmission_guard():
    loop = controller()
    sample(loop, plan=1350)
    state = next(state for (_, plan), state in loop.states.items() if plan == 1350)
    state.strikes = loop.config.max_strikes
    sample(loop, plan=1350, wall=2040.)
    sample(loop, plan=1350, wall=2040.)
    assert state.strikes == 2
    for _ in range(3):
        sample(loop, plan=1350)
    for _ in range(3):
        assert action(sample(loop, plan=1350))["reason"] == "readmission_guard"
    assert action(sample(loop, plan=1350))["reason"] == "readmission_trial"


def test_warmup_reserve_only_uses_prior_completed_same_shape_rung():
    loop = controller()
    loop.model["DIT"]["reserve"] = .2
    for _ in range(3):
        sample(loop, warmup=True)
    row = sample(loop)
    info = action(row)
    assert info["reserve_prior_count"] == 3 and info["reserve_fraction"] == .02
    other = controller(warmup_reserve=False)
    other.model["DIT"]["reserve"] = .2
    for _ in range(3):
        sample(other, warmup=True)
    assert action(sample(other))["reserve_fraction"] == .2
    locked = action(sample(loop, plan=1650))
    assert locked["reason"] == "rung_dwell"
    # No unrelated shape or unrung samples enter the locked-rung reserve.
    key = (best.d.v4._phase_key(task(65, [0, 1])), 1650)
    assert len(loop.history[key]) == 1


def test_proposals_recheck_new_placement_and_unknown_work():
    loop = controller()
    sample(loop)
    sample(loop)
    probe = task(65, [0, 1])
    consumer = task(129, [2], parents=[probe["name"]])
    dag = best.d.v4._Dag([probe, consumer], 8)
    result = loop.targets(dag, {best.d.v4._phase_key(t): 1000. for t in dag.ordered})
    assert result.get(probe["name"], 0) == 0


def sandwich(*, ms=10., slack=20., previous=1650, following=1500, gang=(0,)):
    dit1, vae, dit2 = task(65, list(gang), previous), task(5, list(gang), kind="VAE"), task(129, list(gang), following)
    def p(t, mhz, duration, admitted):
        return dict(phase=t["name"], requested_mhz=mhz, target_mhz=mhz, phase_ms=duration,
                    admitted=admitted, consumer_handoff_slack_ms=slack)
    return {r: [(dit1, p(dit1, previous, 1000., True)), (vae, p(vae, 0, ms, False)),
                (dit2, p(dit2, following, 1000., True))] for r in gang}


def test_sandwich_preserves_request_and_is_gang_consistent_and_pure():
    original = sandwich(gang=(0, 1))
    before = deepcopy(original)
    out = best.bridge_boost_sandwiches(original, controller().model)
    assert original == before
    for phases in out.values():
        p = phases[1][1]
        assert p["target_mhz"] == 1650 and p["requested_mhz"] == 0 and p["inherited_hold"]
        assert not p["admitted"] and not p["fresh_lock"]
    assert best.bridge_boost_sandwiches(original, controller().model, enabled=False) == before


@pytest.mark.parametrize("kwargs", [dict(ms=30.), dict(ms=0.), dict(slack=0.), dict(previous=0), dict(following=0)])
def test_sandwich_rejects_unprofitable_or_non_locked_edges(kwargs):
    phases = sandwich(**kwargs)
    assert best.bridge_boost_sandwiches(phases, controller().model) == phases


def test_sandwich_rejects_split_or_missing_gang_and_admitted_vae():
    phases = sandwich(gang=(0, 1))
    phases[1][0][1]["target_mhz"] = 1350
    assert best.bridge_boost_sandwiches(phases, controller().model) == phases
    phases = sandwich(gang=(0, 1))
    del phases[1]
    assert best.bridge_boost_sandwiches(phases, controller().model) == phases
    phases = sandwich()
    phases[0][1][1]["admitted"] = True
    assert best.bridge_boost_sandwiches(phases, controller().model) == phases


class FakeDeps:
    def __init__(self):
        self.events = []
    def before(self, t):
        self.events.append(("before", t["name"]))
    def complete(self, t):
        self.events.append(("complete", t["name"]))
    def drain(self):
        self.events.append(("drain", None))


def test_sandwich_executor_has_only_direct_lock_transition():
    calls = []
    writer = best.BestClockWriter(calls.append, 8)
    try:
        phases = best.bridge_boost_sandwiches(sandwich(), controller().model)[0]
        best.run_phases(phases, FakeDeps(), writer, lambda _: None, lambda: None)
        assert calls == [1650, 1500]
        assert len(writer.audit) == 2
        assert phases[1][1]["ack_mhz"] == 1650
    finally:
        writer.close()


def test_nonblocking_boost_reports_real_outstanding_ack_and_fences_next_downshift():
    started, release = threading.Event(), threading.Event()
    calls = []
    def write(mhz):
        calls.append(mhz)
        if mhz == 0:
            started.set()
            assert release.wait(2.)
    writer = best.BestClockWriter(write, 8)
    try:
        writer.enter(1650, "locked")
        row = writer.enter(0, "boost")
        assert started.wait(1.)
        assert row["ack_mhz"] == 1650  # never fabricated zero
        assert row["cw_wait_ms"] > 0
        release.set()
        later = writer.enter(1350, "next_locked")
        assert later["ack_mhz"] == writer.applied == 1350
        assert calls == [1650, 0, 1350]
    finally:
        release.set()
        writer.close()


def test_clock_error_propagates_at_fence():
    def broken(_):
        raise RuntimeError("clock failed")
    writer = best.BestClockWriter(broken, 8)
    with pytest.raises(RuntimeError, match="clock failed"):
        writer.enter(1350, "lock")
    # Don't invoke a second failing cleanup transition in this test.
    writer.pool.shutdown(wait=True)


@pytest.mark.parametrize("world", [8, 16])
def test_native_l1_zero_calibration_locks_and_writes(world):
    calls = []
    writer = best.BestClockWriter(calls.append, world)
    writer.submit(0, "session_setup")
    writer.wait()
    calls.clear()
    start = len(writer.audit)
    try:
        for arm in ("Native", "L1"):
            phases = sandwich(previous=0, following=0)[0]
            for _, p in phases:
                p.update(requested_mhz=0, target_mhz=0, admitted=False)
            best.run_phases(phases, FakeDeps(), writer, lambda _: None, lambda: None,
                            baseline=True)
            assert not calls and len(writer.audit) == start
            assert all(p["requested_mhz"] == p["target_mhz"] == p["ack_mhz"] == 0 for _, p in phases)
    finally:
        writer.close()


def test_baseline_rejects_unrestored_arm():
    writer = best.BestClockWriter(lambda _: None, 8)
    try:
        writer.enter(1350, "previous")
        with pytest.raises(ValueError, match="baseline requires"):
            writer.enter(0, "Native", baseline=True)
    finally:
        writer.close()


@pytest.mark.parametrize("lead,remaining,expected", [(20., [5., 19., 20., 39., 80.], 2),
                                                    (8., [3., 9., 12.], 1),
                                                    (20., [3., 19.], None),
                                                    (20., [80., 100.], None)])
def test_preunlock_terminal_scheduler(lead, remaining, expected):
    controller = best.PreUnlockController(lead)
    assert controller.schedule(1650, 0, remaining) == expected
    assert controller.schedule(0, 0, remaining) is None
    assert controller.schedule(1650, 1350, remaining) is None


class FakeBlock:
    def __init__(self):
        self.hooks = []
    def register_full_backward_pre_hook(self, hook):
        self.hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.hooks.remove(hook))


def test_preunlock_hooks_fire_only_async_unlock_and_always_remove_handles():
    blocks, calls = [FakeBlock() for _ in range(4)], []
    writer = best.BestClockWriter(calls.append, 8)
    controller = best.PreUnlockController(20.)
    try:
        writer.enter(1650, "locked")
        with controller.hooks(blocks, [5., 22., 50., 80.], writer, "dit",
                              lambda: SimpleNamespace(record=lambda: None)) as stamps:
            for i in (3, 2):
                blocks[i].hooks[0]()
            assert writer.target == 1650
            blocks[1].hooks[0]()
            assert writer.target == 0
            blocks[0].hooks[0]()
            assert set(stamps) == {0, 1, 2, 3}
        writer.wait()
        assert calls == [1650, 0]
        assert controller.events[0]["pre_unlock_lead_ms"] == 22.
        assert all(not block.hooks for block in blocks)
        with pytest.raises(RuntimeError):
            with controller.hooks(blocks, [], writer, "dit", lambda: None):
                raise RuntimeError("compute failed")
        assert all(not block.hooks for block in blocks)
    finally:
        writer.close()


def tail(**changes):
    values = dict(family="5090", now_ms=1000., critical_done_ms=2000., compute_done=True,
                  publish_done=True, fences_done=True, idle_w=200., park_w=50., switch_pair_j=20.)
    values.update(changes)
    return best.plan_tail_park(**values)


@pytest.mark.parametrize("family,mhz", [("h100", 1350), ("5090", 1650)])
def test_tail_roi_and_automatic_prerestore_plan(family, mhz):
    plan = tail(family=family)
    assert plan.mhz == mhz and plan.restore_at_ms == 1960.
    assert plan.dwell_s == .93 and plan.predicted_net_j == pytest.approx(119.5)
    assert plan.restore_lead_ms >= 40


@pytest.mark.parametrize("changes", [dict(compute_done=False), dict(publish_done=False),
    dict(fences_done=False), dict(critical_done_ms=1300.), dict(critical_done_ms=999.),
    dict(park_w=200.), dict(switch_pair_j=1000.), dict(enabled=False)])
def test_tail_never_parks_with_obligation_or_insufficient_roi(changes):
    assert tail(**changes) is None


def test_tail_prerestore_runs_independently_and_early_barrier_cancels(monkeypatch):
    timers = []
    class Timer:
        def __init__(self, delay, callback):
            self.delay, self.callback = delay, callback
            self.cancelled = False
            timers.append(self)
        def start(self):
            pass
        def cancel(self):
            self.cancelled = True
        def join(self):
            pass
    monkeypatch.setattr(best.threading, "Timer", Timer)
    monkeypatch.setattr(best.time, "perf_counter", lambda: 11.)
    calls = []
    writer = best.BestClockWriter(calls.append, 16)
    parker = best.TailParker(writer)
    try:
        parker.start(tail(), origin=10.)
        writer.wait()
        assert timers[0].delay == pytest.approx(.96)
        assert writer.applied == 1650
        timers[0].callback()  # timer thread's action, while main would be in barrier
        writer.wait()
        assert writer.applied == 0
        parker.close()
        assert calls == [1650, 0] and timers[0].cancelled
        parker.start(tail(), origin=10.)
        parker.close()  # early barrier release cannot leave a future downclock
        assert timers[1].cancelled and writer.applied == 0
    finally:
        writer.close()


def synthetic_pairs():
    pairs = []
    for i in range(60):
        tasks = [task(65, [0], 1350)]
        pairs.append((dict(iter=i, source_iter=100 + i,
                           phase="warmup" if i < 10 else "measure"),
                      dict(arms=dict(cs=dict(tasks=tasks), native=dict(tasks=[task(65, [0])])))))
    return pairs


@pytest.mark.parametrize("include_native", [False, True])
def test_real_same_process_executor_balanced_order_state_work_and_per_iteration_units(include_native):
    pairs = synthetic_pairs()
    seen, identities, history = [], {}, defaultdict_list()
    def execute_one(row, arm, tasks, dvfs, state):
        seen.append((row["iter"], arm, id(tasks), dvfs))
        identities.setdefault(arm, id(state))
        assert identities[arm] == id(state)
        assert list(state.estimates) == list(range(row["iter"]))
        state.estimates[row["iter"]] = arm
        history[arm].append(row["iter"])
        return dict(iter=row["iter"], source_iter=row["source_iter"], FLOP_r=1.,
                    time_s=2. if arm == best.BEST else 2.1,
                    energy_j=1800. if arm == best.BEST else 2000.)
    samples = best.execute_interleaved(pairs, execute_one, include_native=include_native)
    filtered = [arm for _, arm, _, _ in seen if arm in (best.OPEN, best.BEST)]
    assert filtered[:8] == [best.OPEN, best.BEST, best.BEST, best.OPEN,
                            best.BEST, best.OPEN, best.OPEN, best.BEST]
    for i in range(60):
        cs = [entry for entry in seen if entry[0] == i and entry[1] in (best.OPEN, best.BEST)]
        assert cs[0][2] == cs[1][2]  # same pinned tasks, not two independently made plans
        assert all(entry[3] == (i >= 10) for entry in cs)
    assert len(set(identities.values())) == len(samples)
    assert all(ids == list(range(60)) for ids in history.values())
    assert all([row["iter"] for row in rows] == list(range(10, 60)) for rows in samples.values())
    report = best.paired_report(samples)
    assert report["paired_summary"]["n_pairs"] == 50
    assert report["paired_summary"]["delta_t_s_per_iter"] == pytest.approx(-.1)
    assert report["paired_summary"]["kj_saved_per_iter"] == .2  # not 10 kJ/block
    rows = [r for r in report["per_iteration"] if r["arm"] == best.BEST]
    assert all(r["kj_saved_vs_base"] == .2 and r["s_per_iter"] == 2. for r in rows)
    assert all((r["kj_saved_vs_native"] == .2) if include_native else
               r["kj_saved_vs_native"] is None for r in rows)


def defaultdict_list():
    from collections import defaultdict
    return defaultdict(list)


@pytest.mark.parametrize("mutation", ["warmup", "flop", "source", "plan", "tokens"])
def test_paired_report_rejects_unpaired_or_contaminated_records(mutation):
    samples = {arm: [dict(iter=i, source_iter=100 + i, time_s=2., energy_j=2000., FLOP_r=1.,
                          cs_plan_sha256="same", input_seed=2027 + i) for i in range(10, 60)]
               for arm in (best.OPEN, best.BEST)}
    row = samples[best.BEST][0]
    if mutation == "warmup":
        row["iter"] = 9
    elif mutation == "flop":
        row["FLOP_r"] = .99
    elif mutation == "source":
        row["source_iter"] += 1
    elif mutation == "plan":
        row["cs_plan_sha256"] = "different"
    else:
        row["input_seed"] += 1
    with pytest.raises(ValueError):
        best.paired_report(samples)


def test_campaign_execution_is_direct_same_process_not_a_design_note(monkeypatch, tmp_path):
    block = SimpleNamespace(mode="4arm", cell=CELL, plan=Path("p.json"), world=8,
                            family="h100", digest="digest", offload=False)
    blocks = [SimpleNamespace(**{**vars(block), "cell": str(i)}) for i in range(8)] + [block]
    monkeypatch.setattr(campaign.base, "matrix", lambda _: blocks)
    calls = []
    monkeypatch.setattr(campaign.best, "main", lambda flags: calls.append(flags) or 0)
    monkeypatch.setattr(campaign.subprocess, "check_output", lambda *_a, **_k: pytest.fail("subprocess arm"))
    assert campaign.main(["h100", "--execute", "--same-process-pair", "--include-native",
                          "--cell", CELL, "--out", str(tmp_path / "new.json")]) == 0
    assert len(calls) == 1 and "--include-native" in calls[0] and "--execute" in calls[0]


@pytest.mark.parametrize("world", [8, 16])
def test_wired_worker_replay_cpu_doubles_all_240_iterations(monkeypatch, world):
    """Exercise the production replay with CPU doubles at device boundaries.

    This checks the actual integration: all arm state, phase runner, broker
    options, warmup observer, rank gather, per-arm reset and exact FLOP guard.
    No CUDA, torch, NVML or transport implementation is imported or called.
    """
    from contextlib import contextmanager
    from types import ModuleType
    import time

    geometry = best.d.r9.MODELS["wan21_1_3b"]
    class Tensor:
        def __truediv__(self, _):
            return self
    class Mod(list):
        def parameters(self):
            return []
        def zero_grad(self, **_):
            pass
    mod = Mod([FakeBlock(), FakeBlock()])
    _sp_ctx = lambda *_: None
    class _CommStats:
        a2a_ms = ring_ms = 0.
        @classmethod
        def reset(cls):
            pass
    def stock_dit():
        return _sp_ctx, _CommStats
    models = ModuleType("arachne_d46_models")
    models.build = lambda *_: (None, mod, stock_dit, geometry)
    monkeypatch.setitem(sys.modules, "arachne_d46_models", models)
    runtimes = []
    class Runtime:
        def __init__(self, _dev, **options):
            self.options, self.calls, self.closed = options, 0, False
            runtimes.append(self)
        def begin_iteration(self, _):
            self.calls += 1
        def end_iteration(self):
            return dict(cpu_double=True)
        def close(self):
            self.closed = True
    runtime_module = ModuleType("arachne_runtime_broker_r102")
    runtime_module.MultiBrokerRuntime = Runtime
    monkeypatch.setitem(sys.modules, "arachne_runtime_broker_r102", runtime_module)
    grads_module = ModuleType("rtx5090_n16_atc48_exec_ga_dags")
    grads_module._CpuGradAccumulator = lambda *_a, **_k: SimpleNamespace(
        reset=lambda: None, flush=lambda: None, close=lambda: None)
    monkeypatch.setitem(sys.modules, "rtx5090_n16_atc48_exec_ga_dags", grads_module)

    class Meter:
        def __init__(self, *_):
            pass
        @contextmanager
        def measure(self):
            self.origin = time.perf_counter()
            yield
            self.duration = time.perf_counter() - self.origin
        def sample(self):
            pass
        def summary(self, rows):
            for p in rows:
                p["start_ms"] = (p.pop("start_s") - self.origin) * 1000
                p["end_ms"] = (p.pop("end_s") - self.origin) * 1000
            return dict(time_s=self.duration, energy_j=self.duration * 500,
                        sm_mhz=1800., power_w=500., c4_frac=0.)
    monkeypatch.setattr(best.v2, "Offsets", Meter)
    monkeypatch.setattr(best.upstream, "_groups", lambda *_: {})
    class Deps(FakeDeps):
        def __init__(self, *_):
            super().__init__()
            self.latents, self.gather_ms = None, 0.
    monkeypatch.setattr(best.upstream, "_Dependencies", Deps)
    monkeypatch.setattr(best.upstream, "latent_tokens", lambda *_: Tensor())
    def dit(*_):
        for block in reversed(mod):
            for hook in block.hooks:
                hook()
    monkeypatch.setattr(best.upstream, "_dit", dit)
    original_phases = best.d.phases
    def phases(dag, rank, world, dvfs, estimates, switch_ms):
        # Simulate a completed long same-shape warmup, while retaining the
        # production phase policy and exact same tasks/work in every arm.
        estimates = {best.d.v4._phase_key(t): 1000. for t in dag.ordered}
        return original_phases(dag, rank, world, dvfs, estimates, switch_ms)
    monkeypatch.setattr(best.d, "phases", phases)
    event = lambda **_: SimpleNamespace(record=lambda: None, elapsed_time=lambda _: 1.)
    torch = SimpleNamespace(Generator=lambda **_: SimpleNamespace(manual_seed=lambda _: None),
        randn=lambda *_a, **_k: Tensor(), bfloat16=None, manual_seed=lambda _: None,
        cuda=SimpleNamespace(Event=event, synchronize=lambda *_: None,
                             current_stream=lambda *_: SimpleNamespace(synchronize=lambda: None)))
    def gather(rows, record, **_):
        for rank in range(world):
            rows[rank] = deepcopy(record)
            rows[rank]["rank"] = rank
            if rank:
                rows[rank].update(phases=[], transitions=[], attn_flops=0.)
    dist = SimpleNamespace(get_rank=lambda: 0, barrier=lambda **_: None, all_gather_object=gather)
    pairs = synthetic_pairs()
    for row, record in pairs:
        for arm in record["arms"].values():
            arm["tasks"][0]["args"]["target_sm_mhz"] = 1650
        row["attn_flops"] = best.d.v4._rank_flops(record["arms"]["cs"]["tasks"][0], *geometry)
        row["clips"] = [(1, 65)]
    cfg = best.BestConfig.profile("h100" if world == 8 else "5090")
    replay = best.ReplayBest(world, config=cfg, calibration=best.v2.profile(world, CELL), include_native=True)
    config = dict(stage=CELL, arms=dict(native=dict(space=dict(model="wan21_1_3b"))))
    logger_rows, writes = [], []
    logger = SimpleNamespace(set_context=lambda **_: None,
                             record=lambda **row: logger_rows.append(row))
    args = SimpleNamespace(world_size=world, save_on_cpu=False, switch_ms=15., park_w=None,
        device_family="h100" if world == 8 else "5090", transport=dict(lookahead=2))
    writer = best.BestClockWriter(writes.append, world)
    try:
        samples = best.execute_replay(args, replay, config, pairs, logger, torch, dist, None,
                                       None, None, writer, SimpleNamespace(index=0))
        assert len(logger_rows) == 240
        assert all(len(rows) == 50 for rows in samples.values())
        assert [runtime.calls for runtime in runtimes] == [60, 60, 60, 60]
        assert [runtime.options["max_inflight"] for runtime in runtimes] == [1, 2, 1, 1]
        assert all(runtime.closed for runtime in runtimes)
        assert best.paired_report(samples)["paired_summary"]["n_pairs"] == 50
        assert all(row["clock_accounting"]["clock_writes"] == 0
                   for arm in ("Native", "L1") for row in samples[arm])
        assert all(row["FLOP_r"] == 1 for rows in samples.values() for row in rows)
        assert all(not block.hooks for block in mod)
    finally:
        writer.close()


@pytest.fixture(scope="module", params=["h100", "5090"])
def blocks(request):
    if not campaign.base.TURNKEY.is_dir():
        pytest.skip("Sealed local H100/5090 plan bundles are not bundled in standalone public repo")
    return [block for block in campaign.base.matrix(request.param) if block.mode == "4arm"]


@pytest.mark.parametrize("index", range(9))
@pytest.mark.skipif(not campaign.base.TURNKEY.is_dir(),
                    reason="Sealed local H100/5090 plan bundles are not bundled in standalone public repo")
def test_all_eighteen_cells_isolated_tar_preflight_and_native_invariants(blocks, index):
    proof = campaign.check_block(blocks[index], include_native=True)
    assert proof["transport"]["max_inflight"] == proof["transport"]["lookahead"] == 2
    assert set(proof["counts"]) == {best.OPEN, best.BEST, "Native", "L1"}
    assert not any("r111" in name for name in sys.modules if name.startswith("arachne_best"))


def test_stable_imports_are_unpatched_and_no_gpu_or_ssh_in_preflight():
    assert best.upstream.worker.ClockWriter is not best.BestClockWriter
    assert best.upstream._replay is not best.execute_replay
    for path in (Path(best.__file__), Path(campaign.__file__)):
        tree = ast.parse(path.read_text())
        imported = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        imported.extend(alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names)
        assert not any("r111" in name or "r108" in name and "v2" not in name for name in imported)
    source = inspect_source(best.prepare) + inspect_source(best.build_package) + inspect_source(campaign.check_block)
    assert "nvmlInit" not in source and "ssh" not in source and "site.launch" not in source


def test_check_rejects_staging_outside_temporary_directory(monkeypatch):
    monkeypatch.setattr(best, "prepare", lambda _: (None, None, None, None, None, {}))
    destination = HERE / "must_not_be_created_r114"
    assert not destination.exists()
    with pytest.raises(ValueError, match="temporary directory"):
        best.main(["--plans", "unused", "--world-size", "8", "--device-family", "h100",
                   "--check", "--stage-dir", str(destination)])
    assert not destination.exists()


@pytest.mark.parametrize("family", ["h100", "5090"])
@pytest.mark.skipif(not campaign.base.TURNKEY.is_dir(),
                    reason="Sealed local H100/5090 plan bundles are not bundled in standalone public repo")
def test_staged_disable_flags_survive_isolated_worker(family):
    block = next(b for b in campaign.base.matrix(family) if b.mode == "4arm")
    proof = campaign.check_block(block, extra=["--no-" + name.replace("_", "-")
                                              for name in best.FLAG_NAMES])
    assert not any(proof["config"][name] for name in best.FLAG_NAMES)
    assert proof["transport"]["max_inflight"] == 1


def inspect_source(fn):
    import inspect
    return inspect.getsource(fn)

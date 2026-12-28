"""Offline policy and receipt regression checks."""
from pathlib import Path
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "atc49_flexsp_real")]
import arachne_best_r114 as old
import arachne_best_r119 as best
import eval_r119_vs_r114 as evaluator
flex = pytest.importorskip("flexsp_best_r119", reason="FlexSP companion module lives in FlexSP_Hetu_ClockStrider")
from test_arachne_best_r114 import CELL, task, sample, action


@pytest.mark.parametrize("family,lead,bounds,minimum,restore", [
    ("h100", 45, (20, 80), 500, 60), ("5090", 8, (6, 25), 250, 40)])
def test_profiles(family, lead, bounds, minimum, restore):
    cfg = best.BestConfig.profile(family)
    assert cfg.min_lock_phase_ms == minimum and cfg.restore_lead_ms == restore
    assert all(getattr(cfg, f) for f in best.FLAG_NAMES)
    off = best.BestConfig.profile(family, "open")
    assert not any(getattr(off, f) for f in best.FLAG_NAMES)
    assert best.PreUnlockController(family, off).schedule(1500, 0, [lead]) is None
    hook = best.PreUnlockController(family)
    assert hook.lead_ms == lead
    assert best.PreUnlockController(lead).lead_ms == lead
    assert hook.schedule(1500, 0, [lead * 2.5, lead - .1, lead]) == 2
    assert hook.schedule(1500, 0, [lead * 2.5]) == 0
    assert hook.schedule(1500, 0, [lead * 2.5 + .1]) is None
    assert hook.schedule(1500, 1200, [lead]) is None
    assert hook.observe(1000, 1) == bounds[1]
    assert hook.observe(0, 1) == bounds[0]
    fixed = best.PreUnlockController(family, best.BestConfig.profile(family, adaptive_pre_unlock=False))
    assert fixed.observe(999) == lead
    assert old.BestConfig.profile(family).pre_unlock_lead_ms == (20 if family == "h100" else 8)
    assert issubclass(best.BestClosedLoopL2, old.BestClosedLoopL2)


def sandwich(ms, room, kind="VAE", second=1350, **opts):
    mid = task(5, [0, 1], kind=kind)
    phases = {rank: [(task(17, [rank]), dict(target_mhz=mhz)),
                     (mid, dict(target_mhz=0, admitted=False, requested_mhz=0, phase_ms=ms,
                                consumer_handoff_slack_ms=room)),
                     (task(33, [rank]), dict(target_mhz=1650))]
              for rank, mhz in enumerate([1350, second])}
    out = best.bridge_boost_sandwiches(phases, old.v2.profile(8, CELL), **opts)
    assert not phases[0][1][1]["target_mhz"]
    return [p[1][1]["target_mhz"] for p in out.values()]


@pytest.mark.parametrize("kind", ["VAE", "DIT"])
@pytest.mark.parametrize("ms", [35., 49.])
def test_bridge(ms, kind):
    assert sandwich(ms, 100., kind) == [1350, 1350]
    assert sandwich(ms, 0., kind) == [0, 0]
    assert sandwich(ms, 100., kind, second=1500) == [0, 0]
    assert sandwich(50, 100., kind) == [0, 0]
    assert sandwich(ms, 100., kind, enabled=False) == [0, 0]
    assert sandwich(ms, 100., kind, config=best.BestConfig(extended_bridge=False)) == [0, 0]


def test_ramp_and_gate():
    assert best.effective_avg_mhz(2000, 1000, 5, 10) == 1750
    assert best.effective_avg_mhz(2000, 1000, 10, 10) == 1500
    assert best.effective_avg_mhz(2000, 1000, 20, 10) == 1250
    assert best.effective_avg_mhz(1000, 2000, 20, 0) == 2000
    cfg = best.BestConfig()
    assert not best.admit_lock(cfg, 499, 2000, 1000, lambda f: -1)
    assert best.admit_lock(cfg, 500, 2000, 1000, lambda f: f - 1020)
    assert not best.admit_lock(cfg, 500, 2000, 1000, lambda f: f - 1010)
    assert best.admit_lock(cfg, 10, 2000, 1000, lambda f: 1, inherited_hold=True)
    assert best.admit_lock(best.BestConfig(settle_gate=False), 10, 2000, 1000, lambda f: 1)


def test_positive_stretch_and_guards(monkeypatch):
    def forecast(*args):
        return dict(wall_stretch_ms=5., predicted_stretch_ms=75., net_j=-1., budget_ms=44105.)

    monkeypatch.setattr(old.BestClosedLoopL2, "_forecast", forecast)
    for enabled in (False, True):
        loop = best.BestClosedLoopL2(8, old.v2.profile(8, CELL),
                                    config=best.BestConfig(closed_loop_v4=enabled))
        for _ in range(2):
            row = sample(loop, finish=45100., wall=45110.)
        assert row["step_downs"] == int(enabled)
        assert action(row)["wall_stretch_ms"] == 5.
        assert sample(loop, finish=1000., wall=1010.)["step_downs"] == 0
    loop = best.BestClosedLoopL2(8, old.v2.profile(8, CELL))
    assert action(sample(loop, plan=1650, finish=900.))["reason"] == "critical"
    assert action(sample(loop, plan=1650))["reason"] == "cooldown"
    assert best.BestConfig().cooldown >= 3 and best.BestConfig().max_strikes >= 2


def test_closed_loop_disabled_and_energy_guard(monkeypatch):
    loop = best.BestClosedLoopL2(8, old.v2.profile(8, CELL), config=best.BestConfig.profile("h100", "open"))
    assert action(sample(loop))["reason"] == "disabled"
    loop = best.BestClosedLoopL2(8, old.v2.profile(8, CELL))
    monkeypatch.setattr(loop, "_forecast", lambda *_: dict(
        wall_stretch_ms=5., predicted_stretch_ms=90., net_j=0., budget_ms=1.))
    for _ in range(3):
        assert not sample(loop)["step_downs"]


def test_tail_gate():
    kw = dict(family="h100", now_ms=0., critical_done_ms=300., compute_done=True,
              publish_done=True, fences_done=True, idle_w=200., park_w=50., switch_pair_j=5.)
    assert best.plan_tail_park(**kw).restore_at_ms == 240
    assert best.plan_tail_park(**kw, config=best.BestConfig(tail_park=False)) is None
    assert best.plan_tail_park(**(kw | dict(fences_done=False))) is None
    assert best.plan_tail_park(**(kw | dict(critical_done_ms=299.))) is None


def test_flexsp_gate(monkeypatch):
    from types import SimpleNamespace
    hook = flex.FlexSPBestController(8, {})
    assert hook.schedule(1650, 0, [44., 45.]) == 1
    key = (1, 1650, 0)
    groups = [dict(sp=8, target_sm_mhz=1650, ranks=list(range(8)), seqs=[1024], phase_ms=499.)]
    assert hook.targets(groups, 10) == (0,) * 8
    hook.reset()
    groups[0]["phase_ms"] = 500.
    assert hook.targets(groups, 10) == (1650,) * 8
    hook.reset()
    hook.states[key] = SimpleNamespace(baseline_ms=499., work=1.)
    option = (1500, SimpleNamespace(power_w=500., energy_ratio=.8), 40, -2)
    monkeypatch.setattr(flex.R114, "step_down", lambda *_: option)
    assert hook.step_down(key, 1, 2) is None
    hook.states[key].baseline_ms = 500.
    assert hook.step_down(key, 1, 2)[0] == 1500
    option = (*option[:3], -.1)
    assert hook.step_down(key, 1, 2) is None


def test_admit_through_apply():
    loop = best.BestClosedLoopL2(8, old.v2.profile(8, CELL))
    assert not sample(loop, plan=1650, active=499.)["ranks"][0]["phases"][0]["target_mhz"]
    assert sample(loop, plan=1350, active=1500.)["ranks"][0]["phases"][0]["target_mhz"] == 1350


def test_eval_real_cells(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluator, "OUTPUT", tmp_path)
    evaluator.main()
    data = evaluator.json.loads((tmp_path / "r119_counterfactual_eval.json").read_bytes())
    assert len(data["cells"]) == 14 and data["paired_receipts"] == 28
    total = data["aggregates"]["all"]
    assert total["measured_M"]["short_gaps"] == 35
    assert total["measured_M"]["old_evals"] == 1647
    assert total["measured_M"]["old_step_downs"] == 0
    assert total["r119_C"]["tail_park_opportunities"] == 4613
    assert total["r119_C"]["tail_kj_iter"] > 0
    assert total["measured_M"]["gang_eligible"] < total["measured_M"]["short_gaps"]
    assert total["r119_C"]["bridged"] <= total["r119_C"]["remaining_gang_gaps"]
    assert total["measured_M"]["miss_dur"] == total["r119_C"]["miss_dur_gate"] > 0
    for c in data["cells"]:
        assert c["iterations"] == 50 and len(c["sha256"]) == 2
        for key in ("r114_C", "r119_C"):
            v = c[key]
            assert v["kj_iter"] == pytest.approx(c["measured_M"]["open"]["kj_iter"]
                + (v["compute_delta_j"] - v["tail_park_j_saved_C"])/50000)
            assert v["pre_unlock_hidden_ms"] <= c["measured_M"]["unlock_wait_ms"] + 1e-6
    assert data["aggregates"]["h100"]["measured_M"]["unlock_wait_ms"] == pytest.approx(5376.2, abs=.05)
    report = (tmp_path / "R119_OPTIMIZATION_EVAL_CN.md").read_text()
    assert "[C]" in report
    assert f'{total["r119_C"]["tail_kj_iter"]:.6f} kJ/轮' in report
    assert f'{total["measured_M"]["miss_dur"]} 个短阶段失配' in report

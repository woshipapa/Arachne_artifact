"""CPU-only R115 regression suite. Never selects a live backend or emits reports."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import bench_switch_ramp_r115 as bench
import eval_sp_elasticity_joint_l1l2_r115 as offline
import pytest
import unified_admission_r115 as a

HERE = Path(__file__).resolve().parent
CLOCK = bench.fixture()["clock"]


def test_band_cap_and_unlocked_anchor():
    # Static/dynamic split is arbitrary at u=1; only the sum 1485 W is given.
    p = dict(CLOCK, f_nom=1965, f_opp=2032, P_cap_w=1400, P_static_w=100, P_dyn_w=1385, theta=0.58)
    assert a.delivered_mhz(0, "UNLOCKED", 1, p) == 2032
    predicted = a.delivered_mhz(2032, "BAND", 1, p)
    assert predicted == pytest.approx(1898.9584937)
    assert abs(predicted - 1905) / 1905 < 0.004
    assert a.delivered_mhz(2032, "BAND", 0.1, p) == 1965
    assert a.delivered_mhz(1350, "BAND", 1, p) == 1350
    assert a.delivered_mhz(2032, "BAND", 1, dict(p, theta=0)) == 1965
    assert a.delivered_mhz(2032, "BAND", 1, dict(p, P_cap_w=1485)) == 1965


def test_floor_shape_bounds_and_power():
    p = dict(CLOCK, f_opp=lambda u: 1411.91 if u == 1 else 2100)
    assert a.delivered_mhz(1350, "FLOOR", 1, p) == 1411.91
    assert a.delivered_mhz(1500, "FLOOR", 1, p) == 1500
    assert a.delivered_mhz(1350, "FLOOR", 0.5, p) == 1980
    assert a.delivered_mhz(0, "UNLOCKED", 0.5, p) == 2100
    assert a.power_w(1980, 1, CLOCK) == 732
    assert a.power_w(1650, 0.5, CLOCK) == pytest.approx(92 + 640 * 0.5**0.85 * (1650 / 1980) ** 1.55)


@pytest.mark.parametrize(
    "f,mode,u",
    [
        (0, "BAND", 1),
        (1, "UNLOCKED", 1),
        (0, "BAD", 1),
        (2200, "FLOOR", 1),
        (1200, "BAND", 0),
        (1200, "BAND", 1.01),
        (float("nan"), "BAND", 1),
    ],
)
def test_reject_invalid_clock(f, mode, u):
    with pytest.raises(ValueError):
        a.delivered_mhz(f, mode, u, CLOCK)


def test_incremental_stretch():
    assert a.stretch_ratio(1980, 1926, 1650) == pytest.approx(1.19565217)
    assert a.stretch_ratio(2850, 2448, 2400) == 9.375
    with pytest.raises(ValueError):
        a.stretch_ratio(2850, 2400, 2400)


def test_switch_integral():
    exact = a.ramp_switch_energy_j(1980, 1650, 0.015, 1, CLOCK)
    assert exact < 0
    assert 8 * exact == pytest.approx(-9.61, abs=0.01)
    total = exact + 0.015 * a.power_w(1980, 1, CLOCK)
    assert total == pytest.approx(9.779, abs=0.0005)
    trap = a.trapezoid_switch_energy_j(1980, 1650, 0.015, 1, CLOCK) + 0.015 * 732
    assert trap > total and (trap / total - 1) < 0.003
    up = a.ramp_switch_energy_j(1650, 1980, 0.015, 1, CLOCK)
    assert up > 0 and up < abs(exact)
    assert up + 0.015 * a.power_w(1650, 1, CLOCK) == pytest.approx(total)


@pytest.mark.parametrize("kappa", [0.721, 1, 1.147, 1.55, 2.4])
def test_ramp_midpoint_quadrature(kappa):
    c = dict(CLOCK, kappa=kappa)
    numeric = sum(a.power_w(1200 + (i + 0.5) * 0.9, 0.75, c) for i in range(1000)) / 1000
    assert a.ramp_switch_energy_j(1200, 2100, 0.03, 0.75, c) == pytest.approx(
        0.03 * (numeric - a.power_w(1200, 0.75, c)), rel=1e-6
    )


def test_ramp_limits_and_safety():
    for x, y, t in [(1, 1, 0.01), (2, 1, 0)]:
        assert a.ramp_switch_energy_j(x, y, t, 1, CLOCK) == 0
    assert a.ramp_switch_energy_j(1980, 1980 + 1e-8, 0.015, 1, CLOCK) > 0
    with pytest.raises(ValueError):
        a.ramp_switch_energy_j(1980, 0, 0.01, 1, CLOCK)
    assert not a.retain_conservative(20, -10)
    assert a.retain_conservative(20.0001, -10)
    assert not a.retain_conservative(-30, 10)


def test_elasticity():
    assert a.sigma_op_sp(0.2, 0.8, 0.25) == pytest.approx(0.35)
    assert a.sigma_op_sp(0.2, 0.8, 0) == 0.2
    assert a.sigma_op_sp(0.2, 0.8, 1) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        a.sigma_op_sp(0.2, 0.8, -0.1)
    assert a.loso_gate(6, 8)
    assert not a.loso_gate(6.01, 10)
    assert not a.loso_gate(5, 6.999)
    with pytest.raises(ValueError):
        a.loso_gate(float("nan"), 10)


def test_loso_held_width_and_constant():
    anchors = [(sp, 1 / sp, x, x * (0.1 + 0.8 / sp)) for sp in (1, 2, 4) for x in (0.25, 0.45)]
    fit = a.fit_loso(anchors)
    assert fit["gate"] == "ACCEPT" and fit["loso_mae_pp"] < 1e-9
    assert fit["sigma_comm"] == pytest.approx(0.1)
    assert fit["sigma_compute"] == pytest.approx(0.9)
    assert a.fit_loso(anchors[:4])["gate"] == "FALLBACK_CONST"
    const = a.fit_loso((sp, s, x, 0.4 * x) for sp, s, x, y in anchors)
    assert const["gate"] == "FALLBACK_CONST" and const["sigma_bar"] == pytest.approx(0.4)
    assert (
        a.fit_loso([(1, 1, 0.2, 0.1), (2, 1, 0.2, 0.1), (3, 0.5, 0.2, 0.1)])["gate"] == "FALLBACK_CONST"
    )
    assert a.fit_loso([])["sigma_bar"] is None


def task(**overrides):
    base = dict(
        phase_key=["DIT", 1, 57, 720, 1280, 2],
        gang=[1, 0],
        rung=0,
        boost_durations={"x": 1},
        wall=1,
        path_slack={"x": 0.10},
        predicted_s=0.65,
        exposed_s=0.01,
        delta_path_s=0,
        delta_group_j=-1,
        next_rung=1650,
        probe_rung=1650,
        critical_ranks=[0],
        pre_unlock=True,
        lock_service_ms=15,
        pre_unlock_lead_ms=20,
    )
    return dict(base, **overrides)


DAG = {"x": []}


def test_cross_dag_reuse_and_critical_path():
    c = a.ShapeClassController([0.01])
    assert c.observe(DAG, task())["streak"] == 1
    other = {"a": [], "b": [], "c": ["a", "b"]}
    durations = {"a": 1, "b": 2, "c": 3}
    assert a.predicted_boost_wall(other, durations) == 5
    x = c.observe(other, task(boost_durations=durations, wall=5, gang=[0, 1]))
    assert x["residual"] == 1 and not x["overshoot"] and x["streak"] == 2
    assert len(c.state) == 1
    assert c.targets(DAG, {"x": task()}) == {"x": 1650}
    assert c.targets(DAG, {"x": task()}) == {"x": 0}
    assert a.validate_feedback_summary(c.report()) == "PASS"


def test_strikes_survive_rung_and_backoff():
    c = a.ShapeClassController([0.08], q=0.5)
    c.observe(DAG, task())
    for _ in range(5):
        c.observe(DAG, task(observed_stretch=0.01, predicted_stretch=0.01))
    pool = c.keys(task())[2]
    assert c.reserve(pool, 1, 0.021) == 0.021
    assert c.observe(DAG, task(rung=1650, wall=1.02))["overshoot"]
    assert c.observe(DAG, task(rung=1500, wall=1.02))["mode"] == "BACKOFF"
    assert c.reserve(pool, 1, 0.01) == 0.08
    assert c.targets(DAG, {"x": task(rung=1650)})["x"] == 0
    assert c.observe(DAG, task(rung=1650))["cooldown"] == 3
    for i in (2, 1, 0):
        assert c.observe(DAG, task())["cooldown"] == i
    assert c.targets(DAG, {"x": task()})["x"] == 1650
    assert c.observe(DAG, task(rung=1650, severe_wait=True))["mode"] == "PERMANENT_BOOST"
    for _ in range(4):
        assert c.observe(DAG, task())["mode"] == "PERMANENT_BOOST"
    assert c.observe(DAG, task(gang=[2, 3]))["mode"] == "NORMAL"


def test_probe_recovery_and_step_limit():
    c = a.ShapeClassController([0.01])
    for _ in range(2):
        c.observe(DAG, task(severe_wait=True))
    for _ in range(3):
        c.observe(DAG, task())
    assert c.observe(DAG, task(rung=1650))["mode"] == "NORMAL"
    for rung, lower, result in [(1650, 1500, 1500), (1500, 1350, 1350), (1350, 1200, 1350)]:
        t = task(rung=rung, next_rung=lower)
        for _ in range(2):
            c.observe(DAG, t)
        assert c.targets(DAG, {"x": t})["x"] == result


def test_path_slack_and_quantile():
    assert not a.critical("x", {"x": 0.01}, False, [0], [0])
    assert a.critical("x", {"x": 0.01}, True, [0], [0])
    assert a.critical("x", {"x": 0})
    assert a.critical("x", {"x": -0.1})
    c = a.ShapeClassController([0.01, -0.02, 0.09], q=0.5)
    assert c.reserve(("DIT", 2, 0), 0.5, 0.008) == 0.01
    assert c.reserve(("DIT", 2, 0), 0.5, 0.034) == 0.034
    assert a.ShapeClassController().targets(DAG, {"x": task()}) == {"x": 0}


@pytest.mark.parametrize(
    "changes",
    [
        dict(path_slack={"x": 0}),
        dict(terminal=True),
        dict(exposed_s=0.11),
        dict(delta_group_j=0),
        dict(delta_path_s=0.001),
        dict(predicted_s=0.320, lock_service_ms=119, pre_unlock_lead_ms=53),
    ],
)
def test_veto(changes):
    c = a.ShapeClassController([0.01])
    for _ in range(2):
        c.observe(DAG, task())
    assert c.targets(DAG, {"x": task(**changes)})["x"] == 0
    assert a.validate_feedback_summary(c.report()) == "PASS"


def test_pre_unlock():
    assert not a.pre_unlock(320, 119, 53)
    assert a.pre_unlock(650, 15, 20)
    assert a.pre_unlock(77, 15, 20)
    with pytest.raises(ValueError):
        a.pre_unlock(320, -1, 4)


def test_bridge_and_tail():
    assert a.inherited_hold(1650, 0, 1650, 0.012, 0.01, 0.005, 0)
    assert not a.inherited_hold(1650, 0, 1650, 0.015, 0.01, 0.005, 0)
    assert not a.inherited_hold(1650, 0, 1500, 0.01, 0.01, 0.005, 0)
    assert not a.inherited_hold(1650, 0, 1650, 0.01, 0.01, 0.005, 0.001)
    assert not a.inherited_hold(1650, 1500, 1650, 0.01, 0.01, 0.005, 0)
    assert a.tail_park(True, 0.1, 0.02, 0.01, -2, 1)
    assert not a.tail_park(True, 0.06, 0.02, 0.01, -2, 1)
    assert not a.tail_park(False, 0.1, 0.02, 0.01, -2, 1)
    assert not a.tail_park(True, 0.1, 0.02, 0.01, -1, 1)
    c = a.ShapeClassController([0.01])
    gang = {"a": [], "b": ["a"], "c": ["b"], "d": ["c"]}
    locked = task(rung=1650, next_rung=None, path_slack={k: 0.03 for k in gang})
    mid = task(
        predicted_s=0.002,
        path_slack={"b": 0},
        pre_unlock=False,
        phase_key=["VAE", 1, 57, 720, 1280, 2],
        bridge=dict(exposed_s=0.01, settle_s=0.01, delta_path_s=0),
    )
    end = task(
        path_slack={"d": 0},
        park_rung=1350,
        tail=dict(completed=True, delta_s=0.3, settle_s=0.01, exposed_s=0.01, park_j=-3, restore_j=1),
    )
    assert c.targets(gang, dict(a=locked, b=mid, c=locked, d=end)) == dict(
        a=1650, b=1650, c=1650, d=1350
    )


def phase():
    return dict(
        phase="dit",
        phase_key=["DIT", 1, 57, 720, 1280, 2],
        gang=[0, 1],
        requested_mhz=1350,
        ack_mhz=1350,
        mode="FLOOR",
        delivered_mhz=dict(mean=1411.91, p05=1350, p95=1500, n_samples=10),
        inherited_hold=dict(applied=False),
        tail_park=dict(applied=False),
        throttle_mask=dict(raw="0x4", sw_power_cap=True, hw_slowdown=False, sw_thermal=False),
        cap_fraction=0.3,
        active_ms=100,
        cw_wait_ms=8,
        phase_ms=108,
        admitted=True,
        admit_reason="admitted",
    )


@pytest.mark.parametrize("missing", ["mode", "delivered_mhz", "phase_key", "ack_mhz", "inherited_hold"])
def test_telemetry(missing):
    p = phase()
    assert a.validate_phase_telemetry(p)
    del p[missing]
    with pytest.raises(ValueError):
        a.validate_phase_telemetry(p)


def test_bad_phase():
    with pytest.raises(ValueError):
        a.validate_phase_telemetry(
            dict(phase(), mode="UNLOCKED", requested_mhz=0, inherited_hold=dict(applied=True))
        )
    with pytest.raises(ValueError):
        a.validate_phase_telemetry(dict(phase(), delivered_mhz=dict(mean=1350)))


def test_feedback():
    d = dict(targets_changed=False, active_locks=0, clock_writes=2)
    with pytest.raises(ValueError):
        a.validate_feedback_summary(d)
    d.update(zero_action_declared=True)
    with pytest.raises(ValueError):
        a.validate_feedback_summary(d)
    d.update(zero_action_cause="reserve", hold_reason_histogram=dict(reserve=5, energy=1))
    assert a.validate_feedback_summary(d) == "INVALID_L2_ARM"
    with pytest.raises(ValueError):
        a.validate_feedback_summary(dict(d, zero_action_cause="energy"))
    with pytest.raises(ValueError):
        a.validate_feedback_summary(dict(d, applied_step_downs=1, applied_vetoes=0))


def test_per_iter():
    ref = dict(mean_T_s=2, mean_E_kj=5, reference="Base")
    candidate = dict(n_iters=50, warmups_excluded=10, flop_r=1, mean_T_s=1, mean_E_kj=4)
    d = a.saved_per_iter(candidate, ref, dict(mean_T_s=0.75, mean_E_kj=6))
    assert d["vs"]["time_saved_pct"] == 50 and d["vs"]["energy_saved_pct"] == 20
    assert d["ablation_vs_L1"]["time_saved_s_per_iter"] == -0.25
    with pytest.raises(ValueError):
        a.validate_per_iter(dict(d, vs=dict(d["vs"], time_saved_pct=-50)))
    del d["ablation_vs_L1"]
    with pytest.raises(ValueError):
        a.validate_per_iter(d)


def cli(name, *options):
    raw = subprocess.check_output([sys.executable, "-B", str(HERE / (name + "_r115.py")), *options])
    return json.loads(raw)


@pytest.mark.parametrize("n,duration", [(8, 310), (16, 355)])
def test_schedule(n, duration):
    plan = cli("bench_switch_ramp", "--dry-run", "--world-size", str(n))
    assert plan["phase_seconds"] == duration and plan["schema_ok"]
    assert plan["estimated_minutes"] == pytest.approx(duration / 60)
    rows = plan["schedule"]
    for k in (1, 2, 4, 8, 16):
        counts = Counter(r["dir"] for r in rows if r["k"] == k and r["phase_s"] == 1.5)
        assert counts == (Counter(down=10, unlock=10, sham=10) if k <= n else Counter())
    for t in (0.5, 6):
        assert sum(r["k"] == n and r["phase_s"] == t for r in rows) == 20


def test_simulation_and_validator():
    result = cli("bench_switch_ramp", "--simulate")
    assert a.validate_calibration(result)
    assert result["nvml_driver"] == "SIMULATION"
    assert len(result["switch_table"]) == 8 and len(result["theta_spot_checks"]) == 4
    for r in result["switch_table"]:
        assert r["group_J"] == pytest.approx(r["window_J"] - r["sham_J"])
        assert (r["group_J"] < 0) == (r["dir"] == "down")
    result["switch_safety"]["conservative_retained"] = True
    with pytest.raises(ValueError):
        a.validate_calibration(result)
    with pytest.raises(ValueError):
        a.validate_calibration(dict(result, schema="v0"))


def test_settle_and_safety():
    assert bench.settled([(0.01, 1650), (0.03, 1580), (0.05, 1665), (0.07, 1636)], 1650) == 0.07
    with pytest.raises(ValueError):
        bench.settled([(0.01, 1650), (0.029, 1650)], 1650)
    cfg = dict(bench.fixture(), world_size=8, nvml_driver="SIMULATION")
    rows = list(bench.simulate(bench.schedule(8), cfg))
    for r in rows:
        if r["k"] == 2 and r["dir"] == "unlock":
            r["window_J"] += 100
    result = bench.summarize(rows, cfg)
    assert result["switch_safety"]["conservative_retained"]
    assert a.validate_calibration(result)


def test_four_way():
    b0, l0, b1, l1 = (1, 8), (1, 6), (1.2, 9), (1, 5)
    assert offline.four_way(b0, l0, b1, l1)["numeric_pass"]
    assert not offline.four_way(b0, l0, b1, l1, False)["numeric_pass"]
    assert not offline.four_way(b0, l0, (0.9, 9), l1)["i"]
    assert not offline.four_way(b0, l0, b1, (1, 6))["ii"]
    assert not offline.four_way(b0, l0, b1, (1.1, 5))["iii"]


@pytest.mark.skipif(not (offline.NOTES / offline.SPEC).is_file(),
                    reason="Historical reports and profiles are not bundled")
def test_offline_smoke():
    data = cli("eval_sp_elasticity_joint_l1l2")
    assert data["stretch_C"]["16x5090"]["ratio"] == 9.375
    assert len(data["guard_C"]) == 18
    assert data["historical_summary"]["n"] == len(data["historical_arms_M"])
    assert data["verified_joint_selection"] is None
    assert data["profile_summary"]["n"] > 0
    assert any(v["n"] for v in data["fits_C"].values())
    report = offline.markdown(data)
    for name in data["historical_summary"]["fail_i"]:
        assert name in report
    for name, fit in data["fits_C"].items():
        assert name in report and fit["gate"] == "FALLBACK_CONST"


def test_directional_sham_and_incomplete_data():
    cfg = dict(bench.fixture(), world_size=16, nvml_driver="SIMULATION")
    records = list(bench.simulate(bench.schedule(16), cfg))
    table = bench.summarize(records, cfg)
    assert len(table["switch_table"]) == 10
    assert all(row["n_sham"] == 5 for row in table["switch_table"])
    assert all(
        row["E_ramp_J"] > abs(row["ramp_integral_J"]) for row in table["switch_safety"]["checks"]
    )
    with pytest.raises(ValueError):
        bench.summarize(records[:-1], cfg)
    table["switch_table"][0]["group_J"] += 1
    with pytest.raises(ValueError):
        a.validate_calibration(table)


def test_group_energy_gate_and_no_rank_propagation():
    c = a.ShapeClassController([0.01])
    t = task(conservative_retained=True, conservative_delta_group_j=1)
    for _ in range(2):
        c.observe(DAG, t)
    assert c.targets(DAG, {"x": t}) == {"x": 0}
    assert c.targets(DAG, {"x": task()}) == {"x": 1650}
    assert c.targets(DAG, {"x": task(rung=1650, delta_path_s=0.01)}) == {"x": 0}


def test_strict_telemetry_and_counts():
    for changes in (
        dict(gang=[0, 0]),
        dict(cap_fraction=float("nan")),
        dict(mode="UNLOCKED"),
        dict(requested_mhz=-1),
        dict(phase_key=None),
    ):
        with pytest.raises(ValueError):
            a.validate_phase_telemetry(dict(phase(), **changes))
    for changes in (
        dict(targets_changed=1),
        dict(targets_changed=True, active_locks=-1),
        dict(targets_changed=True, zero_action_declared=True),
    ):
        with pytest.raises(ValueError):
            a.validate_feedback_summary(dict(dict(active_locks=7), **changes))


def test_isolated_cold_start_and_good_boundary():
    cold = a.ShapeClassController()
    assert a.validate_feedback_summary(cold.report()) == "PASS"
    assert cold.targets(DAG, {"x": task()}) == {"x": 0}
    assert a.pre_unlock(154, 50, 20)
    assert not a.pre_unlock(153.999, 50, 20)
    assert a.predicted_boost_wall({"a": [], "b": ["a"]}, {"a": 0.5, "b": 1}) == 1.5


def test_controller_rejects_unordered_bridge():
    c = a.ShapeClassController([0.01])
    outer = task(rung=1500, next_rung=None, path_slack=dict(a=1, c=1))
    mid = task(
        pre_unlock=False,
        predicted_s=0.001,
        path_slack=dict(b=0.01),
        bridge=dict(exposed_s=0.02, settle_s=0.01, delta_path_s=0),
    )
    assert c.targets({"a": [], "b": [], "c": []}, dict(a=outer, b=mid, c=outer))["b"] == 0


def test_forecast_sign_and_missing_reference():
    candidate = dict(n_iters=50, warmups_excluded=10, flop_r=1, mean_T_s=3, mean_E_kj=4)
    ref = dict(mean_T_s=2, mean_E_kj=5, reference="Base")
    data = a.saved_per_iter(candidate, ref, ref)
    assert data["vs"]["time_saved_s_per_iter"] == -1
    with pytest.raises(ValueError):
        a.validate_per_iter(data, ref, dict(mean_T_s=4, mean_E_kj=5))


def test_telemetry_only_has_no_device_imports():
    code = 'import sys; import bench_switch_ramp_r115; assert not set(sys.modules).intersection({"torch","pynvml","cupy","cuda"})'
    subprocess.run([sys.executable, "-B", "-c", code], cwd=HERE, check=True)

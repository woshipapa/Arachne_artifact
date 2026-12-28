"""CPU tests for R103 fitting, selection, receipt and replay invariants."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_arachne_optimal_v3_r103 as b  # noqa: E402


def task(idx=0, ranks=(0,), op="DIT", frames=65):
    return dict(
        name=f"1_{frames}_656_352_r{idx}_{op}_g{idx}",
        gpus=list(ranks),
        dependencies=[],
        args=dict(task_type=op, sp=len(ranks), target_sm_mhz=0),
    )


@pytest.mark.parametrize("cell", b.cells())
def test_contract(cell):
    w, m, r = cell
    stage = b.stage_for(cell)
    baseline, train = b.anchors(stage, r)
    design = b.a.anchor_design(stage, r)
    assert set(baseline) == set(design["baseline"])
    assert set(train) == set(design["cs"])
    assert all(k[-1] == b.r37.GRIDS[w][0] for k in baseline)
    assert not set(design["held_frames"]) & {k[6] for k in [*baseline, *train]}
    assert all(b.r9.MODELS[m][1] % s == 0 for s in stage["sps"])
    if m == b.r76.COG:
        assert stage["sps"] == [1, 2, 3, 6]
    if m == b.r76.HY and w == 16:
        assert stage["sps"] == [4, 6, 8]
    p = b.Physics(train, w)
    prior = b.r100.Physics(train, w)
    for k in train:
        if k[4] == "DIT":
            assert p.predict(k) == prior.predict(k)
    loo = b.leave_one_out(p)
    for (op, phase), stats in loo.items():
        assert stats["reserve"] >= 0
        assert {x["key"] for x in stats["folds"]} == {
            k for k in train if k[4] == op and k[-1] == b.r37.GRIDS[w][0]
        }


def test_decoder_is_allowlisted(monkeypatch):
    stage = b.stage_for((8, b.r76.COG, "720p"))
    d = b.a.anchor_design(stage, "720p")
    allowed = set(d["cs"] + d["baseline"])
    real = b.g.measurement
    seen = set()

    def checked(row):
        k = b.r76.key(row)
        assert k in allowed
        seen.add(k)
        return real(row)

    monkeypatch.setattr(b.g, "measurement", checked)
    b.anchors(stage, "720p")
    assert seen == allowed


def test_no_held_or_locked_contamination(monkeypatch):
    stage = b.stage_for((8, b.r76.WAN, "360p"))
    d = b.a.anchor_design(stage, "360p")
    monkeypatch.setattr(b.a, "anchor_design", lambda *args: d)
    d["held_frames"].append(d["cs_frames"][0])
    with pytest.raises(ValueError, match="held frame"):
        b.anchors(stage, "360p")
    with pytest.raises(ValueError, match="locked Native"):
        b.native_prices({("bad", 1350): None}, 8)


def test_encoder_local_rounding_and_clock():
    _, train = b.anchors(b.stage_for((8, b.r76.COG, "1080p")), "1080p")
    p = b.Physics(train, 8)
    key = next(k for k in train if k[4] == "VAE" and k[-1] == 1650)
    high = key[:-1] + (1980,)
    assert p.predict(key)["ms"] > p.predict(high)["ms"]
    assert p.predict(key)["energy_j"] == pytest.approx(
        b.g.totals(train[key]["steady"])["energy_j"]
    )
    k = lambda f, s: (*key[:6], f, s, 1980)  # noqa: E731
    assert b.vae_work(k(5, 1)) == b.vae_work(k(13, 2))
    assert b.vae_work(k(9, 1)) - b.vae_work(k(5, 1)) != b.vae_work(
        k(5, 1)
    ) - b.vae_work(k(1, 1))
    assert b.vae_work(k(57, 3)) == b.vae_work(k(33, 2))
    assert p.predict(k(57, 3))["energy_j"] / 3 == pytest.approx(
        p.predict(k(33, 2))["energy_j"] / 2
    )


def test_purity_and_rank_membership():
    m = b.r76.COG
    assert b.pure_sps(m, 8, [1, 2, 3, 5, 6, 8, 16, False]) == [1, 2, 3, 6]
    with pytest.raises(ValueError):
        b.validate_tasks([task()], m, 8, [1, 2, 3, 5, 6])
    for ranks in (range(5), [0, 0], [8], [0, 1, 2, 3]):
        with pytest.raises(ValueError):
            b.validate_tasks([task(ranks=ranks)], m, 8, [1, 2, 3, 6])


def synthetic(monkeypatch, wall, relative=0.0, warm=None):
    tasks = [task(0, (0,)), task(1, (1,))]

    def fake_cost(t, physics, target, first):
        if t["gpus"] == [0]:
            return wall, 500.0
        return (240.0, 40.0) if target else (200.0, 100.0)

    monkeypatch.setattr(b, "cost", fake_cost)
    p = SimpleNamespace(world=8, idle=lambda: {0: 60.0})
    return b.Graph(tasks, p, {("DIT", "steady"): dict(reserve=relative)}, warm)


def test_switch_at_both_boundaries(monkeypatch):
    graph = synthetic(monkeypatch, 269.0)
    assert any(graph.choose(0, False))
    assert not any(graph.choose(15, False))
    assert graph.score((0, 1650))["T_ms"] == 270.0
    assert graph.score((0, 1650))["active_j"] == pytest.approx(561.0)


def test_uncertainty_and_warmup(monkeypatch):
    graph = synthetic(monkeypatch, 280.0, 0.05)
    assert any(graph.choose(15, False))
    assert not any(graph.choose())
    assert not any(synthetic(monkeypatch, 400.0, warm=set()).choose())
    assert any(synthetic(monkeypatch, 400.0, 0.05).choose())
    with pytest.raises(ValueError):
        b.safe_cost(200.0, 240.0, float("nan"), 15.0)


def test_interacting_locks_rechecked(monkeypatch):
    graph = synthetic(monkeypatch, 500.0)
    graph.tasks.append(task(2, (1,)))
    graph.parents.append((1,))
    graph.errors.append(0.0)
    graph.table.append(graph.table[1])
    graph.eligible.append(True)
    graph.zero = (0, 0, 0)
    graph.base = graph.score(graph.zero)
    assert graph.slacks([500, 200, 200]) == [0, 100, 100]
    assert sum(bool(f) for f in graph.choose()) == 1
    assert graph.score(graph.choose())["T_ms"] == 500


def test_closed_loop_peer_veto_and_no_minting():
    t = task(0, (0, 1))
    dag = b.a.d.v4._Dag([t], 8)
    policy = b.SlackGuard(8, 0.05)

    def sample(rank, end):
        return dict(
            rank=rank,
            time_s=0.5,
            phases=[
                dict(
                    phase=t["name"],
                    admitted=True,
                    start_ms=0.0,
                    end_ms=end,
                    active_ms=end,
                    cw_wait_ms=0.0,
                    target_mhz=1350,
                )
            ],
        )

    policy.observe(dag, dict(ranks=[sample(0, 200.0), sample(1, 495.0)]))
    for rank in [0, 1]:
        phase = dict(admitted=True, target_mhz=1350)
        policy.apply(dag, rank, [(t, phase)])
        assert phase["target_mhz"] == 0
    other = task(1, (2, 3))
    phase = dict(admitted=True, target_mhz=0)
    policy.apply(dag, 2, [(other, phase)])
    assert phase["target_mhz"] == 0


def test_private_replay():
    orig = b.a.d.phases
    replay = b.guarded_replay(8, 0.05)
    assert b.a.d.phases is orig and replay.api.phases is not orig
    assert replay.api.ARMS == ("CS_L1L2_ClosedLoop",)


def test_stale_receipt_rejected():
    arm = dict(iterations=[dict(iter=i) for i in range(10, 60)], iter_FLOP_r=[1] * 50)
    arm["iterations"][-1]["iter"] = 10
    with pytest.raises(ValueError, match="coverage"):
        b.arm_metrics(arm)


def test_l2_overlay_never_changes_native_targets(monkeypatch):
    graph = synthetic(monkeypatch, 400.0)
    native = deepcopy(graph.tasks)
    graph.overlay(native, graph.choose(), "l2_sm_mhz")
    assert any(t["args"]["l2_sm_mhz"] for t in native)
    assert all(not t["args"]["target_sm_mhz"] for t in native)
    assert b.r9.placement_hash(native) == b.r9.placement_hash(graph.tasks)


def test_no_false_savings_from_switch_idle(monkeypatch):
    graph = synthetic(monkeypatch, 400.0)
    for f in graph.table[1]:
        if f:
            graph.table[1][f] = (201.0, 99.0)
    assert graph.choose() == graph.zero


def test_bad_ack_rejected():
    t = task()
    peer = dict(phase=t["name"], active_ms=200.0, target_mhz=1650, ack_mhz=0)
    with pytest.raises(ValueError, match="unacknowledged"):
        b.phases(dict(ranks=[dict(rank=0, phases=[peer])]), t)


def test_no_extrapolated_missing_receipt(tmp_path, monkeypatch):
    monkeypatch.setattr(b, "SOURCE", tmp_path)
    assert b.hardware(b.cells()[0], {}) is None


def test_pilot_missing_row_stays_missing():
    key = (b.r76.COG, "1080p", 1072, 1936, "DIT", 1, 999, 3, 0)
    rows, missing = b.rows_for(16, {key}, optional=True)
    assert not rows and missing[0][0] == key
    with pytest.raises(ValueError, match="missing anchors"):
        b.rows_for(16, {key})


def test_real_loader_and_tamper():
    paths = sorted((b.ROOT / "per_cell_s2").glob("*.json"))
    if not paths:
        pytest.skip("no sealed R103 bundles in this checkout")
    seal = b.read_seal(b.ROOT)
    assert len(paths) == 15 and len(seal["cells"]) == 18
    path = paths[0]
    cell = next(c for c in b.cells() if b.name(c) == path.stem)
    raw = deepcopy(b.a.core.read(path))
    raw["receipts"]["plans"][0]["arms"]["native"]["tasks"][0]["args"][
        "target_sm_mhz"
    ] = 1650
    with pytest.raises(ValueError):
        b.check_bundle(raw, cell)

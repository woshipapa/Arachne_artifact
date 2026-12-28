"""Pilot split integrity, exact historical reproduction, and offline scheduling invariants."""

import sys
from pathlib import Path
from collections import Counter

import pytest
import os
from pathlib import Path as _P
if not (_P(__file__).resolve().parent.parent / "side_a_r101_r105/papers/atc_clockstrider/data/arachne_d46_hunyuan_aligned_r37/manifest.json").is_file():
    pytest.skip("Unbundled local R37/R103 manifest and receipts are not included in standalone public repo", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_r120 as replay
from cost_model_r120 import training, old, VAERegimeModelR120, DiTNetworkModelR120
from network_aware_5090_r120 import (
    cross_node,
    fit_link,
    network_aware_score,
    network_aware_clock,
    read_receipt,
    graph,
    timeline,
    clock_replay,
    placement,
    analyze,
)


@pytest.fixture(scope="module")
def scored():
    return replay.accuracy()


@pytest.mark.parametrize("cell", old.cells())
def test_same_cs_and_budget(cell):
    boost, sparse = training(cell)
    stage = old.stage_for(cell, False)
    design = old.a.anchor_design(stage, cell[-1])
    assert sparse == old.anchors(stage, cell[-1])[1]
    assert not set(design["held_frames"]).intersection(k[6] for k in sparse)
    assert Counter(k[4] for k in boost) == {
        "VAE": len(stage["sps"]) + 2,
        "DIT": len(stage["sps"]) + 2,
    }
    with pytest.raises(ValueError):
        VAERegimeModelR120(sparse)
    with pytest.raises(ValueError):
        DiTNetworkModelR120(sparse, cell[0])


def test_heldout_and_original_predictions(scored):
    acc, sparse, _ = scored
    assert len(acc["cells"]) == 18
    assert Counter(k["key"][4] for k in acc["knots"]) == {"DIT": 23, "VAE": 24}
    for name, rows in acc["cells"].items():
        stage = old.stage_for(replay.CELLS[name], False)
        design = old.a.anchor_design(stage, replay.CELLS[name][2])
        original = old.Physics(sparse[name], replay.CELLS[name][0])
        for row in acc["knots"]:
            if row["cell"] != name:
                continue
            key = tuple(row["key"])
            assert key[6] in design["held_frames"] and key[7] == design["primary_sp"]
            assert key not in sparse[name]
            ref = original.predict(key)
            for metric in replay.METRICS:
                assert row["R103"][metric] == pytest.approx(ref[metric], rel=1e-10)
                assert row["R120"][metric] > 0
    for op, baseline in (("VAE", (3.828, 4.262)), ("DIT", (1.572, 1.609))):
        totals = acc["aggregate"][op]["both"]
        for q, target in zip(replay.METRICS, baseline):
            assert round(totals[q]["R103"], 3) == target
        assert totals["ms"]["delta_pp"] < 0


def test_singleton_monotone_and_folds():
    cell = (16, "hunyuan_60l", "720p")
    boost, _ = training(cell)
    vae = VAERegimeModelR120(boost)
    (k,) = [a for a in boost if a[4] == "VAE" and a[5] == 1]
    for q, audit in zip(replay.METRICS, vae.audit):
        assert len(audit["loo_pooled_vs_batch_pct"]) == sum(
            a[4] == "VAE" for a in boost
        )
        vals = [vae.predict(k[:6] + (f,) + k[7:])[q] for f in range(1, 300, 4)]
        assert sorted(vals) == vals and min(vals) > 0
    assert vae.predict(k[:5] + (3,) + k[6:])["ms"] > 0


def test_loo_refits_without_center():
    boost, _ = training((16, "wan21_1_3b", "360p"))
    a = DiTNetworkModelR120(boost, 16)
    (k,) = [k for k in a.rows if k[7] == 4 and k[6] == 65]
    fold = {j: v for j, v in a.rows.items() if j != k}
    pred = a.global_pair(k, a.fit(fold))
    left, _, right = a.lines[4][0]
    assert a.audit[4]["loo_pooled_vs_local_pct"][0][0] == pytest.approx(
        (
            100 * abs(pred[0] / a.rows[k][0] - 1),
            100 * abs(a.secant(k, left, right)[0] / a.rows[k][0] - 1),
        )
    )
    assert a.audit[4]["use_secant"] == [True, False]


def test_identifiability_and_boundaries():
    assert not cross_node([0, 7]) and not cross_node([8, 15])
    assert cross_node([7, 8]) and cross_node(list(range(9)))
    with pytest.raises(ValueError):
        cross_node([1, 1])
    params = fit_link([(False, 0, 0), (True, 10, 4), (True, 20, 6)])
    assert params["alpha_intra_ms"] is None and params["beta_intra"] is None
    assert params["alpha_cross_ms"] == pytest.approx(2)
    assert params["beta_cross"] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        network_aware_score([dict(ranks=[0, 1], bytes=1)], params)


def test_concurrency_and_placement():
    params = fit_link([(False, 10, 2), (False, 20, 3), (True, 10, 4), (True, 20, 6)])
    gang = dict(ranks=[0, 8], bytes=10, comp_ms=10, start_ms=0, gang_w=200)
    peer = dict(gang, ranks=[1, 9], bytes=20)
    score = network_aware_score
    assert score([gang, peer], params)["max_concurrent_cross_node_bytes"] == 30
    assert score([gang, dict(peer, start_ms=14)], params)["contention_ms"] == 0
    assert score([gang, peer], params)["contention_ms"] == pytest.approx(2)
    assert (
        score([dict(gang, ranks=[0, 1])], params)["score_ms"]
        < score([gang], params)["score_ms"]
    )
    p = dict(gang, sp=2, cross_node=True, compute=10, watts=100)
    base, best = placement([("q", set())], {"q": p}, params)
    assert best["wall_ms"] < base["wall_ms"]
    assert sorted(best["permutation"]) == list(range(16))


def test_clock_slack_and_serial_tasks():
    phase = dict(
        ms=1000,
        switch_ms=15,
        admitted=True,
        peak=2850,
        idle_w=50,
        watts=450,
        board_w=575,
        gamma=2,
        sp=4,
        op="DIT",
        sigma=0.5,
    )
    assert network_aware_clock(phase, 0.5, 410, [1650])["mhz"] == 1650
    assert network_aware_clock(phase, 1.0, 410, [1650])["mhz"] == 0
    assert network_aware_clock(phase, 0.5, 0, [1650])["mhz"] == 0
    assert (
        network_aware_clock(dict(phase, admitted=False), 0.5, 900, [1650])["mhz"] == 0
    )
    dag = [("a", set()), ("b", {"a"}), ("c", set())]
    phases = dict(a=phase, b=phase, c=dict(phase, ms=2410))
    assert timeline(dag, dict(a=1000, b=1000, c=2410))[1] == 2410
    _, locks = clock_replay(dag, phases, True)
    assert locks["c"] == 0
    assert sum(v == 1650 for v in locks.values()) <= 1
    with pytest.raises(ValueError):
        graph([dict(name="a", dependencies=["a"])], dict(ranks=[]))


def test_every_completed_receipt(scored):
    files = list(replay.LIVE.glob("*/*/*/result_r102.json"))
    assert len(files) >= 14
    for p in files:
        doc, plans, traces = read_receipt(p)
        for arm in traces.values():
            assert len(arm) == 50
            for sample in arm:
                groups = sample["gangs"]
                assert len(groups) == 8
                assert sum(sum(g["comm_ms"]) for g in groups) == pytest.approx(
                    1000 * sum(r[2] for r in sample["ranks"])
                )
                assert all(
                    0 <= g["sigma"] <= 1 and g["cross_node"] == cross_node(g["ranks"])
                    for g in groups
                )
        if "L1" in traces:
            name = p.parts[-4]
            r = analyze(doc, plans, traces, replay.CELLS[name], scored[1][name])
            assert r["n"] == 50 and r["cross"]["n"] + r["intra"]["n"] == 200
            if r["clock"]:
                assert r["clock"]["aware_j"] >= r["clock"]["compute_j"] >= 0
            if r["placement"]:
                assert r["placement"]["wall_reduction_pct"] >= 0
                assert (
                    r["placement"]["packed_peak_bytes"] <= r["placement"]["peak_bytes"]
                )


def test_holdout_independence(monkeypatch, scored):
    import json

    original = json.loads

    def corrupt(blob, *args, **kwargs):
        doc = original(blob, *args, **kwargs)
        if "[C]" in doc and "heldout" in doc["[C]"]:
            for cell in doc["[C]"]["heldout"].values():
                for op in cell["ops"].values():
                    for knot in op["knots"]:
                        knot["measured"] = {"ms": 1.0, "energy_j": 1.0}
                        knot["forecast"]["R103"] = {"ms": 3.0, "energy_j": 3.0}
        return doc

    monkeypatch.setattr(json, "loads", corrupt)
    acc, _, _ = replay.accuracy()
    assert all(k["measured"]["ms"] == 1.0 for k in acc["knots"])
    assert [k["R120"] for k in acc["knots"]] == [k["R120"] for k in scored[0]["knots"]]
    assert acc["audit"] == scored[0]["audit"]


def test_measured_topology_limit_and_joint_replay(scored):
    net = replay.network(scored[1], scored[2])
    for row in net.values():
        for arm in row["arms"].values():
            assert sum(q["n"] for q in arm["strata"]) == 400
            assert sum(q["comm_rank_ms"] for q in arm["strata"]) == pytest.approx(
                arm["rank_sums_s"]["comm"] * 1000
            )
        if "replay" not in row:
            continue
        r = row["replay"]
        if not r["params"]["intra_n"]:
            assert (
                r["params"]["alpha_intra_ms"] is None
                and r["params"]["beta_intra"] is None
            )
        for d in r["decisions"]:
            if "packed" in d:
                assert sorted(d["packed"]["permutation"]) == list(range(16))
                assert d["packed"]["energy_j"] <= d["base"]["energy_j"]
                assert d["packed"]["wall_ms"] <= d["base"]["wall_ms"]
            if "packed_clock_j" in d:
                assert d["packed_clock_j"] >= 0
                assert d["aware_j"] >= d["compute_j"]
    cn = replay.report(scored[0], net)
    assert "[M]" in cn and "[C]" in cn and "://" not in cn and "/Users/" not in cn

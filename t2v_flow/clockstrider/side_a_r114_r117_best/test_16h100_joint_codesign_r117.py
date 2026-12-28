"""CPU unit tests for R117 live 16xH100 wrapper and unified joint-optimization simulator."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pytest


@pytest.fixture
def prep():
    import prepare_16h100_live_r117
    return prepare_16h100_live_r117
import sim_16h100_joint_codesign_r117 as jsim  # noqa: E402


def test_r117_cell_order_and_pure_ulysses_menus(prep):
    assert prep.CELLS[0] == "wan21_1_3b/720p"
    assert set(prep.CELLS) == {
        "wan21_1_3b/720p",
        "qwen25_7b/github",
        "llama3_8b/commoncrawl",
        "qwen3_8b/wikipedia",
        "cogvideox_5b/720p",
        "hunyuan_60l/720p",
    }
    for m, widths in prep.MENUS.items():
        if m in ("wan21_1_3b", "cogvideox_5b", "hunyuan_60l"):
            for sp in widths:
                assert prep.p.usp(m, sp) == (sp, 1)


def test_r117_gate_honesty_records_hunyuan_pending(prep):
    if not prep.DEFAULT_BROKER_ROOT.is_dir():
        pytest.skip("Local 8xH100 live broker receipts are not bundled in standalone public repo")
    ara = prep.collect_completed_arachne_open_loop()
    assert ara["complete"] is False
    assert len(ara["cells"]) == 6
    assert set(ara["pending_cells"]) == set(prep.PENDING_ARACHNE)
    for k, cell in ara["cells"].items():
        assert cell["anti_no_op"]["native_locks"] == 0
        assert cell["anti_no_op"]["l1_locks"] == 0
        assert cell["anti_no_op"]["l2_only_locks"] > 0
        assert cell["anti_no_op"]["joint_open_locks"] > 0


def test_ramp_switch_energy_sign():
    d_down = jsim.ramp_switch_delta_j(1926.0, 1650.0)
    d_up = jsim.ramp_switch_delta_j(1650.0, 1926.0)
    assert d_down < 0.0
    assert d_up > 0.0
    assert jsim.ramp_switch_delta_j(1650.0, 1650.0) == 0.0


def test_nested_joint_non_separable_proof():
    # Candidate p0 is faster at Boost, while p1 has wider comm share (smaller sigma)
    # so lowering frequency on p1 beats p0 on energy without slowing down vs p0 Boost.
    c0 = {
        "plan_id": "p0_compute_heavy",
        "phases": [
            {"op": "DIT", "sp": 4, "sm_ms": 950.0, "net_ms": 50.0, "power_w": 680.0, "slack_ms": 0.0, "is_short_vae": False, "tail_idle_ms": 0.0},
        ],
    }
    c1 = {
        "plan_id": "p1_comm_heavy_slack",
        "phases": [
            {"op": "DIT", "sp": 4, "sm_ms": 420.0, "net_ms": 590.0, "power_w": 640.0, "slack_ms": 220.0, "is_short_vae": False, "tail_idle_ms": 0.0},
        ],
    }
    res = jsim.nested_joint_best([c0, c1])
    assert res["p0_id"] == "p0_compute_heavy"
    assert res["four_way"]["p1_Boost"]["time_ms"] >= res["four_way"]["p0_Boost"]["time_ms"]
    assert res["four_way"]["p1_L2"]["energy_j"] < res["four_way"]["p0_Boost"]["energy_j"]


def test_inherited_hold_and_tail_park():
    cand = {
        "plan_id": "sandwich",
        "phases": [
            {"op": "DIT", "sp": 2, "sm_ms": 400.0, "net_ms": 100.0, "power_w": 620.0, "slack_ms": 200.0, "is_short_vae": False, "tail_idle_ms": 0.0},
            {"op": "VAE", "sp": 2, "sm_ms": 2.0, "net_ms": 0.0, "power_w": 300.0, "slack_ms": 50.0, "is_short_vae": True, "tail_idle_ms": 0.0},
            {"op": "DIT", "sp": 2, "sm_ms": 400.0, "net_ms": 100.0, "power_w": 620.0, "slack_ms": 200.0, "is_short_vae": False, "tail_idle_ms": 600.0},
        ],
    }
    res = jsim.nested_joint_best([cand])
    p1 = res["four_way"]["p1_L2"]
    assert p1["tail_parks"] == 1
    assert p1["targets"][0] > 0 and p1["targets"][2] > 0
    if p1["targets"][0] == p1["targets"][2]:
        assert p1["inherited_holds"] == 1


def test_run_cell_sim_synthetic_outputs():
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td) / "wan21_1_3b__720p"
        (folder / "ib.profile").mkdir(parents=True)
        (folder / "ib.1").mkdir(parents=True)
        prof = {
            "rows": {
                "wan21_1_3b/720p/DIT/1/49/4": {"sm_ms": 400.0, "network_ms": 100.0, "watts": 600.0}
            }
        }
        (folder / "ib.profile" / "result.json").write_text(json.dumps(prof))
        iters = []
        for i in range(10, 60):
            ranks = [
                {"time_s": 0.55 if r == 0 else 0.50, "phases": [{"key": "wan21_1_3b/720p/DIT/1/49/4", "active_ms": 450.0 if r == 0 else 200.0}]}
                for r in range(16)
            ]
            iters.append({"iter": i, "T_ms": 550.0, "E_j": 3500.0, "B_gpu_s": 3.0, "ranks": ranks})
        rep = {"cells": {"16": {"Base": iters, "L1": iters}}}
        (folder / "ib.1" / "result.json").write_text(json.dumps(rep))
        res = jsim.run_cell_sim(folder)
        assert (folder / "joint_sim_r117.json").is_file()
        assert (folder / "JOINT_SIM_R117_CN.md").is_file()
        j = res["replays"]["ib.1"]["16"]["Joint_C"]
        assert j["energy_saved_kj_per_iter_vs_Base"] > 0.0

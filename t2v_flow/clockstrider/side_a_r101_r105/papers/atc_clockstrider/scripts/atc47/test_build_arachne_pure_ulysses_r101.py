"""CPU-only contract, deployment and evidence checks for R101."""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "common")]
import build_arachne_pure_ulysses_r101 as b  # noqa: E402
import build_16h100_paired_pure_ulysses_r101 as paired  # noqa: E402

COG_CELLS = [(w, r) for w in b.HW for r in b.a.RESOLUTIONS]


@pytest.mark.parametrize("world,res", COG_CELLS)
def test_only_design_knots_decoded(monkeypatch, world, res):
    stage = b.stage_for(world, res)
    design = b.a.anchor_design(stage, res)
    observed = []
    decode = b.g.measurement

    def record(row):
        observed.append(b.r76.key(row))
        return decode(row)

    monkeypatch.setattr(b.g, "measurement", record)
    native, cs = b.anchors(stage, res)
    assert list(native) == design["baseline"] and list(cs) == design["cs"]
    assert len(observed) == 16 and set(observed) == native.keys() | cs.keys()
    assert all(k[6] not in design["held_frames"] and k[7] in (1, 2, 3, 6) for k in observed)
    peak = b.r37.GRIDS[world][0]
    assert len(native) == 12 and all(k[-1] == peak for k in native)
    physics = b.r100.Physics(cs, world)
    for op in ("DIT", "VAE"):
        assert sum(k[4] == op for k in cs) == 7
        (low,) = [k for k in cs if k[4] == op and k[-1] != peak]
        assert low[6:8] == (design["cs_frames"][1], 3)
        high = low[:-1] + (peak,)
        for phase in cs[low]:
            high_obs, low_obs = (b.g.totals(cs[k][phase]) for k in (high, low))
            assert physics.fits[op, phase][2:] == pytest.approx(
                b.r100.elasticity(high_obs, low_obs, peak or 2850, low[-1])
            )


def test_pinned_contract_and_negative_menu():
    assert b.r37.fingerprint() == "11489c082f920c50798d11a36b346de778bf5841505d9b502250e0f0c31a35fb"
    assert b.r9.MODELS[b.COG] == (42, 48, 64)
    stage = b.stage_for(8, "720p")
    with pytest.raises(ValueError, match="SP domain"):
        b.anchors(dict(stage, sps=[1, 2, 3, 5, 6]), "720p")


@pytest.mark.parametrize(
    "world,model,res", [(w, m, r) for w in b.HW for m in b.a.MODELS for r in b.a.RESOLUTIONS]
)
def test_every_frozen_cell(world, model, res):
    folder = b.folder_for(b.ROOT, world)
    path = folder / (b.name(world, model, res) + ".json")
    assert f"{b.g.digest(path)}  {path.name}" in (folder / "SHA256SUMS").read_text().splitlines()
    bundle = b.a.core.read(path)
    audit = b.verify(bundle, world, model, res)
    assert audit["FLOP_r"] == "1.0000" and audit["arm_plans_checked"] == 120
    assert audit["tasks"] == 960 and audit["nat_nz"] == 0
    if model != b.COG:
        assert path.read_bytes() == (b.INPUT[world] / path.name).read_bytes()
        return
    assert bundle["save_on_cpu"] is (world == 16 and res == "1080p")
    for pair in bundle["receipts"]["plans"]:
        native, cs = (pair["arms"][arm] for arm in b.r9.ARMS)
        assert native["selected_seed"] == min(native["trials"], key=lambda t: t["ga_objective_s"])["seed"]
        same = b.r9.placement_hash(native["tasks"]) == b.r9.placement_hash(cs["tasks"])
        assert (cs["selected_seed"] is None) == same
        for arm in (native, cs):
            assert [t["seed"] for t in arm["trials"]] == [101, 211, 307, 409, 521, 631, 743, 857]
            for gene in arm["tasks_in"]:
                for op in ("dit", "vae"):
                    assert [v[0] for v in gene[op]] == [1, 2, 3, 6]


def test_wan_r88():
    assert len(b.wan_receipts(b.folder_for(b.ROOT, 8))) == 3


def test_report_recomputed():
    report = b.check(b.ROOT)
    assert json.loads(json.dumps(report)) == b.a.core.read(b.ROOT / "report.json")
    for w, res in COG_CELLS:
        stats = report["cog"][b.name(w, b.COG, res)]
        held = stats["held"]
        assert len(held) == (1 if w == 16 and res == "1080p" else 4 if res == "720p" else 2)
        if len(held) == 1:
            assert held[0]["op"] == "VAE"
        for i, (estimate, actual) in enumerate([("cs_ms", "actual_ms"), ("cs_j", "actual_j")]):
            mape = sum(abs(e[estimate] / e[actual] - 1) for e in held) * 100 / len(held)
            assert stats["cs_mape_pct"][i] == pytest.approx(mape)
        base, cs = stats["totals"]
        assert stats["delta_pct"] == pytest.approx(
            [100 * (c / n - 1) for n, c in zip(base, cs, strict=True)]
        )


@pytest.fixture(scope="module")
def matrix():
    return paired.matrix()


@pytest.mark.parametrize(
    "model,menu",
    [
        ("wan21_1_3b", (1, 2, 3, 4, 6, 12)),
        ("hunyuan_60l", (2, 4, 6, 8, 12)),
        ("cogvideox_5b", (1, 2, 3, 4, 6, 8, 12, 16)),
    ],
)
def test_paired_menus(matrix, model, menu):
    spec = matrix["live"][model + "/720p"]
    assert paired.p.widths(model) == menu
    assert {len(t["gpus"]) for t in spec["jobs"]} == set(menu)
    assert len(spec["descriptors"]) == 4
    for d in spec["descriptors"]:
        assert tuple(d["widths"]) == tuple(sp for sp in menu if sp <= d["sp_cap"])
        assert d["usp"] == [(sp, 1) for sp in d["widths"]]
        assert d["peak_rank_bytes"] < 72 * 2**30
        assert d["baseline_locked_rows"] == 0 and d["FLOP_r"] == 1
        assert d["env"]["NCCL_SOCKET_IFNAME"] == "bond0"
        assert d["env"]["NCCL_NET"] == ("IB" if d["fabric"] == "ib" else "Socket")
        assert d["env"]["NCCL_IB_DISABLE"] == ("0" if d["fabric"] == "ib" else "1")
    for task in spec["jobs"]:
        sp = len(task["gpus"])
        assert math.gcd(sp, paired.p.VIDEO[model][1]) == sp
        assert task["usp"] == (sp, 1) and task["rank_bytes"]["total"] < 72 * 2**30


def test_r98_isolated_and_guards(monkeypatch, tmp_path):
    assert 16 in paired.original.plan.widths(paired.worker.HY)
    assert 16 not in paired.p.widths(paired.worker.HY)
    with pytest.raises(ValueError):
        paired.p.usp(paired.worker.WAN, 8)
    with pytest.raises(ValueError):
        paired.r98.check_peaks({"job": dict(peak_bytes_by_rank=[72 * 2**30] * 16)})
    monkeypatch.setattr(paired.r98.r84, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="both measured"):
        paired.main(["--prepare", "--out", str(tmp_path / "prepare")])


def test_flat_stage_admission(tmp_path, matrix):
    r, p = paired.r98, paired.p
    for module in (paired, r, r.worker, r.r84, p, r.worker.engine):
        shutil.copy(module.__file__, tmp_path)
    for src in [
        paired.HERE / "closed_loop_l2_r68.py",
        HERE.parent / "atc48/rtx5090_n16_atc48_step1_profile_costs.py",
    ]:
        shutil.copy(src, tmp_path)
    cell = "hunyuan_60l/720p"
    spec = matrix["live"][cell]
    doc = dict(
        mode="profile",
        cell=cell,
        fabric="tcp",
        env=paired.fabric_env("tcp"),
        pair=[d for d in spec["descriptors"] if d["fabric"] == "tcp"],
        jobs=spec["jobs"],
        schema="expanded-sp-r78",
        status="GATED",
        gate=dict(passed=True),
        r37=p.PIN,
        layers=["L1", "L2"],
        world_size=16,
        machine_size=8,
        warmups=10,
        measured=50,
        planner_sha256=p.sha(p.__file__),
        worker_sha256=p.sha(r.worker.__file__),
        r84_sha256=p.sha(r.r84.__file__),
        r98=paired.bindings(),
    )
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(doc))
    subprocess.run(
        [
            sys.executable,
            "-IB",
            str(tmp_path / Path(paired.__file__).name),
            "--admit",
            "--input",
            str(path),
            "--sha256",
            p.sha(path),
        ],
        check=True,
        cwd=tmp_path,
    )
    broken = json.loads(path.read_text())
    broken["pair"][1]["widths"].append(16)
    with pytest.raises(ValueError):
        paired.admission(broken)


def test_launcher_cpu_only():
    script = paired.HERE / "launch_16h100_paired_pure_ulysses_r101.sh"
    env = dict(os.environ, PYTHON=sys.executable, GA_NUM_CORES="1", OMP_NUM_THREADS="1")
    result = subprocess.run(
        ["bash", str(script), "--dry-run"], check=True, text=True, capture_output=True, env=env
    )
    assert result.stdout.count("FLOP_r=1.0000") == 3
    assert "NCCL_NET=Socket" in result.stdout and "NCCL_NET=IB" in result.stdout

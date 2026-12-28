"""Offline worker, policy, package and mocked pullback tests."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

import exec_arachne_upstream_flow_w16_r104 as runner

NOTES = Path(__file__).resolve().parents[3] / "icml27_clockstrider/notes"
FIXED = NOTES / "r76_arachne_turnkey/5090_9of9_fixed_r93/per_cell_s2"
PURE = NOTES / "r101_pure_ulysses_arachne/rtx5090_16g/per_cell_s2"
EXTRA = Path(os.environ.get("R104_PURE_PLANS", NOTES / "r103_optimal_method_hardening/per_cell_s2"))
WAN, COG, HY = "wan21_1_3b", "cogvideox_5b", "hunyuan_60l"


def plan(model, index, root=FIXED):
    return root / f"rtx5090_16g__{model}__{runner.STAGES[index]}.json"


def flags(path):
    return ["--plans", str(path), "--world-size", "16", "--device-family", "5090"]


@pytest.mark.parametrize("model", [WAN, HY, COG])
@pytest.mark.parametrize("index", range(3))
def test_real_cells(model, index, capsys):
    path = plan(model, index, PURE)
    if not path.exists():
        path = plan(model, index, EXTRA if model == COG else FIXED)
    assert runner.main([*flags(path), "--check"]) == 0
    proof = json.loads(capsys.readouterr().out)
    assert proof["check"] == "PASS" and proof["FLOP_r"] == "1.0000"
    assert proof["gpu_executed"] is False and proof["transport_calls"] == 0
    assert proof["receipt"] == "result_r102.json"
    assert proof["save_on_cpu"] == (model == HY or (model == COG and index == 2))
    assert proof["allow_ring_fallback"] is False
    assert proof["plans_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert all(c == {"measure": 50, "warmup": 10} for c in proof["counts"].values())


@pytest.mark.parametrize("index", range(3))
def test_mixed_fixture_requires_opt_in(index, capsys):
    args = [*flags(plan(COG, index)), "--check"]
    with pytest.raises(ValueError, match="pure Ulysses requires SP=5"):
        runner.main(args)
    assert runner.main([*args, "--allow-ring-fallback"]) == 0
    proof = json.loads(capsys.readouterr().out)
    assert proof["allow_ring_fallback"] and proof["save_on_cpu"] == (index == 2)


@pytest.mark.parametrize("model,index", [(WAN, 0), (WAN, 1), (WAN, 2), (COG, 0), (COG, 1)])
def test_offload_rejected(model, index):
    with pytest.raises(ValueError, match="unexpected activation offload"):
        runner.main([*flags(plan(model, index)), "--save-on-cpu", "--check"])


@pytest.mark.parametrize("model,index", [(WAN, 0), (HY, 1), (COG, 2)])
def test_isolated_stage(model, index, tmp_path, capsys):
    stage = tmp_path / "stage"
    path = plan(model, index)
    extra = ["--allow-ring-fallback"] if model == COG else []
    if model == COG:
        with pytest.raises(ValueError, match="pure Ulysses requires SP=5"):
            runner.main([*flags(path), "--check"])
    runner.main([*flags(path), "--dry-run", "--stage-dir", str(stage), "--closed-loop-l2", *extra])
    proof = json.loads(capsys.readouterr().out)
    assert proof["staged"] and len(proof["counts"]) == 1
    sums = (stage / "SHA256SUMS").read_text().splitlines()
    assert sums == sorted(
        (
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(stage)}"
            for p in stage.rglob("*")
            if p.is_file() and p.name != "SHA256SUMS"
        ),
        key=lambda x: x[66:],
    )
    argv = json.loads((stage / "argv.json").read_text())
    assert Path(argv[0]).name == Path(runner.__file__).name
    assert argv.count("--save-on-cpu") == int(model != WAN)
    assert "--execute" in argv and "--run" not in argv
    for name in [
        "exec_arachne_upstream_flow_r102.py",
        "arachne_runtime_broker_r102.py",
        "split_arachne_s2_per_cell_r83.py",
    ]:
        assert len(list(stage.rglob(name))) == 1
    argv[argv.index("--execute")] = "--check"
    result = subprocess.run(
        [sys.executable, "-I", "-B", *argv], cwd=stage, check=True, capture_output=True, text=True
    )
    assert json.loads(result.stdout) == dict(proof, staged=False)


def test_synthetic_pure_cog_worker(tmp_path, capsys):
    from test_exec_arachne_3model_monotonic_r75 import bundle

    document = bundle(world=16, model=COG)
    path = tmp_path / "test-only.json"
    path.write_text(json.dumps(document))
    runner.main([*flags(path), "--check"])
    proof = json.loads(capsys.readouterr().out)
    assert proof["check"] == "PASS" and not proof["allow_ring_fallback"]
    with pytest.raises(ValueError, match="blocked forecast bundle"):
        runner.main([*flags(path), "--execute"])


def test_private_registration():
    original = runner.upstream.d.r9
    private = runner.executor(WAN)
    widths = runner.upstream.r75.r37.WIDTHS[WAN]
    assert private.d.r9.contract_for(WAN, 16, widths)["ga"]["total_gpus"] == 16
    with pytest.raises(ValueError, match="missing ATC46b"):
        original.contract_for(WAN, 16, widths)
    with pytest.raises(ValueError, match="unexpected W16 Wan"):
        private.d.r9.contract_for(WAN, 16, [1, 2])


def test_mock_r53_pullback(tmp_path, monkeypatch):
    flow = runner.executor(WAN)
    site = flow.r75._site()
    calls = []

    def fake_launch(gpu, folder, files, argv, outputs):
        assert gpu == "5090" and outputs == ["result_r102.json"]
        assert json.loads(files["argv.json"]) == argv
        assert folder.parent == tmp_path.resolve()
        for i in range(2):
            (folder / f"post_reset_{i}.csv").write_text("".join(f"{j},RTX 5090,0\n" for j in range(8)))
        calls.append("launch")

    monkeypatch.setattr(runner, "executor", lambda model: flow)
    monkeypatch.setattr(site, "launch", fake_launch)
    monkeypatch.setattr(flow.r75, "pull_progress", lambda folder, world: calls.append(world))
    assert runner.main([*flags(plan(WAN, 1)), "--run", "--output-parent", str(tmp_path)]) == 0
    assert calls == ["launch", 16]


@pytest.mark.parametrize("opt,value", [("--world-size", "8"), ("--device-family", "h100")])
def test_wrong_site(opt, value):
    with pytest.raises(SystemExit):
        runner.main(["--plans", str(plan(WAN, 0)), opt, value, "--check"])


def test_protected_outputs(tmp_path):
    for name in runner.upstream.PROTECTED:
        dest = tmp_path / name / "new"
        with pytest.raises(ValueError, match="protected"):
            runner.main([*flags(plan(WAN, 0)), "--stage-dir", str(dest), "--check"])
        assert not dest.exists()

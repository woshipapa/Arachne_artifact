"""CPU-only integrity, accounting, and schedule tests. No devices or remote calls."""

from collections import Counter
import hashlib
import inspect
import json
import math
import re
import sys
from types import SimpleNamespace

import pytest

import analyze_ring_vs_ulysses_r104 as analysis
import bench_matched_sp_ring_vs_ulysses_r104 as bench


def test_archive_integrity_and_coverage(tmp_path):
    sealed = analysis.preserve(analysis.OUT / analysis.MANIFEST)
    for root in analysis.LIVE:
        expected = {
            p
            for p in root.rglob("*")
            if p.name in ("result_r75.json", "node_rcs.txt") or p.match("post_reset_*.csv")
        }
        assert expected and expected <= sealed.keys()
    assert set(analysis.archive()) == set(sealed)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in sealed.items())
    with pytest.raises(FileExistsError):
        path = tmp_path / "exists"
        path.touch()
        analysis.preserve(path, create=True)
    path.write_text(f"{'0' * 64}  {analysis.source(next(iter(sealed)))}\n")
    with pytest.raises(ValueError, match="drift"):
        analysis.preserve(path)


def test_preview_is_reproducible_and_measured_only(tmp_path):
    analysis.main(["--out", str(tmp_path)])
    for name in ("ANALYSIS.json", "ANALYSIS_PREVIEW_CN.md"):
        assert (tmp_path / name).read_bytes() == (analysis.OUT / name).read_bytes()
    report = json.loads((tmp_path / "ANALYSIS.json").read_bytes())
    assert report["schema"] == "ring-vs-ulysses-v1"
    assert report["manifest_entries"] == len(analysis.archive())
    preview = (tmp_path / "ANALYSIS_PREVIEW_CN.md").read_text()
    assert not re.search(r"\b[rdlt]\d+\b|r\d+_|__|\.json|[a-z]_[a-z]", preview, re.I)
    assert "整轮运行" in preview and "同卡数微基准" in preview
    c = report["curves"]
    points = c["points"]
    assert {p["hardware"] for p in points} == {"h100_8g", "rtx5090_16g"}
    assert {p["model"] for p in points} == set(bench.MODELS)
    assert {p["resolution"] for p in points} == set(bench.SHAPES)
    assert {p["method"] for p in points} == {"ulysses", "ring_kv"}
    assert all(p["u"] == math.gcd(p["sp"], p["heads"]) and p["r"] * p["u"] == p["sp"] for p in points)
    assert all(p["time_ms"] > 0 and (p["energy_j"] is None or p["energy_j"] > 0) for p in points)
    assert c["frequency_per_target_mhz"] and c["scaling_per_sp"]
    for slope in c["frequency_per_target_mhz"]:
        left, right = (points[slope[k]] for k in ("start", "end"))
        assert 0 < left["target_mhz"] < right["target_mhz"]
        assert left["sp"] == right["sp"] and left["source"] == right["source"]
    assert all(row["iterations"] == 50 for row in report["dag"]["rows"])
    if not report["pure_files"]:
        assert not report["dag"]["comparisons"]
    assert report["matched_sp"] == []


def test_no_inputs_cannot_generate_a_comparison(tmp_path):
    analysis.main(["--no-defaults", "--out", str(tmp_path)])
    report = json.loads((tmp_path / "ANALYSIS.json").read_bytes())
    assert report["curves"]["points"] == report["matched_sp"] == []
    assert report["dag"] == {"rows": [], "comparisons": []}
    assert "尚无同卡数" in (tmp_path / "ANALYSIS_PREVIEW_CN.md").read_text()


def test_differences_use_only_observed_coordinates(tmp_path):
    path = tmp_path / "pilot.jsonl"
    rows = []
    for sp, target, time, energy in [
        (2, 0, 7, 9),
        (2, 1350, 16, 7),
        (2, 1650, 10, 10),
        (4, 1650, 6, 0),
        (5, 1650, 4, 8),
    ]:
        rows.append(
            dict(
                kind="measured_knot",
                hardware="h100_8g",
                op="DIT",
                sp=sp,
                status="ok",
                model="cogvideox_5b",
                resolution="360p",
                h=352,
                w=656,
                b=1,
                f=65,
                target_mhz=target,
                cpu_offload=False,
                ms=time,
                energy_j=energy,
                oom=False,
                within_memory_guard=True,
                rank_records=[],
            )
        )
    rows.append(dict(kind="run_end", reset_ack=True))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    c = analysis.curves([path])
    (slope,) = c["frequency_per_target_mhz"]
    assert slope["time_ms_per_unit"] == -0.02 and slope["energy_j_per_unit"] == 0.01
    (scale,) = c["scaling_per_sp"]
    assert scale["time_ms_per_unit"] == -2 and scale["energy_j_per_unit"] is None
    assert not c["frequency_per_observed_mhz"]
    assert c["points"][3]["energy_j"] is None
    assert c["points"][4]["method"] == "ring_kv"


def dag(sp):
    ids = list(range(10, 60))
    task = dict(args=dict(sp=sp, task_type="DIT"), gpus=list(range(sp)))
    plans = [dict(iter=i, source_iter=i + 1, arms=dict(native=dict(tasks=[task]))) for i in ids]
    return dict(
        cell_id="cogvideox_5b__Stage3_1080p_F57",
        world_size=8,
        device="H100",
        n_iters=50,
        plan_ids=ids,
        iter_indices=[i + 1 for i in ids],
        save_on_cpu=False,
        doc_multisets=[[str(i)] for i in ids],
        receipts=dict(plans=plans, completed_measured_ids=ids),
        arms={"Native": dict(iter_ts=[sp] * 50, iter_es=[100] * 50, iter_FLOP_r=[1.0] * 50)},
    )


def test_dag_uses_actual_measured_widths_and_workload(tmp_path):
    mixed, pure = tmp_path / "result_r75.json", tmp_path / "result_r102.json"
    mixed.write_text(json.dumps(dag(5)))
    pure.write_text(json.dumps(dag(6)))
    analysis.main(["--no-defaults", "--out", str(tmp_path), "--mixed", str(mixed), "--pure", str(pure)])
    result = json.loads((tmp_path / "ANALYSIS.json").read_bytes())["dag"]
    assert [r["ring_iterations"] for r in result["rows"]] == [50, 0]
    (comparison,) = result["comparisons"]
    assert comparison["pure_over_mixed_time"] == 1.2 and comparison["pure_over_mixed_energy"] == 1
    with pytest.raises(ValueError, match="Ring tasks"):
        analysis.dag_rows(mixed, "pure")
    changed = dag(6)
    changed["doc_multisets"][2] = ["different"]
    pure.write_text(json.dumps(changed))
    assert analysis.dag_analysis([mixed], [pure])["comparisons"] == []
    changed["arms"]["Native"]["iter_ts"].pop()
    pure.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="invalid measured arm"):
        analysis.dag_rows(pure, "pure")


@pytest.mark.parametrize("world,family", [(8, "h100"), (16, "5090"), (16, "h100")])
def test_all_subgroups_cpu_only(world, family, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "pynvml", None)
    path = tmp_path / "plan.json"
    bench.main(["--world-size", str(world), "--device-family", family, "--check", "--out", str(path)])
    config = json.loads(path.read_bytes())
    assert not config["measured"] and config["schema"] == bench.SCHEMA
    for model, (layers, heads, dim) in bench.MODELS.items():
        widths = {s for s in (2, 3, 4, 6, 8, 12) if s <= world and heads % s == 0}
        pairs = [p for p in config["pairs"] if p["model"] == model]
        assert Counter(p["sp"] for p in pairs) == {s: 9 for s in widths}
        assert {p["target_mhz"] for p in pairs} == {0, min(bench.CLOCKS[family]), max(bench.CLOCKS[family])}
        for res in bench.SHAPES:
            assert len({p["global_tokens"] for p in pairs if p["resolution"] == res}) == 1
        for p in pairs:
            sp = p["sp"]
            assert p["ranks"] == list(range(sp)) and sp <= world
            assert p["local_tokens"] * sp == p["global_tokens"] >= p["raw_tokens"]
            assert p["attention_forward_flops"] == 4 * layers * heads * dim * p["global_tokens"] ** 2
            assert {(x["u"], x["r"]) for x in p["arms"]} == {(sp, 1), (1, sp)}
            for a in p["arms"]:
                group = object()
                for i in p["ranks"]:
                    ctx = bench.context(p, a, i, group)
                    if a["method"] == "ring":
                        assert ctx["ring_send"] == (i + 1) % sp and ctx["ring_recv"] == (i - 1) % sp
                        assert ctx["r_pg"] is group and ctx["u_pg"] is None
                    else:
                        assert ctx["u_pg"] is group and ctx["r_pg"] is None
    with pytest.raises(ValueError, match="measured benchmark"):
        analysis.matched(path)


@pytest.mark.parametrize(
    "args",
    [
        ["--world-size", "8", "--device-family", "5090"],
        ["--world-size", "8", "--sp", "12"],
        ["--world-size", "16", "--models", "wan21_1_3b", "--sp", "8"],
        ["--world-size", "16", "--device-family", "h100", "--lock-mhz", "2100"],
    ],
)
def test_reject_invalid_plans(args):
    with pytest.raises(ValueError):
        bench.main(["--dry-run", *args])


@pytest.mark.parametrize("world", [8, 16])
def test_real_pinned_models_on_meta_device(world, monkeypatch):
    # Construct the actual parameter shapes without allocating GPU or host weights.
    import torch

    monkeypatch.syspath_prepend(str(bench.ATC47))
    with torch.device("meta"):
        for model in bench.MODELS:
            run, stats = bench.build_driver(torch, model, world, "meta", {}, False)
            assert list(inspect.signature(run).parameters) == ["B", "pl", "sc"]
            stats.reset()
            assert stats.ring_ms == stats.a2a_ms == 0


def test_identical_windows_and_energy_units(monkeypatch):
    seeds, calls = [], []
    torch = SimpleNamespace(
        manual_seed=seeds.append,
        cuda=SimpleNamespace(
            synchronize=lambda device: None,
            reset_peak_memory_stats=lambda device: None,
            max_memory_allocated=lambda device: 4096,
        ),
    )
    dist = SimpleNamespace(get_rank=lambda: 1, barrier=lambda group: None)
    energy = iter([11000, 17000, 18000, 27000])
    nv = SimpleNamespace(
        nvmlDeviceGetTotalEnergyConsumption=lambda h: next(energy),
        nvmlDeviceGetClockInfo=lambda h, key: 1650,
        NVML_CLOCK_SM=1,
    )
    times = iter([0, 0.03, 1, 1.06])
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=lambda: next(times)))
    stats = SimpleNamespace(a2a_ms=0, ring_ms=0)
    stats.reset = lambda: vars(stats).update(a2a_ms=0, ring_ms=0)

    def run(batch, length, ctx):
        calls.append((batch, length, ctx["u"], ctx["r"]))
        if ctx["r"] > 1:
            stats.ring_ms += 5
        else:
            stats.a2a_ms += 2

    pair = bench.workload("cogvideox_5b", "360p", 3)
    config = dict(seed=2027, warmup=1, repeats=3)
    rows = [
        bench.measure(torch, dist, nv, 1, 1, object(), config, pair, arm, run, stats)
        for arm in [dict(method="ulysses", u=3, r=1), dict(method="ring", u=1, r=3)]
    ]
    assert seeds == [2028, 2028]
    assert calls == [(1, pair["local_tokens"], 3, 1)] * 4 + [(1, pair["local_tokens"], 1, 3)] * 4
    assert [r["wall_ms"] for r in rows] == pytest.approx([10, 20])
    assert [r["energy_j"] for r in rows] == [2, 3]
    assert [(r["a2a_ms"], r["ring_ms"]) for r in rows] == [(2, 0), (0, 5)]


def test_nvml_reset_and_post_check():
    calls = []
    nv = SimpleNamespace(
        nvmlDeviceResetGpuLockedClocks=lambda h: calls.append((h, 0)),
        nvmlDeviceSetGpuLockedClocks=lambda h, a, b: calls.append((h, a, b)),
    )
    write = bench.clock_writer("nvml", nv, "device")
    write(1650)
    assert bench.post_reset_check(write, lambda: [1650, 1950], 1650)["reset_ack"]
    with pytest.raises(RuntimeError, match="inconclusive"):
        bench.post_reset_check(write, lambda: [1650], 1650)
    assert calls == [("device", 1650, 1650), ("device", 0), ("device", 0)]


def test_measured_pair_and_corruption(tmp_path):
    path = tmp_path / "pair.json"
    bench.main(
        [
            "--world-size",
            "8",
            "--models",
            "wan21_1_3b",
            "--sp",
            "3",
            "--resolutions",
            "360p",
            "--dry-run",
            "--out",
            str(path),
        ]
    )
    data = json.loads(path.read_bytes())
    data.update(
        measured=True, post_reset=[dict(reset_ack=True, loaded_peak_mhz=1950, highest_lock_mhz=1650)] * 8
    )
    for p in data["pairs"]:
        for arm in p["arms"]:
            u = arm["method"] == "ulysses"
            rows = [
                dict(
                    rank=i,
                    wall_ms=10 if u else 15,
                    energy_j=3 if u else 6,
                    observed_mhz=1650,
                    a2a_ms=4 if u else 0,
                    ring_ms=0 if u else 8,
                    peak_vram_bytes=1024,
                )
                for i in p["ranks"]
            ]
            arm.update(bench.aggregate(arm, rows))
    path.write_text(json.dumps(data))
    pairs = analysis.matched(path)
    assert len(pairs) == 3
    assert all(p["ring_over_ulysses_time"] == 1.5 and p["ring_over_ulysses_energy"] == 2 for p in pairs)
    data["pairs"][0]["arms"][0]["rank_records"][0]["energy_j"] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="energy"):
        analysis.matched(path)

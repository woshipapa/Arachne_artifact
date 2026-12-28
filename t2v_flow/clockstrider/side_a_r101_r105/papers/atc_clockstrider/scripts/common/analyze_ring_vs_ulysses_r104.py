#!/usr/bin/env python3
"""Offline, descriptive analysis. Paths in the preservation manifest are repo-relative.

Use --write-manifest once to seal the local archive. Subsequent runs verify it.
--pure and --mixed accept result JSON files or directories of result_*.json.
--bench accepts measured matched-SP JSON. --profiles replaces default profiles.
With --no-defaults only explicitly supplied evidence is read.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[4]
NOTES = ROOT / "papers/icml27_clockstrider/notes"
DATA = ROOT / "papers/atc_clockstrider/data"
TURNKEY = NOTES / "r76_arachne_turnkey"
LIVE = (TURNKEY / "h100_9of9_live_v5", TURNKEY / "5090_9of9_live_r99")
OUT = NOTES / "r104_ring_vs_ulysses_comparison"
MANIFEST = "PRESERVED_RING_MANIFEST.sha256"
PROTECTED = {p.name for p in LIVE} | {"r101_pure_ulysses_arachne"}
HEADS = {"wan21_1_3b": 12, "cogvideox_5b": 48, "hunyuan_60l": 24}
MODELS = {"wan21_1_3b": "Wan 2.1 1.3B", "cogvideox_5b": "CogVideoX 5B", "hunyuan_60l": "混元视频 60 层"}
STAGES = {"Stage1_360p": "360p", "Stage2_720p": "720p", "Stage3_1080p_F57": "1080p"}
ARMS = {
    "Native": "原始调度",
    "L1": "只改调度",
    "L2": "只调频",
    "L1+L2": "调度加调频",
    "CS_L1L2_ClosedLoop": "调度加闭环调频",
}
DEVICES = {"h100_8g": "8 张 H100", "rtx5090_16g": "16 张 RTX 5090", "h100_16g": "16 张 H100"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source(path):
    path = path.resolve()
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def profiles():
    # The earlier 5090 sweep is an incremental snapshot. Preserve it, but use
    # the more complete file only. Likewise prefer the merged H100 retry.
    return [
        DATA / "h100_8gpu_curves_atc11/h100_atc47_f4_predictor_sweep.json",
        DATA / "rtx5090_16gpu_atc48/5090_n16_atc48_f4_predictor_sweep.json",
        TURNKEY / "h100_arachne_9of9_bundle/merged_h100_r76.jsonl",
        *sorted(NOTES.glob("r53_evidence/r45-5090-pilot-*/*/profile*.jsonl")),
        *sorted(NOTES.glob("r61_evidence/r61-5090-hunyuan-*-offload-*/profile.jsonl")),
        *sorted(TURNKEY.glob("*/r76-profile-cogvideox_5b_offload-*/profile.jsonl")),
    ]


def archive():
    files = set(profiles())
    for folder in LIVE:
        for pattern in ("result_r75.json", "post_reset_*.csv", "node_rcs.txt"):
            files.update(folder.rglob(pattern))
    for pattern in (
        "r53_evidence/r45-*/**/profile*.jsonl",
        "r61_evidence/**/r45_merged_*.jsonl",
        "r61_evidence/r61-5090-hunyuan-*/profile.jsonl",
        "r76_arachne_turnkey/h100_1knot*.jsonl",
    ):
        files.update(NOTES.glob(pattern))
    files.update(DATA.glob("*/*f4_predictor_sweep.json"))
    return sorted(files)


def preserve(path, create=False):
    if create:
        text = "".join(f"{sha(f)}  {source(f)}\n" for f in archive())
        with path.open("x") as stream:
            stream.write(text)
    entries = {}
    for line in path.read_text().splitlines():
        digest, name = line.split("  ", 1)
        f = ROOT / name
        require(
            f.resolve().is_relative_to(ROOT) and f not in entries and sha(f) == digest,
            f"archive drift or duplicate: {name}",
        )
        entries[f] = digest
    require(entries and set(profiles()) <= entries.keys(), "missing calibration files")
    return entries


def groups(rows, fields):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in fields)].append(row)
    return out.values()


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def geometry(model, sp):
    require(type(sp) is int and sp > 0, "invalid SP")
    heads = HEADS[model]
    u = math.gcd(heads, sp)
    return dict(heads=heads, sp=sp, u=u, r=sp // u, method="ulysses" if u == sp else "ring_kv")


def curve_points(path, excluded):
    if path.suffix == ".jsonl":
        with path.open() as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        require(
            rows[-1].get("kind") == "run_end" and rows[-1].get("reset_ack") is True,
            f"unsealed calibration: {path}",
        )
        for line, row in enumerate(rows, 1):
            if row.get("op") != "DIT" or row["model"] not in HEADS:
                continue
            if (
                row["kind"] != "measured_knot"
                or row["status"] != "ok"
                or row["oom"]
                or not row["within_memory_guard"]
                or not positive(row["ms"])
            ):
                excluded["invalid_full_depth"] += 1
                continue
            readings = [rank.get("observed_mhz") for rank in row["rank_records"]]
            yield dict(
                source=source(path),
                line=line,
                basis="full",
                model=row["model"],
                hardware=row["hardware"],
                resolution=row["resolution"],
                frames=row["f"],
                batch=row["b"],
                h=row["h"],
                w=row["w"],
                offload=row["cpu_offload"],
                target_mhz=row["target_mhz"],
                observed_mhz=mean(readings) if readings and all(map(positive, readings)) else None,
                time_ms=row["ms"],
                energy_j=row["energy_j"],
                **geometry(row["model"], row["sp"]),
            )
        return
    sweep = json.loads(path.read_bytes())
    hardware = sweep["hardware"].lower()
    require("h100" in hardware or "5090" in hardware, "unknown sweep hardware")
    device = "h100_8g" if "h100" in hardware else "rtx5090_16g"
    for model, spec in sweep["models"].items():
        if model not in HEADS:
            continue
        require(
            spec["nh"] == HEADS[model]
            and spec["profiled_layers"] * spec["layer_scale"] == spec["full_layers"],
            "unexpected sweep geometry",
        )
        for resolution, stage in spec["stages"].items():
            for index, row in enumerate(stage["dit_rows"]):
                if row["oom"] or not positive(row.get("ms_scaled")) or row.get("flop_ratio") != 1:
                    excluded["invalid_scaled"] += 1
                    continue
                yield dict(
                    source=source(path),
                    index=index,
                    hardware=device,
                    basis="scaled",
                    model=model,
                    resolution=resolution,
                    h=row["h"],
                    w=row["w"],
                    frames=row["f"],
                    batch=row["b"],
                    profiled_layers=spec["profiled_layers"],
                    layer_scale=spec["layer_scale"],
                    offload=None,
                    time_ms=row["ms_scaled"],
                    energy_j=row.get("energy_j_scaled"),
                    target_mhz=row["freq"],
                    observed_mhz=None,
                    **geometry(model, row["sp"]),
                )


def ratios(a, b):
    return a / b if positive(a) and positive(b) else None


def slopes(points, axis, keys):
    # Finite differences only between actual neighbors. Never treat Boost as 0 MHz.
    results = []
    for group in groups(points, keys):
        valid = sorted((x for x in group if positive(x[axis])), key=lambda x: x[axis])
        for a, b in zip(valid, valid[1:]):
            dx = b[axis] - a[axis]
            if dx == 0 and axis == "observed_mhz":
                continue  # Two settings delivered the same clock. No finite difference.
            require(dx > 0, f"duplicate calibration coordinate: {axis}")
            energy = (b["energy_j"] - a["energy_j"]) / dx if a["energy_j"] and b["energy_j"] else None
            results.append(
                dict(
                    start=a["id"],
                    end=b["id"],
                    delta=dx,
                    time_ms_per_unit=(b["time_ms"] - a["time_ms"]) / dx,
                    energy_j_per_unit=energy,
                )
            )
    return results


def curves(paths):
    excluded = Counter()
    points = []
    for path in paths:
        for row in curve_points(path, excluded):
            if not positive(row["energy_j"]):
                excluded["unavailable_energy_only"] += 1
                row["energy_j"] = None
            row["id"] = len(points)
            points.append(row)
    fixed = ["source", "hardware", "basis", "model", "resolution", "h", "w", "batch", "frames", "offload"]
    scaling = slopes(points, "sp", [*fixed, "method", "target_mhz"])
    frequency = slopes(points, "target_mhz", [*fixed, "method", "sp"])
    # The pilot uses one lock and Boost. Report actual sampled MHz differences
    # separately, without assigning an invented nominal frequency to Boost.
    observed = slopes([p for p in points if p["basis"] == "full"], "observed_mhz", [*fixed, "method", "sp"])
    adjacent = []
    for group in groups(points, [*fixed, "target_mhz"]):
        by_sp = {row["sp"]: row for row in group}
        for ring in group:
            if ring["r"] > 1 and (pure := by_sp.get(ring["sp"] + 1)) and pure["r"] == 1:
                adjacent.append(
                    dict(
                        ring=ring["id"],
                        ulysses=pure["id"],
                        time_ratio=ratios(ring["time_ms"], pure["time_ms"]),
                        energy_ratio=ratios(ring["energy_j"], pure["energy_j"]),
                    )
                )
    return dict(
        points=points,
        excluded=dict(excluded),
        scaling_per_sp=scaling,
        frequency_per_target_mhz=frequency,
        frequency_per_observed_mhz=observed,
        different_sp_ring_over_ulysses=adjacent,
        definitions=dict(
            start_end="point IDs; differences are (end - start) / delta",
            scaling_per_sp="dT/dSP (ms/rank), dE/dSP (J/rank) within method",
            frequency_per_target_mhz="dT/df (ms/MHz), dE/df (J/MHz), positive targets only",
            frequency_per_observed_mhz="dT/df, dE/df using mean sampled rank MHz",
            target_mhz_zero="Boost; not a numeric frequency",
            scaled="partial depth times and energy multiplied by layer_scale",
            ring_kv="r > 1, including hybrid and pure Ring",
            ulysses="r = 1, including SP 1",
        ),
    )


def dag_rows(path, cohort):
    data = json.loads(path.read_bytes())
    model, stage = data["cell_id"].split("__")
    world = data["world_size"]
    hardware = {("h100", 8): "h100_8g", ("5090", 16): "rtx5090_16g", ("h100", 16): "h100_16g"}[
        (data["device"].lower(), world)
    ]
    # Plan IDs are contiguous. Source iterations can skip a trace entry at 1080p.
    ids = data["plan_ids"]
    docs = data["doc_multisets"]
    require(
        data["n_iters"] == len(ids) == len(set(ids)) == len(docs) == 50 and all(docs),
        f"incomplete workload: {path}",
    )
    receipts = data["receipts"]
    require(receipts["completed_measured_ids"] == ids, "incomplete measured IDs")
    plans = {p["iter"]: p for p in receipts["plans"]}
    require(len(plans) == len(receipts["plans"]) and set(ids) <= plans.keys(), "ambiguous plans")
    require(
        [plans[i]["source_iter"] for i in ids] == data["iter_indices"]
        and len(set(data["iter_indices"])) == 50,
        "source trace mismatch",
    )
    tasks = [(plans[i]["source_iter"], sorted(d)) for i, d in zip(ids, docs, strict=True)]
    digest = hashlib.sha256(json.dumps(tasks, sort_keys=True).encode()).hexdigest()
    records = []
    for arm, metrics in data["arms"].items():
        times, energies = metrics["iter_ts"], metrics["iter_es"]
        require(
            arm in ARMS
            and len(times) == len(energies) == 50
            and all(map(positive, times + energies))
            and metrics["iter_FLOP_r"] == [1.0] * 50,
            "invalid measured arm",
        )
        if "iterations" in metrics:
            require([row["iter"] for row in metrics["iterations"]] == ids, "iteration order drift")
        key = "native" if arm in ("Native", "L2") else "cs"
        widths = Counter()
        ring_iters = 0
        for i in ids:
            dit = [t for t in plans[i]["arms"][key]["tasks"] if t["args"]["task_type"] == "DIT"]
            require(dit and all(t["args"]["sp"] == len(t["gpus"]) > 0 for t in dit), "missing DiT geometry")
            local = [len(t["gpus"]) for t in dit]
            widths.update(local)
            ring_iters += any(HEADS[model] % sp for sp in local)
        require(cohort != "pure" or not ring_iters, f"Ring tasks in declared pure result: {path}")
        records.append(
            dict(
                source=source(path),
                cohort=cohort,
                hardware=hardware,
                model=model,
                resolution=STAGES[stage],
                arm=arm,
                iterations=50,
                workload_sha256=digest,
                save_on_cpu=data["save_on_cpu"],
                worker=data.get("worker"),
                method="mixed_ring" if ring_iters else "ulysses",
                ring_iterations=ring_iters,
                dit_task_widths=dict(widths),
                mean_s=mean(times),
                mean_j=mean(energies),
            )
        )
    require(records, "no executed arms")
    return records


def dag_analysis(mixed, pure):
    rows = []
    for cohort, paths in [("archive", mixed), ("pure", pure)]:
        for path in paths:
            rows.extend(dag_rows(path, cohort))
    comparisons = []
    keys = ["model", "hardware", "resolution", "arm", "workload_sha256", "save_on_cpu"]
    for group in groups(rows, keys):
        for baseline in group:
            if baseline["method"] != "mixed_ring":
                continue
            for other in group:
                if other["cohort"] == "pure":
                    comparisons.append(
                        dict(
                            **{k: baseline[k] for k in keys},
                            mixed=baseline["source"],
                            pure=other["source"],
                            worker_changed=baseline["worker"] != other["worker"],
                            pure_over_mixed_time=other["mean_s"] / baseline["mean_s"],
                            pure_over_mixed_energy=other["mean_j"] / baseline["mean_j"],
                        )
                    )
    return dict(rows=rows, comparisons=comparisons)


def matched(path):
    import bench_matched_sp_ring_vs_ulysses_r104 as bench

    data = json.loads(path.read_bytes())
    require(data["schema"] == bench.SCHEMA and data["measured"] is True, "need a measured benchmark")
    world, family = data["world_size"], data["device_family"]
    require(world in (8, 16) and len(data["post_reset"]) == world, "missing reset evidence")
    require(
        family in bench.CLOCKS and (world == 16 or family == "h100") and data["pairs"],
        "invalid site or empty benchmark",
    )
    require(
        data["ring_reduction"] == "mean_of_shard_local_sdpa" and data["precision"] == "bf16",
        "wrong attention or precision",
    )
    results = []
    for pair in data["pairs"]:
        model, sp, res = pair["model"], pair["sp"], pair["resolution"]
        require(sp in bench.degrees(model, world), "unsupported SP")
        expected = bench.workload(model, res, sp)
        require(all(pair[k] == v for k, v in expected.items()), "mismatched work")
        require(pair["target_mhz"] in (0, *bench.CLOCKS[family]), "unsupported clock target")
        for rank in pair["ranks"]:
            post = data["post_reset"][rank]
            require(
                post
                and post["reset_ack"] is True
                and post["loaded_peak_mhz"] > post["highest_lock_mhz"] >= pair["target_mhz"],
                "reset failed",
            )
        arms = {a["method"]: a for a in pair["arms"]}
        require(len(pair["arms"]) == 2 and set(arms) == {"ulysses", "ring"}, "unpaired benchmark")
        for arm in arms.values():
            bench.context(pair, arm, 0, None)
            actual = bench.aggregate(arm, arm["rank_records"])
            require(all(arm[k] == v for k, v in actual.items()), "benchmark aggregate drift")
        ring, pure = arms["ring"], arms["ulysses"]
        results.append(
            dict(
                source=source(path),
                hardware=family,
                world_size=world,
                **expected,
                target_mhz=pair["target_mhz"],
                save_on_cpu=pair["save_on_cpu"],
                ring_over_ulysses_time=ring["wall_ms"] / pure["wall_ms"],
                ring_over_ulysses_energy=ring["energy_j"] / pure["energy_j"],
                arms={k: {f: v for f, v in a.items() if f != "rank_records"} for k, a in arms.items()},
            )
        )
    return results


def fmt(values):
    values = [x for x in values if x is not None]
    return f"{median(values):.3f}" if values else "缺测"


def chinese(report):
    c = report["curves"]
    points = c["points"]
    dag = report["dag"]
    lines = [
        "# 环形注意力与 Ulysses 的实测资料预览",
        "",
        "## 目前能回答什么",
        "",
        f"读到 {len(report['mixed_files'])} 份原有整轮运行结果、{len(report['pure_files'])} 份另行提供的纯 Ulysses 结果，"
        f"以及 {len(report['matched_sp'])} 组同卡数对照。每份整轮结果只统计 50 次正式迭代。",
        "",
    ]
    ring_points = [p for p in points if p["r"] > 1]
    if ring_points:
        names = "、".join(sorted({MODELS[p["model"]] for p in ring_points}))
        sizes = "、".join(map(str, sorted({p["sp"] for p in ring_points})))
        lines.append(
            f"在 {len(points)} 个可用校准点中，{len(ring_points)} 个使用环通信，涉及 {names}，每个任务用 {sizes} 张卡。"
        )
    if not dag["comparisons"]:
        lines.append("尚无同一硬件、模型、分辨率、输入批次和调度方式下可配对的两套整轮结果。缺少的一侧留空。")
    if not report["matched_sp"]:
        lines.append("尚无同卡数微基准实测，现有数据不能给出两种通信方式在相同卡数下的耗时或能耗差距。")
    lines.extend(
        [
            "",
            "## 注意力所在的视频生成模块",
            "",
            "按注意力头数和单个任务使用的卡数判断通信方式。头数能均分时使用 Ulysses，单卡也归在这一列。"
            "不能均分时，需要沿环传递键和值。这里只统计视频生成模块，排除视频编码器。",
            "",
            "全层数据来自整套网络的单次前向和反向计算。按层数换算的数据只测了部分层，"
            "将耗时和能耗按总层数与实测层数之比放大。两类数据分开统计。",
            "",
            "|硬件|模型|测量范围|分辨率|帧数范围|Ulysses 点数|含环通信点数|环通信卡数|",
            "|---|---|---|---|---|---:|---:|---|",
        ]
    )
    for group in groups(points, ["hardware", "model", "basis", "resolution"]):
        p = group[0]
        scope = (
            "全层" if p["basis"] == "full" else f"测 {p['profiled_layers']} 层，换算 {p['layer_scale']:g} 倍"
        )
        ring = [x for x in group if x["r"] > 1]
        frames = [x["frames"] for x in group]
        lines.append(
            f"|{DEVICES[p['hardware']]}|{MODELS[p['model']]}|{scope}|{p['resolution']}|{min(frames)}–{max(frames)}|"
            f"{len(group) - len(ring)}|{len(ring)}|{', '.join(map(str, sorted({x['sp'] for x in ring}))) or '无'}|"
        )
    lines.extend(
        [
            "",
            "### 相邻卡数的对照",
            "",
            "同一来源、模型、分辨率、帧数、批量、卸载设置和频率档位下，用环通信一侧的值除以多用一张卡的 Ulysses 值，"
            "再取中位数。比值大于 1 表示前者更慢或更耗电。卡数同时改变，差距不能单独归因于通信方式。",
            "",
            "|硬件|模型|分辨率|测量范围|卡数比|耗时对数|耗时比|能耗对数|能耗比|",
            "|---|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    pairs = [dict(points[x["ring"]], **x) for x in c["different_sp_ring_over_ulysses"]]
    for group in groups(pairs, ["hardware", "model", "basis", "resolution", "sp", "offload"]):
        p = group[0]
        scope = "按层数换算"
        if p["basis"] == "full":
            scope = "全层，" + ("激活值转存主机" if p["offload"] else "激活值留在显卡")
            if len(group) == 1:
                clock = f"{p['target_mhz']} 兆赫" if p["target_mhz"] else "自动加速"
                scope += f"，{p['frames']} 帧，{clock}"
        energy = [x["energy_ratio"] for x in group if x["energy_ratio"] is not None]
        lines.append(
            f"|{DEVICES[p['hardware']]}|{MODELS[p['model']]}|{p['resolution']}|{scope}|"
            f"{p['sp']} 对 {p['sp'] + 1}|{len(group)}|{fmt(x['time_ratio'] for x in group)}|{len(energy)}|{fmt(energy)}|"
        )
    lines.extend(
        [
            "",
            "### 卡数和频率的影响",
            "",
            "固定输入形状和通信方式，分别按卡数和频率排列实测点。取相邻点的差值，除以增加的卡数或兆赫数。"
            "下表给出斜率的中位数。正值表示增加卡数或升频后该项上升。自动加速没有固定频率，"
            "不当作零兆赫。全层数据另列各卡采样频率均值的差分，未把采样读数当作锁定值。"
            "如果某种通信方式只测了一个卡数，就不能估算它的卡数斜率。",
            "",
            "|硬件|模型|通信方式|变化量|耗时对数|毫秒变化|能耗对数|焦耳变化|",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for key, unit in [
        ("scaling_per_sp", "每增加一张卡"),
        ("frequency_per_target_mhz", "设定频率每升一兆赫"),
        ("frequency_per_observed_mhz", "采样频率每升一兆赫"),
    ]:
        series = [dict(points[x["start"]], **x) for x in c[key]]
        for group in groups(series, ["hardware", "model", "method", "basis"]):
            p = group[0]
            scope = "全层" if p["basis"] == "full" else "按层数换算"
            energy = [x["energy_j_per_unit"] for x in group if x["energy_j_per_unit"] is not None]
            lines.append(
                f"|{DEVICES[p['hardware']]}|{MODELS[p['model']]}（{scope}）|{'含环通信' if p['r'] > 1 else 'Ulysses'}|"
                f"{unit}|{len(group)}|{fmt(x['time_ms_per_unit'] for x in group)}|{len(energy)}|{fmt(energy)}|"
            )
    lines.extend(
        [
            "",
            f"有 {c['excluded'].get('unavailable_energy_only', 0)} 个点没有有效正能耗，只保留耗时。显存不足和无效窗口不参与计算。",
            "",
            "## 整轮运行",
            "",
            "以下是视频生成任务图回放。耗时和能耗均为每次迭代的算术平均值，能耗覆盖参与运行的整组显卡。"
            "只要一次迭代中至少有一个视频生成任务使用环通信，就计入含环次数。",
            "",
            "|硬件|模型|分辨率|调度方式|结果来源|含环次数（共 50 次）|秒|焦耳|",
            "|---|---|---|---|---|---:|---:|---:|",
        ]
    )
    for row in dag["rows"]:
        lines.append(
            f"|{DEVICES[row['hardware']]}|{MODELS[row['model']]}|{row['resolution']}|{ARMS[row['arm']]}|"
            f"{'原有运行' if row['cohort'] == 'archive' else '纯 Ulysses'}|{row['ring_iterations']}|{row['mean_s']:.3f}|{row['mean_j']:.1f}|"
        )
    if dag["comparisons"]:
        lines.extend(
            [
                "",
                "### 纯 Ulysses 除以含环运行",
                "",
                "同一组输入下，调度结果和执行程序也可能改变。以下比值反映整套运行的差异。",
                "",
            ]
        )
        for row in dag["comparisons"]:
            lines.append(
                f"- {DEVICES[row['hardware']]}，{MODELS[row['model']]}，{row['resolution']}，{ARMS[row['arm']]}，"
                f"耗时比 {row['pure_over_mixed_time']:.3f}，能耗比 {row['pure_over_mixed_energy']:.3f}。"
            )
    lines.extend(
        [
            "",
            "## 同卡数微基准",
            "",
            "两侧使用相同显卡、输入长度和层数，只比较视频生成模块的前向和反向计算。"
            "环形实现分别计算各分块的注意力，再对输出取平均。它与对整段序列统一归一化的计算存在数值差异。",
            "",
        ]
    )
    for row in report["matched_sp"]:
        clock = f"{row['target_mhz']} 兆赫" if row["target_mhz"] else "自动加速"
        lines.append(
            f"- {row['world_size']} 张 {row['hardware'].upper()} 中使用 {row['sp']} 张，{MODELS[row['model']]}，"
            f"{row['resolution']}，{row['frames']} 帧，{clock}，环形除以 Ulysses 的耗时比为 {row['ring_over_ulysses_time']:.3f}，"
            f"能耗比为 {row['ring_over_ulysses_energy']:.3f}。"
        )
    return "\n".join(lines) + "\n"


def discover(paths):
    files = set()
    for path in paths:
        require(path.exists(), f"missing input: {path}")
        files.update(p.resolve() for p in (path.rglob("result_*.json") if path.is_dir() else [path]))
    return sorted(files)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", "--out-dir", type=Path, default=OUT)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--no-defaults", action="store_true")
    for option in ("profiles", "mixed", "pure", "bench"):
        parser.add_argument("--" + option, type=Path, nargs="+", action="extend", default=[])
    args = parser.parse_args(argv)
    require(PROTECTED.isdisjoint(args.out.resolve().parts), "protected output path")
    args.out.mkdir(parents=True, exist_ok=True)
    entries = {}
    if not args.no_defaults:
        manifest = (args.out if args.write_manifest else OUT) / MANIFEST
        entries = preserve(manifest, args.write_manifest)
        args.mixed.extend(f for f in entries if f.name == "result_r75.json")
        for pattern in ("result_r75.json", "result_r102.json"):
            for path in NOTES.rglob(pattern):
                if path in entries:
                    continue
                if "pure" in str(path.relative_to(NOTES)).lower() and "ulysses" in str(path).lower():
                    args.pure.append(path)
                elif (
                    pattern == "result_r102.json"
                    and json.loads(path.read_bytes()).get("allow_ring_fallback") is False
                ):
                    args.pure.append(path)
    mixed, pure = discover(args.mixed), discover(args.pure)
    require(not set(mixed).intersection(pure), "duplicate DAG input across cohorts")
    paths = sorted(set(args.profiles or ([] if args.no_defaults else profiles())))
    report = dict(
        schema="ring-vs-ulysses-v1",
        manifest_entries=len(entries),
        mixed_files=list(map(source, mixed)),
        pure_files=list(map(source, pure)),
        sources={source(f): sha(f) for f in [*paths, *mixed, *pure, *args.bench]},
        curves=curves(paths),
        dag=dag_analysis(mixed, pure),
        matched_sp=[row for f in args.bench for row in matched(f)],
    )
    document = chinese(report)
    for name, content in [
        ("ANALYSIS.json", json.dumps(report, ensure_ascii=False, allow_nan=False) + "\n"),
        ("ANALYSIS_PREVIEW_CN.md", document),
    ]:
        target = args.out / name
        require(not target.is_symlink(), "refusing output symlink")
        target.write_text(content)
    print(
        json.dumps(
            dict(
                manifest=len(entries),
                profiles=len(paths),
                points=len(report["curves"]["points"]),
                preserved=len(mixed),
                pure=len(pure),
                dag_comparisons=len(report["dag"]["comparisons"]),
                matched_sp=len(report["matched_sp"]),
            )
        )
    )


if __name__ == "__main__":
    main()

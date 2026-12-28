#!/usr/bin/env python3
"""CPU-only R101. Build fresh paired searches, seal, then evaluate holdouts separately."""

import argparse
import json
import math
import os
import statistics
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "atc48")]
import build_arachne_insearch_topo_clock_r100 as r100  # noqa: E402
import build_arachne_3model_5090_fixed_r93 as r93  # noqa: E402

r76 = r93.r76
a, g, r37, r9, require = r100.a, r100.g, r100.r37, r100.r9, r100.require
ROOT = a.NOTES / "r101_pure_ulysses_arachne"
HW = r100.HARDWARE
INPUT = {8: r100.r95.INPUTS, 16: r100.r95.ROOT / "5090_9of9_fixed_r93/per_cell_s2"}
COG = "cogvideox_5b"
SPS = (1, 2, 3, 6)
PARTIAL_SHA = "de646b5c9b31fc093ec2bb8df2686a5c1f27f61ead89f06bc743221ea792095b"


def name(world, model, res):
    return f"{HW[world]}__{model}__{a.r45.STAGES[res][0]}"


def stage_for(world, res):
    stage = g.trace(a.core.read(g.MANIFEST), name(world, COG, res))
    return dict(stage, sps=list(SPS))


def profiles(world, res):
    if world == 8:
        return [r100.r95.PILOT]
    if res == "1080p":
        return [r93.RETRY, r76.PARTIAL]
    return [r76.PILOTS[a.RESOLUTIONS.index(res)]]


def read_rows(world, res, wanted):
    paths = profiles(world, res)
    if len(paths) == 1:
        return r100.read_knots(paths[0], world, wanted)
    # The R53 stream stopped on a resident DiT OOM. Its complete VAE slice
    # has the same no-grad contract as the retry. No resident DiT is eligible.
    retry, partial = paths
    data = r100.read_knots(retry, world, {k for k in wanted if k[4] == "DIT"})
    require(g.digest(partial) == PARTIAL_SHA, "R53 partial drift")
    tags = a.r45.mode_tags(r37.mode(world), "VAE", True)
    with partial.open() as stream:
        header = json.loads(next(stream))
        require(
            header["contract_sha256"] == r100.PIN
            and header["tags"]["VAE"] == tags
            and header["manifest_sha256"] == g.digest(g.MANIFEST),
            "R53 VAE contract",
        )
        for row in map(json.loads, stream):
            if row["kind"] == "run_end":
                require(row["reset_ack"] is True, "missing R53 reset")
                break
            key = r76.key(row)
            if key in wanted and key[4] == "VAE":
                require(
                    key not in data
                    and row["world"] == world
                    and row["hardware"] == HW[world]
                    and all(row[k] == v for k, v in tags.items()),
                    "invalid R53 VAE",
                )
                data[key] = g.measurement(row)
    require(data.keys() == wanted, "missing R53 VAE")
    return data


def anchors(stage, res):
    world = stage["world_size"]
    design = a.anchor_design(stage, res)
    require(stage["sps"] == list(SPS) and design["primary_sp"] == 3, "wrong SP domain")
    peak = r37.GRIDS[world][0]
    for arm, n in [("baseline", 6), ("cs", 7)]:
        keys = design[arm]
        require(
            Counter(k[4] for k in keys) == {"DIT": n, "VAE": n} and {k[7] for k in keys} == set(SPS),
            "anchor budget",
        )
        locked = {(k[4], k[6], k[7], k[8]) for k in keys if k[8] != peak}
        expected = {(op, design["cs_frames"][1], 3, r37.grid(world, op)[-1]) for op in ("DIT", "VAE")}
        require(locked == (expected if arm == "cs" else set()), "wrong low-clock anchors")
    wanted = set(design["baseline"] + design["cs"])
    require(all(k[6] not in design["held_frames"] for k in wanted), "holdout leakage")
    rows = read_rows(world, res, wanted)
    return tuple({k: rows[k] for k in design[arm]} for arm in ("baseline", "cs"))


def fit(stage, res):
    baseline, train = anchors(stage, res)
    blind = sorted(
        (op, b, f, h, w, sp, g.totals(parts["steady"])["ms"])
        for (_, _, h, w, op, b, f, sp, _), parts in baseline.items()
    )
    return a.sparse.fit_native(blind), r100.Physics(train, stage["world_size"])


def verify(bundle, world, model, res):
    # R76's private copy supplies the missing W16 Wan factory only.
    api = r76.adapter() if world == 16 and model == r76.WAN else a
    stage = bundle["stage"]
    require(stage["stage"] == name(world, model, res).split("__", 1)[1], "wrong stage")
    if model == COG:
        require(stage == stage_for(world, res), "Cog stage drift")
        offload = world == 16 and res == "1080p"
        require(bundle["save_on_cpu"] is offload and bundle["cpu_offload"] is offload, "offload drift")
    config, pairs = api.d.preflight(bundle, world, 10, 50)
    audit = api.r9.audit(config, bundle["receipts"])
    heads = r9.MODELS[model][1]
    require(all(math.gcd(heads, sp) == sp for sp in stage["sps"]), "impure menu")
    tasks = nat_nz = 0
    for _, pair in pairs:
        native, cs = (pair["arms"][arm] for arm in r9.ARMS)
        if model == COG:
            same = r9.placement_hash(native["tasks"]) == r9.placement_hash(cs["tasks"])
            require((cs["selected_seed"] is None) == same, "CS seed mismatch")
        for arm in (native, cs):
            for task in arm["tasks"]:
                sp = task["args"]["sp"]
                require(sp == len(task["gpus"]) and math.gcd(heads, sp) == sp, "Ring task")
                tasks += 1
                nat_nz += arm is native and task["args"]["target_sm_mhz"] != 0
    require(audit["FLOP_r"] == "1.0000" and nat_nz == 0 and len(pairs) == 60, "D46 audit")
    return dict(audit, tasks=tasks, nat_nz=nat_nz)


def build_cell(job):
    world, res, dest = job
    os.environ["GA_NUM_CORES"] = os.environ["OMP_NUM_THREADS"] = "1"
    stage = stage_for(world, res)
    scheduler, _, _ = a.sparse.upstream()
    native, physics = fit(stage, res)
    prices = a.price_function(stage, native, physics)
    config = a.d.config_for(stage)
    g.check_native(config, prices)
    capture = r100.Capture(scheduler)
    print("search", dest.name, flush=True)
    with chdir(a.sparse.UPSTREAM), g.cache_fitness(scheduler):
        bundle = g.planner.plan(stage, config, capture, prices)
    offload = world == 16 and res == "1080p"
    bundle.update(status="READY", save_on_cpu=offload, cpu_offload=offload)
    for pair in bundle["receipts"]["plans"]:
        r100.select(pair, capture.placements, physics)
    audit = verify(bundle, world, COG, res)
    r100.save(
        dest, (json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    )
    print(dest.name, audit, flush=True)


def build(root, workers):
    require(r37.fingerprint() == r100.PIN, "R37 drift")
    os.environ["GA_NUM_CORES"] = os.environ["OMP_NUM_THREADS"] = "1"
    jobs = []
    for world in HW:
        folder = root / HW[world] / "per_cell_s2"
        folder.mkdir(parents=True, exist_ok=True)
        for res in a.RESOLUTIONS:
            jobs.append((world, res, folder / (name(world, COG, res) + ".json")))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(build_cell, jobs))


def checksum(folder, files):
    return "".join(f"{g.digest(folder / f)}  {f}\n" for f in sorted(files)).encode()


def folder_for(root, world):
    return root / HW[world] / "per_cell_s2"


def cell_files(world):
    for model in a.MODELS:
        for res in a.RESOLUTIONS:
            yield model, res, name(world, model, res) + ".json"


def seal(root):
    for world in HW:
        folder = folder_for(root, world)
        for model, res, file in cell_files(world):
            if model != COG:
                r100.save(folder / file, (INPUT[world] / file).read_bytes())
            verify(a.core.read(folder / file), world, model, res)
        r100.save(folder / "SHA256SUMS", checksum(folder, [f for _, _, f in cell_files(world)]))


def wan_receipts(folder):
    import merge_arachne_v5_gate_r88 as gate

    parent = r100.r95.PILOT.parent
    require(
        g.digest(parent / "plans.json") == gate.load(parent / "summary.json")["plans_sha256"],
        "R76 parent drift",
    )
    plans = gate.load(parent / "plans.json")["cells"]
    results = {}
    for res in a.RESOLUTIONS:
        key = name(8, r76.WAN, res)
        cell = gate.read_cell(gate.LIVE / key, plans[key], folder, 8)
        require(
            set(cell["receipts"]) == set(gate.BLOCKS) and set(cell["arms"]) == set(gate.LABELS),
            "incomplete Wan receipt",
        )
        results[key] = {block: info["sha256"] for block, info in cell["receipts"].items()}
    return results


def holdouts(stage, res):
    world = stage["world_size"]
    design = a.anchor_design(stage, res)
    # No offloaded, held-out DiT at 1080p on W16. Never fill it from the
    # resident pilot. The matched VAE still has an independent F45 window.
    wanted = {
        k
        for k in r37.all_keys(stage)
        if k[6] in design["held_frames"]
        and k[7] == 3
        and k[-1] == r37.GRIDS[world][0]
        and not (world == 16 and res == "1080p" and k[4] == "DIT")
    }
    require(wanted and wanted.isdisjoint(design["baseline"] + design["cs"]), "overlapping validation")
    return read_rows(world, res, wanted)


def workload(stage):
    rows = stage["iters"][10:]
    clips = Counter((b, f, row["h"], row["w"]) for row in rows for b, f in row["clips"])
    tokens = sorted(
        ((f + 3) // 4) * (h // 16) * (w // 16)
        for (b, f, h, w), count in clips.items()
        for _ in range(b * count)
    )
    avg = statistics.mean(tokens)
    return dict(
        shapes={"x".join(map(str, k)): v for k, v in clips.items()},
        tokens=dict(
            n=len(tokens),
            min=min(tokens),
            p50=statistics.median(tokens),
            mean=avg,
            p90=tokens[math.ceil(0.9 * len(tokens)) - 1],
            max=max(tokens),
            skew=max(tokens) / min(tokens),
            cv=statistics.pstdev(tokens) / avg,
        ),
    )


def evaluate(bundle, res):
    stage = bundle["stage"]
    world = stage["world_size"]
    native, physics = fit(stage, res)
    prices = a.price_function(stage, native, physics)
    forecasts, counts = [], Counter()
    config = a.d.config_for(stage)
    for i, (row, pair) in enumerate(zip(config["plans"], bundle["receipts"]["plans"], strict=True)):
        genes, _ = prices(row)
        for arm in r9.ARMS:
            require(pair["arms"][arm]["tasks_in"] == genes[arm], "sparse GA input drift")
        if i < 10:
            continue
        base, cs = (pair["arms"][arm]["tasks"] for arm in r9.ARMS)
        counts["changed"] += r9.placement_hash(cs) != r9.placement_hash(base)
        counts["locked"] += sum(t["args"]["target_sm_mhz"] != 0 for t in cs)
        scores = [a.materialize(tasks, physics, world)["forecast"] for tasks in (base, cs)]
        require(a.core.weak(scores[1], scores[0]), "forecast regression")
        forecasts.append([[s[k] for k in a.core.METRICS] for s in scores])
    held = holdouts(stage, res)
    errors = []
    for k, parts in sorted(held.items()):
        obs = g.totals(parts["steady"])
        pred = physics.predict(k)
        errors.append(
            dict(
                op=k[4],
                frames=k[6],
                actual_ms=obs["ms"],
                actual_j=obs["energy_j"],
                native_ms=a.native_predict(native, k),
                cs_ms=pred["ms"],
                cs_j=pred["energy_j"],
            )
        )
    totals = [[math.fsum(row[arm][j] for row in forecasts) for j in range(3)] for arm in range(2)]
    return dict(
        workload=workload(stage),
        counts=counts,
        held=errors,
        cs_mape_pct=r100.errors(held, physics),
        native_time_mape_pct=100
        * math.fsum(abs(e["native_ms"] / e["actual_ms"] - 1) for e in errors)
        / len(errors),
        delta_pct=r100.delta(forecasts),
        totals=totals,
        clock={
            f"{op}/{phase}": [alpha, gamma] for (op, phase), (_, _, alpha, gamma) in physics.fits.items()
        },
    )


def check(root):
    import split_arachne_s2_per_cell_r83 as split

    require(r37.fingerprint() == r100.PIN, "R37 drift")
    report = dict(r37=r100.PIN, seeds=r9.SEEDS, profiles={}, cells={}, cog={}, manifests={})
    modules = (r100, r93, r76, a, a.d, a.sparse, a.core, g, g.planner, r9, r37, split)
    report["sources"] = {Path(m.__file__).name: g.digest(Path(m.__file__)) for m in modules}
    report["sources"].update(a.sparse.UPSTREAM_SHA)
    report["sources"]["trace_manifest"] = g.digest(g.MANIFEST)
    for world in HW:
        folder = folder_for(root, world)
        files = [f for _, _, f in cell_files(world)]
        require({p.name for p in folder.glob("*.json")} == set(files), "incomplete matrix")
        require((folder / "SHA256SUMS").read_bytes() == checksum(folder, files), "checksum drift")
        report["manifests"][HW[world]] = g.digest(folder / "SHA256SUMS")
        for model, res, file in cell_files(world):
            path = folder / file
            if model != COG:
                require(path.read_bytes() == (INPUT[world] / file).read_bytes(), "copied cell drift")
            audit = verify(a.core.read(path), world, model, res)
            offload = world == 16 and r76.offload(model, res)
            audit["replay"] = split.validate(path, world, offload)
            report["cells"][path.stem] = audit
    report["wan_r88"] = wan_receipts(folder_for(root, 8))
    # Only after all 18 frozen cells and both manifests passed verification.
    a.sparse.upstream()
    for world in HW:
        for res in a.RESOLUTIONS:
            for path in profiles(world, res):
                report["profiles"][str(path.relative_to(a.NOTES))] = g.digest(path)
            key = name(world, COG, res)
            bundle = a.core.read(folder_for(root, world) / (key + ".json"))
            report["cog"][key] = evaluate(bundle, res)
    return report


def markdown(report):
    lines = [
        "# R101 · Pure Ulysses Arachne",
        "",
        "Exploratory CPU build. All changes below are **[C] forecasts** for Stage 2 relative to Native. "
        "No new profiling or hardware execution. Negative values indicate reductions.",
        "",
        "## CogVideoX-5B",
        "",
        "| Platform | Tape | Held n | Native T MAPE | CS T / E MAPE | Changed | Locked tasks | ΔT | ΔE | ΔB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for world, label in [(8, "8×H100"), (16, "16×5090")]:
        for res in a.RESOLUTIONS:
            stats = report["cog"][name(world, COG, res)]
            count = stats["counts"]
            held = str(len(stats["held"])) + (" VAE only" if len(stats["held"]) == 1 else "")
            t, e = stats["cs_mape_pct"]
            dt, de, db = stats["delta_pct"]
            lines.append(
                f"| {label} | {res} | {held} | {stats['native_time_mape_pct']:.2f}% | "
                f"{t:.2f}% / {e:.2f}% | {count['changed']}/50 | {count['locked']}/400 | "
                f"{dt:+.2f}% | {de:+.2f}% | {db:+.2f}% |"
            )
    tasks = sum(x["tasks"] for x in report["cells"].values())
    lines += [
        "",
        "MAPE averages absolute percentage errors over disjoint steady SP3 Boost windows "
        "(DiT and VAE at F97, F81/105 and F45 respectively). The 5090 offload retry has no held-out "
        "1080p DiT. Its VAE comes from the reset-acknowledged partial R53 pilot. The R93 150/150 "
        "inventory spans multiple files. `report.json` lists exact inputs, hashes and individual predictions.",
        "",
        "After 10 warmups, changed counts compare placement hashes across 50 plans. Locks count nonzero "
        "CS targets across all 400 tasks. Each delta is 100 × (ΣCS / ΣNative − 1) for wall time, "
        "energy including idle, or bubble GPU-seconds. Both arms use the same inclusive CS DAG scorer. "
        "`report.json` gives totals in ms, J and GPU·s, clip counts by B×F×H×W and per-video latent token statistics.",
        "",
        "## Build and checks",
        "",
        "D46 DP4 traces, full 42-layer BF16 CogVideoX (48 × 64, hidden 3072), per-block recomputation, "
        "no-grad VAE. Both arms use SP 1/2/3/6 and eight upstream GA v2 seeds (101, 211, 307, 409, "
        "521, 631, 743, 857). Native minimizes the GA objective using 12 Boost anchors. R100 scores "
        "all eight CS trials using 7 DiT and 7 VAE anchors, inclusive timings, separate linear and attention "
        "terms and matched middle-frame SP3 clock responses. Holdouts are decoded after sealing.",
        "",
        f"All {tasks:,} tasks across 18 cells, 60 plans and two arms satisfy r=1. D46 preflight, "
        "equal-seed audit and R83 dry packaging passed with FLOP_r=1.0000 and zero Native locks. "
        "Wan and Hunyuan match the R76/R93 sources byte for byte. W16 Wan uses R76’s private contract "
        "adapter. R88 validated both blocks of all three existing H100 Wan receipts. For 5090 pass "
        "`--save-on-cpu` for Hunyuan and CogVideoX 1080p, as recorded in each cell’s `replay.save_on_cpu`.",
        "",
        "Each `per_cell_s2/SHA256SUMS` covers nine JSON bundles. Manifest SHA-256 values follow.",
        "",
        *(f"- `{key}` `{digest}`" for key, digest in report["manifests"].items()),
        "",
        "From the repository root, use a fresh `--out` directory to rebuild. `--check` verifies the shipped files.",
        "",
        "```bash",
        "export GA_NUM_CORES=1 OMP_NUM_THREADS=1",
        "s=papers/atc_clockstrider/scripts",
        "p=~/.venvs/svc/bin/python",
        "b=$s/atc47/build_arachne_pure_ulysses_r101.py",
        '"$p" -B "$b" --workers 3 --out "$(mktemp -d)"',
        '"$p" -B "$b" --check',
        'bash "$s/common/launch_16h100_paired_pure_ulysses_r101.sh" --dry-run',
        "```",
        "",
        "The 16×H100 R98 wrapper covers three 720p tapes at caps 8 and 16. It retains measured release gates, "
        "IB and forced bond0 TCP, the strict 72 GiB/rank limit and `node_gg_guard.py`. Only CPU descriptors "
        "and admission were checked. Actual memory use and transport await hardware validation.",
    ]
    return ("\n".join(lines) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--assemble", action="store_true", help="seal already searched Cog bundles")
    mode.add_argument("--check", action="store_true", help="recompute checks and metrics read-only")
    args = parser.parse_args()
    root = args.out.resolve()
    os.environ["GA_NUM_CORES"] = os.environ["OMP_NUM_THREADS"] = "1"
    if not args.check:
        if not args.assemble:
            build(root, args.workers)
        seal(root)
    report = check(root)
    raw = (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    for file, content in [("report.json", raw), ("README.md", markdown(report))]:
        if args.check:
            require((root / file).read_bytes() == content, f"{file} drift")
        else:
            r100.save(root / file, content)
    print(
        json.dumps(
            dict(
                manifests=report["manifests"],
                wan_r88=len(report["wan_r88"]),
                tasks=sum(x["tasks"] for x in report["cells"].values()),
            )
        )
    )


if __name__ == "__main__":
    main()

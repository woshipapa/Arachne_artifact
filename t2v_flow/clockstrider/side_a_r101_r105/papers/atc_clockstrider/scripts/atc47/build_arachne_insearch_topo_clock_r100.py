#!/usr/bin/env python3
"""CPU-only R100 sparse Arachne search. Run --diagnose separately on frozen bundles."""

import argparse
import json
import math
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import chdir
from functools import lru_cache
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_arachne_topology_guard_r95 as r95  # noqa: E402

a = r95.r72
g, r9, r37, require = a.g, a.r9, a.r37, a.core.require
PIN = "11489c082f920c50798d11a36b346de778bf5841505d9b502250e0f0c31a35fb"
ROOT = a.NOTES / "r100_cogvideox_insearch_accel"
HARDWARE = {8: "h100_8g", 16: "rtx5090_16g"}


def boost_features(key, world):
    model, _, h, w, op, b, f, sp, _ = key
    if op == "VAE":
        return a.feature(key[:-1] + (r37.GRIDS[world][0],), world)
    layers, heads, dim = r9.MODELS[model]
    width = heads * dim
    tokens = ((f + 3) // 4) * (h // 16) * (w // 16)
    local = b * math.ceil(tokens / sp)
    u = math.gcd(heads, sp)
    r = sp // u
    flops_lin = 4 * layers * local * 24 * width**2
    flops_attn = 4 * layers * local * 4 * width * tokens
    hbm = 2 * layers * (12 * width**2 + 32 * local * width)
    bytes_ulysses = 2 * layers * 12 * local * width * (u - 1) / u
    bytes_ring = 2 * layers * 4 * local * width * (r - 1)
    return (
        1.0,
        flops_lin / 989e9,
        flops_attn / 989e9,
        hbm / 3.35e9,
        bytes_ulysses / 450e6,
        bytes_ring / 450e6,
    )


def power_features(terms):
    # R72 component shares at Boost, grouping both compute and both link terms.
    total = math.fsum(terms)
    require(total > 0, "nonpositive time")
    if len(terms) == 6:
        _, linear, attention, memory, ulysses, ring = terms
        return 1.0, (linear + attention) / total, memory / total, (ulysses + ring) / total
    return 1.0, *(x / total for x in terms[1:])


def elasticity(high, low, peak, mhz):
    alpha = (low["ms"] / high["ms"] - 1) / (peak / mhz - 1)
    ratio = (low["energy_j"] / low["ms"]) / (high["energy_j"] / high["ms"])
    return min(1.0, max(0.15, alpha)), math.log(ratio) / math.log(mhz / peak)


class Physics:
    def __init__(self, train, world):
        self.world = world
        (self.model,) = {k[0] for k in train}
        boost = r37.GRIDS[world][0]
        self.peak = boost or 2850
        self.tdp = 700.0 if world == 8 else 575.0
        self.fits = {}
        for op in ("DIT", "VAE"):
            keys = [k for k in train if k[4] == op and k[-1] == boost]
            (low,) = [k for k in train if k[4] == op and k[-1] != boost]
            high = low[:-1] + (boost,)
            require(high in keys and low[-1] == r37.grid(world, op)[-1], "unmatched low knot")
            features = [boost_features(k, world) for k in keys]
            for phase in train[high]:
                obs = [g.totals(train[k][phase]) for k in keys]
                timing = a.sparse._regress(features, [p["ms"] for p in obs])
                watts = [1000 * p["energy_j"] / (p["ms"] * k[7]) for k, p in zip(keys, obs, strict=True)]
                power = a.sparse._regress([power_features(timing * x) for x in features], watts)
                alpha, gamma = elasticity(
                    g.totals(train[high][phase]), g.totals(train[low][phase]), self.peak, low[-1]
                )
                self.fits[op, phase] = timing, power, alpha, gamma
        self.predict = lru_cache(None)(self.predict)

    def predict(self, key):
        freq = key[-1] or self.peak
        x = boost_features(key, self.world)
        parts = {}
        for (op, phase), (timing, power, alpha, gamma) in self.fits.items():
            if op != key[4]:
                continue
            terms = timing * x
            ms = math.fsum(terms) * (1 + alpha * (self.peak / freq - 1))
            ratio = min(1.0, max(0.35, (freq / self.peak) ** gamma))
            watts = min(self.tdp, math.fsum(power * power_features(terms)) * ratio)
            require(ms > 0 and watts > 0, "nonpositive prediction")
            parts[phase] = dict(inclusive_ms=ms, energy_j=ms * watts * key[7] / 1000)
        return dict(parts=parts, provenance="r100_sparse", **g.totals(parts["steady"]))

    def idle(self):
        watts = min(self.tdp, mean(float(p[0]) for _, p, _, _ in self.fits.values()))
        return {f: watts for f in r37.GRIDS[self.world]}


def read_knots(path, world, wanted):
    """Only requested keys can reach the window decoder, even in a dense stream."""
    data = {}
    with path.open() as stream:
        header = json.loads(next(stream))
        require(
            header["world"] == world
            and header["hardware"] == HARDWARE[world]
            and header["design"] == "pilot"
            and header["contract_sha256"] == PIN
            and header["manifest_sha256"] == g.digest(g.MANIFEST)
            and header["gradient_policy"] == "R16",
            "wrong pilot or contract",
        )
        for row in map(json.loads, stream):
            if row["kind"] == "run_end":
                require(
                    row["reset_ack"] is True and row["complete"] is True and not stream.read().strip(),
                    "incomplete pilot",
                )
                break
            key = tuple(row[k] for k in a.r45.KEY)
            if key not in wanted:
                continue
            tags = header["tags"][key[4]]
            offload = world == 16 and (key[0] == "hunyuan_60l" or key[:2] == ("cogvideox_5b", "1080p"))
            require(
                key not in data
                and row["world"] == world
                and row["hardware"] == HARDWARE[world]
                and tags == a.r45.mode_tags(r37.mode(world), key[4], offload)
                and all(row[k] == v for k, v in tags.items())
                and row["target_mhz"] == a.d.target(world, key[-1])
                and row["gradient_offload"] is (key[4] == "DIT" and a.r45.gradient_offload(world, key[0])),
                f"invalid or duplicate pilot key {key}",
            )
            data[key] = g.measurement(row)
        else:
            raise ValueError("missing reset receipt")
    require(data.keys() == wanted, f"missing knots {sorted(wanted - data.keys())}")
    return data


def anchors(path, stage, resolution):
    design = a.anchor_design(stage, resolution)
    world = stage["world_size"]
    per_op = 7 if stage["stage"].startswith("hunyuan_60l__") else 8
    require(Counter(k[4] for k in design["cs"]) == {"DIT": per_op, "VAE": per_op}, "sparse budget")
    require(all(k[-1] == r37.GRIDS[world][0] for k in design["baseline"]), "locked baseline")
    keys = set(design["baseline"]) | set(design["cs"])
    require(all(k[6] not in design["held_frames"] for k in keys), "validation leakage")
    rows = read_knots(path, world, keys)
    return tuple({k: rows[k] for k in design[arm]} for arm in ("baseline", "cs"))


class Capture:
    """Observe conversions already made by search_receipt. Leave the GA untouched."""

    def __init__(self, scheduler):
        self.genetic_algorithm_schedule_v2 = scheduler.genetic_algorithm_schedule_v2
        self.convert = scheduler.trace_to_yaml_with_correct_deps
        self.placements = {}

    def trace_to_yaml_with_correct_deps(self, trace):
        tasks = self.convert(trace)
        self.placements[r9.placement_hash(tasks)] = r95.boost(tasks)
        return tasks


def degrees(tasks, heads):
    return {
        t["name"].rsplit("_DIT_g", 1)[0]: len(t["gpus"]) // math.gcd(heads, len(t["gpus"]))
        for t in tasks
        if t["args"]["task_type"] == "DIT"
    }


def monotone(base, proposal, heads):
    # Use the unconditional per-clip branch: r>1 -> 1 is already a decrease.
    # Even a strict active-J and wall-time win cannot hide a ring swap.
    before, after = degrees(base, heads), degrees(proposal, heads)
    require(before.keys() == after.keys(), "DiT clip mismatch")
    return all(after[clip] <= r for clip, r in before.items())


def select(pair, placements, physics):
    world, heads = physics.world, r9.MODELS[physics.model][1]
    native, cs = (pair["arms"][arm] for arm in r9.ARMS)
    base = a.materialize(native["tasks"], physics, world)
    # Score all eligible seeds before reducing to the best Boost placement.
    menu = []
    for trial in cs["trials"]:
        tasks = placements[trial["placement_sha256"]]
        if monotone(base["tasks"], tasks, heads):
            menu.append((trial["seed"], a.materialize(tasks, physics, world)))
    weak = [(seed, p) for seed, p in menu if a.core.weak(p["forecast"], base["forecast"])]
    seed, best = min(
        weak or menu,
        key=lambda item: tuple(item[1]["forecast"][k] for k in a.core.METRICS),
        default=(None, base),
    )
    chosen, _ = a.core.select(base, [base, best], a.joint_candidates(base, best, physics, world))
    tasks = chosen["Stage2_JointDVFS"]["tasks"]
    cs["tasks"] = tasks
    cs["selected_seed"] = None if r9.placement_hash(tasks) == r9.placement_hash(base["tasks"]) else seed


def verify(bundle, reference=None):
    stage = bundle["stage"]
    config, pairs = a.d.preflight(bundle, stage["world_size"])
    audit = r9.audit(config, bundle["receipts"])
    require(audit["FLOP_r"] == "1.0000", "work mismatch")
    heads = r9.MODELS[stage["stage"].split("__")[0]][1]
    if reference is not None:
        require(
            reference["stage"] == stage and len(reference["receipts"]["plans"]) == len(pairs),
            "reference stage drift",
        )
    for i, (_, pair) in enumerate(pairs):
        native, cs = (pair["arms"][arm] for arm in r9.ARMS)
        if reference is not None:
            original = reference["receipts"]["plans"][i]["arms"]["native"]
            for field in ("tasks_in", "trials", "selected_seed", "tasks"):
                require(native[field] == original[field], f"Native {field} drift at {i}")
            require(
                r9.placement_hash(native["tasks"]) == r9.placement_hash(original["tasks"]),
                "Native hash drift",
            )
        same = r9.placement_hash(native["tasks"]) == r9.placement_hash(cs["tasks"])
        require(
            (cs["selected_seed"] is None) == same and monotone(native["tasks"], cs["tasks"], heads),
            "selection drift",
        )
    audit["nat_nz"] = sum(
        t["args"]["target_sm_mhz"] != 0 for _, pair in pairs for t in pair["arms"]["native"]["tasks"]
    )
    audit["native_matches"] = len(pairs) if reference is not None else None
    return audit


def build_cell(job):
    name, resolution, path = job
    stage = g.trace(a.core.read(g.MANIFEST), name)
    world = stage["world_size"]
    baseline, train = anchors(path, stage, resolution)
    os.environ["GA_NUM_CORES"] = "1"  # R76 serial fitness cache; parallelize only across cells.
    scheduler, _, _ = a.sparse.upstream()
    blind = sorted(
        (op, b, f, h, w, sp, g.totals(parts["steady"])["ms"])
        for (_, _, h, w, op, b, f, sp, _), parts in baseline.items()
    )
    native = a.sparse.fit_native(blind)
    physics = Physics(train, world)
    prices = a.price_function(stage, native, physics)
    config = a.d.config_for(stage)
    g.check_native(config, prices)
    capture = Capture(scheduler)
    print(name, "paired search", flush=True)
    with chdir(a.sparse.UPSTREAM), g.cache_fitness(scheduler):
        bundle = g.planner.plan(stage, config, capture, prices)
    bundle["status"] = "READY"
    for pair in bundle["receipts"]["plans"]:
        select(pair, capture.placements, physics)
    ref = a.core.read(r95.INPUTS / f"{name}.json") if world == 8 else None
    print(name, verify(bundle, ref), flush=True)
    return bundle


def save(path, raw):
    if path.exists():
        require(path.read_bytes() == raw, f"different output exists at {path}")
    else:
        with path.open("xb") as stream:
            stream.write(raw)


def action(tasks):
    return r9.placement_hash(tasks), tuple(t["args"]["target_sm_mhz"] for t in tasks)


def matched_arm(tasks, native, original):
    # Native substitutions have exactly zero delta. Never transfer an observation
    # to another seed's DAG or to the same DAG with different clock requests.
    key = action(tasks)
    for arm, other in [("Native", native), ("L1+L2", original), ("L1", r95.boost(original))]:
        if key == action(other):
            return arm
    return None


def replay(name, ref):
    import merge_arachne_v5_gate_r88 as gate
    import diag_arachne_contention_r91 as prior

    (path,) = (gate.LIVE / name / "4arm").glob("r75-arachne-*/result_r75.json")
    doc = gate.load(path)
    config = a.d.config_for(ref["stage"])
    plan = dict(rows=[dict(source=row) for row in config["plans"]])
    gate.validate_doc(doc, ref, plan, "4arm")
    metrics = {}
    for arm in ("Native", "L1", "L1+L2"):
        gate.arm_vectors(doc["arms"][arm], arm, plan, ref)
        metrics[arm] = [prior.totals(obs) for obs in doc["arms"][arm]["iterations"]]
    return metrics, g.digest(path)


def errors(held, physics):
    samples = []
    for key, parts in held.items():
        actual = g.totals(parts["steady"])
        estimate = physics.predict(key)
        samples.append([100 * abs(estimate[k] / actual[k] - 1) for k in ("ms", "energy_j")])
    return [mean(col) for col in zip(*samples, strict=True)]


def delta(pairs):
    if not pairs:
        return None
    return [
        100 * (math.fsum(x[i] for _, x in pairs) / math.fsum(b[i] for b, _ in pairs) - 1) for i in range(3)
    ]


def compare(job, bundle):
    name, resolution, path = job
    stage = bundle["stage"]
    ref = a.core.read(r95.INPUTS / f"{name}.json")
    audit = verify(bundle, ref)
    _, train = anchors(path, stage, resolution)
    original = a.Physics(train, 8)
    original.model = name.split("__")[1]
    guarded, _ = r95.guard(ref, original)
    upgraded = Physics(train, 8)
    design = a.anchor_design(stage, resolution)
    held_keys = {
        k
        for k in r37.all_keys(stage)
        if k[6] in design["held_frames"] and k[7] == design["primary_sp"] and k[-1] == r37.GRIDS[8][0]
    }
    held = read_knots(path, 8, held_keys)
    obs, result_hash = replay(name, ref)
    clips = Counter(tuple(q) for row in stage["iters"][10:] for q in row["clips"])
    stats = dict(
        audit=audit,
        held=len(held),
        held_frames=design["held_frames"],
        hw=[stage["iters"][0]["h"], stage["iters"][0]["w"]],
        clips={f"{bs}x{f}": count for (bs, f), count in sorted(clips.items())},
        replay_sha256=result_hash,
        profile_sha256=g.digest(path),
        reference_sha256=g.digest(r95.INPUTS / f"{name}.json"),
        clock={
            f"{op}/{phase}": [alpha, gamma] for (op, phase), (_, _, alpha, gamma) in upgraded.fits.items()
        },
        methods={},
    )
    for label, source, physics in [
        ("R72", ref, original),
        ("R95", guarded, original),
        ("R100", bundle, upgraded),
    ]:
        forecast, common, matched = [], [], []
        counts = Counter()
        matches = Counter()
        for i, pair in enumerate(source["receipts"]["plans"][10:]):
            base, tasks = (pair["arms"][arm]["tasks"] for arm in r9.ARMS)
            proposed = ref["receipts"]["plans"][10 + i]["arms"]["cs"]["tasks"]
            counts["changed"] += r9.placement_hash(tasks) != r9.placement_hash(base)
            counts["same_r72"] += r9.placement_hash(tasks) == r9.placement_hash(proposed)
            counts["locked"] += sum(t["args"]["target_sm_mhz"] != 0 for t in tasks)
            counts["sp5"] += sum(t["args"]["task_type"] == "DIT" and len(t["gpus"]) == 5 for t in tasks)
            counts["native_sp5"] += sum(
                t["args"]["task_type"] == "DIT" and len(t["gpus"]) == 5 for t in base
            )
            for estimator, table in ((physics, forecast), (upgraded, common)):
                scores = [a.materialize(group, estimator, 8)["forecast"] for group in (base, tasks)]
                table.append([[s[k] for k in a.core.METRICS] for s in scores])
            arm = "L1+L2" if label == "R72" else matched_arm(tasks, base, proposed)
            if arm:
                matches[arm] += 1
                matched.append((obs["Native"][i], obs[arm][i]))
        by_op = {
            op: errors({k: v for k, v in held.items() if k[4] == op}, physics) for op in ("DIT", "VAE")
        }
        stats["methods"][label] = dict(
            counts=counts,
            matches=matches,
            mape=errors(held, physics),
            by_op=by_op,
            forecast=delta(forecast),
            common=delta(common),
            retrospective=delta(matched),
        )
    return stats


def markdown(report):
    def fmt(values):
        return " / ".join(f"{x:+.2f}" for x in values) if values else "—"

    lines = [
        "# R100 · CogVideoX-5B · 8×H100 CPU diagnostics",
        "",
        "Un-audited **[C]** forecasts, not new hardware measurements. All plan counts exclude 10 warmups. "
        "Each cell has 50 source iterations × 4 clips, hence 200 DiT and 200 VAE tasks. "
        "R72 is the R76 Stage 2 replay bundle. R95 applies its post-hoc topology filter to that bundle; "
        "R100 feeds split-compute and mesh prices into the same upstream GA, then evaluates eligible seeds and the R72 joint clock menu.",
        "",
        "## Held-out error and selected actions",
        "",
        "MAPE (%) = mean absolute relative error per held-out primary-SP Boost knot, steady phase, evaluated after sealing. "
        "T/E means inclusive time and gang energy. R95 has no refit. Keep/change compares the ordered placement to Native, "
        "ignoring clocks; same R72 counts matches to the original CS placement. SP5 is DiT only; locks count requested nonzero targets.",
        "",
        "| Resolution | Method | n | T/E MAPE | DiT T/E | VAE T/E | SP5 Native→CS | Keep/change | Same R72 | Locks |",
        "|---|---|---:|---|---|---|---|---|---:|---:|",
    ]
    forecast = [
        "## Forecast vs Native [C]",
        "",
        "ΔT / ΔE / ΔB (%) = 100 × (sum CS / sum Native − 1) for DAG wall time, joules including idle, and bubble GPU-seconds. "
        "Negative is lower. Own fit uses R72 for R72/R95 and R100 for R100. Common fit rescores all actions with R100. "
        "No switch overhead or online feedback is modeled.",
        "",
        "| Resolution | Method | Own fit ΔT / ΔE / ΔB | Common fit ΔT / ΔE / ΔB |",
        "|---|---|---|---|",
    ]
    retro = [
        "## Retrospective on recorded actions only",
        "",
        "R72 uses the recorded open arm on all iterations. For R95/R100 match the same source iteration, ordered ranks, edges, "
        "producers and requested clocks against Native first (substitution, zero delta), then open L1+L2 or unlocked L1. "
        "The denominator is Native on **only** those matched iterations. No timing or energy is imputed for unmatched actions. "
        "The rows cover different subsets; they do not estimate full-run R100 performance.",
        "",
        "| Resolution | Method | Matched/50 | Native / open / L1 | Unmatched | Matched ΔT / ΔE / ΔB (%) |",
        "|---|---|---:|---|---:|---|",
    ]
    details = [
        "## Workload and audit",
        "",
        "Unscaled R37 traces, full 42-layer 48×64 DiT, BF16 with per-block recompute, local eval-only VAE, SP {1,2,3,5,6}. "
        "Native: upstream DitPredictor + VaeSystemPredictor, 14 typical Boost rows, no locked calibration. CS: 8+8 anchors including "
        "one matched low knot per op. Each arm ran all eight paired seeds. Native matches check prices, all trials, seed, tasks and placement hash. "
        "See `comparison.json` for input hashes and clock fits, `per_cell_s2/SHA256SUMS` for outputs and `RECORD.md` for reproduction.",
        "",
    ]
    for name, stats in report.items():
        res = name.split("__")[-1].split("_")[1]
        audit = stats["audit"]
        details.append(
            f"- **{res}** {stats['hw']}, B×F counts `{stats['clips']}`, held F {stats['held_frames']}; "
            f"Native {audit['native_matches']}/60, FLOP_r={audit['FLOP_r']}, nat_nz={audit['nat_nz']}."
        )
        for label, m in stats["methods"].items():
            c, matches = m["counts"], m["matches"]
            hits = sum(matches.values())
            prefix = f"| {res} | {label} |"
            values = [m["mape"], m["by_op"]["DIT"], m["by_op"]["VAE"]]
            errors = " | ".join(f"{t:.2f}/{e:.2f}" for t, e in values)
            lines.append(
                f"{prefix} {stats['held']} | {errors} | {c['native_sp5']}→{c['sp5']} | "
                f"{50 - c['changed']}/{c['changed']} | {c['same_r72']} | {c['locked']} |"
            )
            forecast.append(f"{prefix} {fmt(m['forecast'])} | {fmt(m['common'])} |")
            retro.append(
                f"{prefix} {hits}/50 | {matches['Native']} / {matches['L1+L2']} / {matches['L1']} | {50 - hits} | {fmt(m['retrospective'])} |"
            )
    return "\n".join(lines + [""] + forecast + [""] + retro + [""] + details) + "\n"


def diagnose(jobs, out):
    # Evaluation is a separate invocation with no access to any search state.
    require(all(name.startswith("h100_8g__") for name, _, _ in jobs), "H100 retrospective only")
    sums = (out / "SHA256SUMS").read_text().splitlines()
    report = {}
    for job in jobs:
        name = job[0]
        file = out / f"{name}.json"
        require(f"{g.digest(file)}  {file.name}" in sums, "unsealed plan")
        report[name] = compare(job, a.core.read(file))
    save(out.parent / "comparison.json", (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
    save(out.parent / "COMPARISON.md", markdown(report).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world-size", type=int, choices=HARDWARE, default=8)
    parser.add_argument("--models", nargs="+", choices=a.MODELS)
    parser.add_argument("--resolutions", nargs="+", choices=a.RESOLUTIONS, default=a.RESOLUTIONS)
    parser.add_argument(
        "--profile",
        type=Path,
        help="Complete R45 pilot JSONL, required for 16x5090 except CogVideoX 360p/720p",
    )
    parser.add_argument("--out", type=Path, help="Directory for one immutable set of Stage 2 bundles")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    world = args.world_size
    require(r37.fingerprint() == PIN, "R37 drift")
    models = args.models or ["cogvideox_5b"]
    if args.out is None:
        root = ROOT if world == 8 and models == ["cogvideox_5b"] else a.NOTES / f"r100_{HARDWARE[world]}"
        args.out = root / "per_cell_s2"
    jobs = []
    for model in models:
        require(r37.supported(world, model), "unsupported by pinned R37/D46: 16x5090 Wan 1.3B")
        for res in args.resolutions:
            path = args.profile or r95.PILOT
            if world == 16 and not args.profile:
                require(model == "cogvideox_5b" and res != "1080p", "supply --profile for this 5090 cell")
                path = (
                    a.NOTES
                    / "r53_evidence/r45-5090-pilot-cogvideox_5b-wan22_5b-wan21_1_3b-base"
                    / res
                    / "profile.jsonl"
                )
            jobs.append((f"{HARDWARE[world]}__{model}__{a.r45.STAGES[res][0]}", res, path))
    if args.diagnose:
        return diagnose(jobs, args.out)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        bundles = list(pool.map(build_cell, jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    sums = []
    for (name, _, _), bundle in zip(jobs, bundles, strict=True):
        dest = args.out / f"{name}.json"
        save(
            dest,
            (json.dumps(bundle, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode(),
        )
        sums.append(f"{g.digest(dest)}  {dest.name}\n")
    save(args.out / "SHA256SUMS", "".join(sums).encode())


if __name__ == "__main__":
    main()

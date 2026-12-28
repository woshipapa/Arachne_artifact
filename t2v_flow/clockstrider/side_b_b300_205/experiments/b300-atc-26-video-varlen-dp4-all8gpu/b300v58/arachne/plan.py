"""Build and seal paired D58 plans on CPU, then price the untouched holdouts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import json
import math
import multiprocessing
from pathlib import Path
from statistics import mean
import time

import native
import arm_order
from switchbook import video_edges, ENV
from physics import Physics, Graph, IDLE, PEAK
from policy import with_exit_proof
from protocol import (
    digest,
    dump,
    keys,
    phase_key,
    require,
    PINS,
    TAGS,
    RUNGS,
    SP,
    MODELS,
    TDP,
    ARMS,
)


def save(path, obj):
    with path.open("x") as f:
        f.write(dump(obj) + "\n")


def load(paths, out):
    index = {}
    model = res = None
    drifts = []
    for path in paths:
        lines = path.read_text().splitlines()
        h = json.loads(lines[0])
        if not model:
            model, res = h["model"], h["res"]
        require(
            h["model"] == model
            and h["res"] == res
            and h["reference"] == PINS
            and set(h["source"])
            == {"calibrate.py", "protocol.py", "device.py", "canonical.py"}
            and h["keys"] == json.loads(dump(list(keys(model, res, h["rungs"]))))
            and all(h[t] == v for t, v in TAGS.items())
            and h["schema"] == "b300.ara.r108.1"
            and h["canonical"] == native.provenance(model, res)
            and h["nccl"] == ENV,
            "header drift",
        )
        for name, pin in h["source"].items():
            require(digest(Path(__file__).with_name(name)) == pin, name + " drift")
        for raw in lines[1:-1]:
            row = json.loads(raw)
            k = tuple(row["key"])
            require(
                row["kind"] == "window" and all(row[t] == v for t, v in TAGS.items()),
                "mode drift",
            )
            pair = index.setdefault(k, {})
            require(row["direction"] not in pair, "duplicate measurement")
            pair[row["direction"]] = row
        end = json.loads(lines[-1])
        require(end.get("complete") and end["reset_ack"], "incomplete run")
        drifts.extend(end["flagged_gt5pct"])
    rungs = list(RUNGS)
    expected = dict(keys(model, res, rungs))
    missing = [k for k in expected if set(index.get(k, {})) != {"forward", "reverse"}]
    save(out / "missing_cal_keys.json", missing)
    require(not missing and set(index) == set(expected), "calibration key mismatch")

    def read(role):
        data = {}
        for key, roles in expected.items():
            if role not in roles:
                continue
            pair = list(index[key].values())
            require(all(row["roles"] == roles for row in pair), "role mismatch")
            parts = {}
            for phase in ("steady", "first") if key[0] == "DIT" else ("steady",):
                windows = [row["parts"][phase] for row in pair]
                for w in windows:
                    require(
                        w["repeats"] >= 1
                        and [r["rank"] for r in w["ranks"]] == list(range(key[5]))
                        and min(r["window_ms"] for r in w["ranks"]) >= 1500
                        and math.isclose(
                            w["ms"],
                            max(r["window_ms"] for r in w["ranks"]) / w["repeats"],
                        )
                        and math.isclose(
                            w["energy_j"],
                            math.fsum(r["mJ"][1] - r["mJ"][0] for r in w["ranks"])
                            / 1000
                            / w["repeats"],
                        )
                        and all(
                            r["peak_bytes"] > 0
                            and r["samples"] > 0
                            and r["mJ"][0] < r["mJ"][1]
                            and r["sm_eff_mhz"] > 0
                            and 0 <= r["c4_frac"] <= 1
                            for r in w["ranks"]
                        )
                        and all(
                            (r["ngrad"] > 0 and r["latent_grad_l2"] > 0)
                            if key[0] == "DIT"
                            else r["ngrad"] == 0
                            for r in w["ranks"]
                        )
                        and w["ms"] > 0
                        and w["energy_j"] > 0,
                        "invalid measurement",
                    )
                parts[phase] = {
                    metric: math.fsum(w[metric] for w in windows) / len(windows)
                    for metric in ("ms", "energy_j")
                }
                if role == "cs":
                    parts[phase]["sm_eff_mhz"] = math.fsum(
                        r["sm_eff_mhz"] for w in windows for r in w["ranks"]
                    ) / (len(windows) * key[5])
            data[key] = parts
        return data

    return model, res, read, drifts


def select(case, model, physics, rungs, warm, base, cs):
    require(
        all([r["seed"] for r in pool] == list(native.SEEDS) for pool in (base, cs)),
        "seed parity",
    )
    for trial in base + cs:
        seen = set()
        for t in trial["tasks"]:
            op, b, f, h, w, s = phase_key(t)
            slot = t["args"]["slot"]
            require(
                (b, f, h, w) == case["clips"][slot]
                and s in SP[model]
                and MODELS[model][1] % s == 0
                and t["args"]["sp"] == s
                and all(0 <= i < 8 for i in t["gpus"]),
                "invalid task",
            )
            seen.add((op, slot))
        require(len(trial["tasks"]) == len(seen) == 8, "DP4 coverage")
    native_min = min(base, key=lambda t: t["score_s"])

    def evaluate(trial):
        graph = Graph(trial["tasks"], physics, warm, rungs)
        return dict(seed=trial["seed"], placement=trial["placement"], **graph.freeze())

    n = evaluate(native_min)
    pool = [n]
    seen = {n["placement"]}
    for trial in cs:
        if trial["placement"] in seen:
            continue
        seen.add(trial["placement"])
        candidate = evaluate(trial)
        if all(
            candidate["boost"][k] <= n["boost"][k]
            for k in ("T_ms", "E_j", "active_j", "B_gpu_s")
        ):
            pool.append(candidate)
    joint = min(
        pool, key=lambda t: (t["score"]["T_ms"] * t["score"]["E_j"], t["score"]["T_ms"])
    )
    if case["iter"] < 10:
        for pick in (n, joint):
            warm.update(phase_key(task) for task in pick["tasks"])
    return dict(
        **case,
        native=with_exit_proof(n),
        joint=with_exit_proof(joint),
        fallback=joint is n,
        feasible=len(pool),
    )


def heldout(data, predict, physics, native_data):
    # Reporting-only energy proxy. Upstream ranking is time-only.
    def proxy_j(key, ms):
        matches = [
            (v["steady"]["energy_j"], v["steady"]["ms"])
            for k, v in native_data.items()
            if k[0] == key[0] and k[5] == key[5] and not k[-1]
        ]
        return ms * math.fsum(x for x, _ in matches) / math.fsum(y for _, y in matches)

    rows = []
    for key, parts in data.items():
        observed = parts["steady"]
        t, j = physics.predict(key)
        row = dict(
            key=key,
            observed=observed,
            cs_ms=t,
            cs_j=j,
            cs_time_ape=abs(t / observed["ms"] - 1) * 100,
            cs_energy_ape=abs(j / observed["energy_j"] - 1) * 100,
        )
        if not key[-1]:
            ms = predict(key)
            native_j = proxy_j(key, ms)
            row.update(
                native_ms=ms,
                native_time_ape=abs(ms / observed["ms"] - 1) * 100,
                native_proxy_j=native_j,
                native_proxy_energy_ape=abs(native_j / observed["energy_j"] - 1) * 100,
            )
        rows.append(row)
    mape = {}
    for op in ("DIT", "VAE"):
        for metric in (
            "cs_time_ape",
            "cs_energy_ape",
            "native_time_ape",
            "native_proxy_energy_ape",
        ):
            if metric.startswith("cs"):
                mape[op + "_boost_" + metric] = mean(
                    r[metric] for r in rows if r["key"][0] == op and r["key"][-1] == 0
                )
                mape[op + "_locked_" + metric] = mean(
                    r[metric] for r in rows if r["key"][0] == op and r["key"][-1] != 0
                )
            mape[op + "_" + metric] = mean(
                r[metric] for r in rows if r["key"][0] == op and metric in r
            )
    return dict(
        rows=rows,
        mape_pct=mape,
        native_energy="read-only per-operator/SP sparse Boost power proxy, never passed to GA",
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cal", required=True, type=Path, nargs="+")
    p.add_argument("--cycle-profile", required=True, type=Path)
    p.add_argument("--switch-profile", required=True, type=Path)
    p.add_argument("--upstream", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--rungs", type=int, nargs="+", choices=RUNGS, default=RUNGS)
    args = p.parse_args()
    t0 = time.monotonic()
    out, root = args.out, args.upstream.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rungs = sorted(set(args.rungs))
    require(rungs == list(RUNGS), "incomplete rungs")
    controller = video_edges(args.switch_profile, args.cycle_profile)
    model, res, read, drifts = load(args.cal, out)
    cases = native.inputs(model, res)
    native_data, cs_data = read("native"), read("cs")
    require(
        set(native_data) == {k for k in cs_data if not k[-1]}, "Boost budget mismatch"
    )
    physics = Physics(model, cs_data, controller["switch_ms"], controller["reset_ms"])
    require(physics.fit_seen == set(cs_data), "unconsumed physical anchor")
    scheduler, dit, vae = native.upstream(root)
    topology = native.check_topology(scheduler, controller, model)
    predict = native.fit(model, native_data, dit, vae)
    jobs = []
    for case in cases:
        jobs.extend(
            (
                native.genes(case, model, predict),
                native.genes(case, model, lambda key: physics.predict(key)[0]),
            )
        )
    # Preserve and enumerate upstream VAEModel's own max(0, prediction).
    # Never replace those outputs with a CS estimate or an imputed duration.
    zero_clamps = [
        [i, t["task_id"], sp]
        for i, batch in enumerate(jobs[::2])
        for t in batch
        for sp, seconds in t["vae"]
        if seconds == 0
    ]
    print("paired jobs", len(jobs), "Native VAE zeros", len(zero_clamps), flush=True)
    warm, plans, counts = set(), [], Counter()
    yaml_dir = out / "yaml"
    yaml_dir.mkdir()
    with ProcessPoolExecutor(
        args.workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        trials = pool.map(native.trials, jobs)
        with (out / "search.jsonl").open("x") as log:
            for i, case in enumerate(cases):
                base, cs = next(trials), next(trials)
                log.write(
                    dump(
                        dict(iter=i, inputs=jobs[2 * i : 2 * i + 2], native=base, cs=cs)
                    )
                    + "\n"
                )
                plan = select(case, model, physics, rungs, warm, base, cs)
                plans.append(plan)
                for arm in ARMS:
                    choice = plan["native" if arm in ("Native", "L2") else "joint"]
                    targets = [0] * 8 if arm in ("Native", "L1") else choice["clocks"]
                    # JSON is valid YAML 1.2. Keep separately bound arm files.
                    tasks = [
                        dict(t, args=dict(t["args"], target_sm_mhz=f))
                        for t, f in zip(choice["tasks"], targets, strict=True)
                    ]
                    save(yaml_dir / f"{i:02d}_{arm}.yaml", dict(tasks=tasks))
                    if i >= 10:
                        counts[arm + "_locks"] += sum(bool(f) for f in targets)
                if i >= 10:
                    counts["replanned"] += int(not plan["fallback"])
                if (i + 1) % 5 == 0:
                    print(
                        "iterations",
                        i + 1,
                        "elapsed",
                        round(time.monotonic() - t0, 1),
                        flush=True,
                    )
    bundle = dict(
        schema="b300.ara.plan.r108.1",
        release_policy="per_rank_dependency_v1",
        model=model,
        res=res,
        geometry=MODELS[model],
        sps=SP[model],
        modes=TAGS,
        arms=ARMS,
        rungs=rungs,
        plans=plans,
        counts=counts,
        reference=PINS,
        planner_sources={
            n: digest(Path(__file__).with_name(n))
            for n in (
                "native.py",
                "physics.py",
                "plan.py",
                "protocol.py",
                "canonical.py",
                "policy.py",
                "exit_guard.py",
            )
        },
        upstream=native.PINS,
        canonical=native.provenance(model, res),
        topology=topology,
        switch_code_sha256=digest(Path(__file__).parent.parent / "switchbook.py"),
        communicator_policy="pre-model union including explicit singleton PG",
        schedule=arm_order.SCHEDULE,
        arm_order_sha256=digest(Path(arm_order.__file__)),
        seeds=native.SEEDS,
        use_topology=True,
        calibration_sha256=[digest(p) for p in args.cal],
        drift_gt5pct=drifts,
        clock=dict(tdp_w=TDP, idle_w=IDLE, boost_mhz=PEAK, controller=controller),
        native_keys=list(native_data),
        native_vae_zero_outputs=zero_clamps,
        cs_keys=list(cs_data),
        loo=physics.audit,
        yaml_sha256={p.name: digest(p) for p in sorted(yaml_dir.glob("*.yaml"))},
        search_sha256=digest(out / "search.jsonl"),
    )
    save(out / "plan.json", bundle)
    pin = digest(out / "plan.json")
    save(out / "seal.json", dict(plan_sha256=pin))
    save(
        out / "heldout.json",
        dict(plan_sha256=pin, **heldout(read("held"), predict, physics, native_data)),
    )
    print("sealed", pin, dict(counts), flush=True)


if __name__ == "__main__":
    main()

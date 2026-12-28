"""Offline two-node replay. Maintain separate measured counters and inferred phases."""

import json
from collections import Counter, defaultdict
from statistics import median

from scipy.optimize import nnls

from cost_model_r120 import old


def cross_node(ranks):
    if not ranks or len(set(ranks)) != len(ranks) or min(ranks) < 0 or max(ranks) >= 16:
        raise ValueError("invalid gang")
    return min(ranks) < 8 <= max(ranks)


def volume(task, model):
    """R100 per-rank collective traffic, in bytes, excluding host offload."""
    if task["args"]["task_type"] != "DIT":
        return 0
    b, f, w, h = map(int, task["name"].split("_")[:4])
    key = (model, "", h, w, "DIT", b, f, task["args"]["sp"], 0)
    u, ring = old.r100.boost_features(key, 16)[-2:]
    return round((u + ring) * 450e6)


def extract(sample, tasks):
    """Exact rank totals and phase membership. Only DiT uses the measured collectives."""
    if sorted(r["rank"] for r in sample["ranks"]) != list(range(16)):
        raise ValueError("incomplete iteration")
    collective = {
        t["name"]
        for t in tasks
        if t["args"]["task_type"] == "DIT" and len(t["gpus"]) > 1
    }
    peers = defaultdict(dict)
    raw = []
    waits = {}
    allocation = {}
    for r in sample["ranks"]:
        phases = r["phases"]
        eligible = [p for p in phases if p["phase"] in collective]
        dit = sum(p["active_ms"] for p in eligible)
        comm = 1000 * r["t_comm_s"]
        if comm > dit + 1e-5:
            raise ValueError("communication exceeds DiT time")
        rank = r["rank"]
        raw.append(
            [
                rank,
                r["t_comp_s"],
                r["t_comm_s"],
                r["t_wait_s"],
                [[p["phase"], p["active_ms"]] for p in phases],
            ]
        )
        if (
            abs(sum(p["active_ms"] for p in phases) - comm - 1000 * r["t_comp_s"])
            > 1e-4
        ):
            raise ValueError("time conservation")
        for p in phases:
            name = p["phase"]
            waits[rank, name] = r["t_wait_s"] if len(phases) == 1 else None
            allocation[rank, name] = (
                "split" if name in collective and len(eligible) > 1 else "direct"
            )
            active = p["active_ms"]
            spent = comm * active / dit if name in collective and dit else 0.0
            peers[name][rank] = (active, spent)
    if set(peers) != {t["name"] for t in tasks}:
        raise ValueError("trace and plan differ")
    rows = []
    for t in tasks:
        g = t["gpus"]
        name = t["name"]
        if set(peers[name]) != set(g) or len(g) != t["args"]["sp"]:
            raise ValueError("bad gang")
        active, comm = zip(*(peers[name][rank] for rank in g))
        rows.append(
            dict(
                name=name,
                ranks=g,
                sp=len(g),
                cross_node=cross_node(g),
                op=t["args"]["task_type"],
                active_ms=list(active),
                t_wait_s=[waits[r, name] for r in g],
                attribution=[allocation[r, name] for r in g],
                comm_ms=list(comm),
                comp_ms=[a - c for a, c in zip(active, comm)],
                sigma=1 - sum(comm) / sum(active),
            )
        )
    return raw, rows


def read_receipt(path):
    doc = json.loads(path.read_bytes())
    plans = {p["iter"]: p for p in doc["receipts"]["plans"]}
    if (
        doc["world_size"] != 16
        or doc["n_iters"] != 50
        or len(doc["iter_indices"]) != doc["n_iters"]
    ):
        raise ValueError("unexpected receipt")
    traces = {}
    for label, arm in doc["arms"].items():
        placement = "native" if label in ("Native", "L2") else "cs"
        rows = []
        for s in arm["iterations"]:
            plan = plans[s["iter"]]
            tasks = plan["arms"][placement]["tasks"]
            raw, phases = extract(s, tasks)
            rows.append(
                dict(
                    iter=s["iter"],
                    source_iter=s["source_iter"],
                    ranks=raw,
                    gangs=phases,
                )
            )
        if [v["source_iter"] for v in rows] != doc["iter_indices"] or len(
            {v["iter"] for v in rows}
        ) != len(rows):
            raise ValueError("incomplete arm")
        traces[label] = rows
    return doc, plans, traces


def fit_link(rows):
    """Nonnegative effective rank cost in ms and ms/byte. SP1 has no startup."""
    params = {}
    for tier in ("intra", "cross"):
        samples = [
            (b, ms) for cross, b, ms in rows if cross == (tier == "cross") and b > 0
        ]
        identifiable = len({b for b, _ in samples}) >= 2
        alpha = beta = None
        if identifiable:
            w, _ = nnls([[1, b / 1e9] for b, _ in samples], [ms for _, ms in samples])
            alpha, beta = map(float, (w[0], w[1] / 1e9))
        params[tier + "_mae_ms"] = (
            sum(abs(ms - alpha - beta * b) for b, ms in samples) / len(samples)
            if identifiable
            else None
        )
        params["alpha_" + tier + "_ms"] = alpha
        params["beta_" + tier] = beta
        params[tier + "_n"] = len(samples)
    return params


def network_aware_score(candidate, comm_params):
    """Return wall, gang energy and a contention-adjusted score on DAG intervals."""
    events = []
    end = energy = 0.0
    for p in candidate:
        cross = cross_node(p["ranks"])
        tier = "cross" if cross else "intra"
        b = p["bytes"]
        alpha, beta = comm_params["alpha_" + tier + "_ms"], comm_params["beta_" + tier]
        if b and (alpha is None or beta is None):
            raise ValueError("unidentified tier")
        comm = alpha + b * beta if b else 0.0
        finish = p["start_ms"] + p["comp_ms"] + comm
        end = max(end, finish)
        energy += (p["comp_ms"] + comm) * p["gang_w"] / 1000
        if cross and b:
            events.extend([(p["start_ms"], b), (finish, -b)])
    peak = current = excess = 0
    live = Counter()
    for _, delta in sorted(events):
        current += delta
        live[abs(delta)] += 1 if delta > 0 else -1
        peak = max(peak, current)
        if current:
            excess = max(excess, current - max(b for b in live if live[b]))
    penalty = (comm_params["beta_cross"] or 0.0) * excess
    return dict(
        wall_ms=end,
        energy_j=energy,
        max_concurrent_cross_node_bytes=peak,
        excess_bytes=excess,
        contention_ms=penalty,
        score_ms=end + penalty,
    )


def network_aware_clock(phase, sigma, slack_ms, rungs):
    """Maximize modeled net J under a non-overlapping transfer assumption."""
    if not 0 <= sigma <= 1:
        raise ValueError("bad compute fraction")
    t = phase["ms"]
    charge = 2 * phase["switch_ms"]
    best = dict(mhz=0, extra_ms=0.0, saved_j=0.0)
    if not phase["admitted"] or t < 10 * phase["switch_ms"]:
        return best
    for mhz in rungs:
        if not 0 < mhz < phase["peak"]:
            continue
        ratio = mhz / phase["peak"]
        extra = sigma * t * (1 / ratio - 1)
        if extra + charge > slack_ms:
            continue
        # Hold communication power fixed. Savings net of displaced idle and both switches.
        low = max(phase["idle_w"], phase["watts"] * ratio ** phase["gamma"])
        saving = (
            (
                sigma * t * (phase["watts"] - low)
                - extra * (low - phase["idle_w"])
                - charge * phase["board_w"]
            )
            * phase["sp"]
            / 1000
        )
        if saving > best["saved_j"]:
            best = dict(mhz=mhz, extra_ms=extra + charge, saved_j=saving)
    return best


def graph(tasks, sample):
    by_name = {t["name"]: t for t in tasks}
    deps = {name: set(t["dependencies"]) for name, t in by_name.items()}
    for rank in sample["ranks"]:
        seq = [p["phase"] for p in rank["phases"]]
        for a, b in zip(seq, seq[1:]):
            deps[b].add(a)
    order = []
    while len(order) < len(deps):
        ready = [k for k, v in deps.items() if k not in order and v.issubset(order)]
        if not ready:
            raise ValueError("cycle")
        for k in ready:
            order.append(k)
    return [(k, deps[k]) for k in order]


def timeline(dag, durations):
    end, start = {}, {}
    for k, parents in dag:
        start[k] = max((end[p] for p in parents), default=0.0)
        end[k] = start[k] + durations[k]
    return start, max(end.values())


def clock_replay(dag, phases, use_network):
    durations = {k: p["ms"] for k, p in phases.items()}
    _, wall = timeline(dag, durations)
    saved = 0.0
    locks = {}
    for k, _ in dag:
        p = phases[k]
        if p["op"] != "DIT":
            continue
        # Find the longest prefix and tail through k; unrelated paths do not spend slack.
        start, _ = timeline(dag, durations)
        tail = {k: 0.0}
        for child, parents in dag:
            connected = [tail[a] for a in parents if a in tail]
            if connected:
                tail[child] = max(connected) + durations[child]
        slack = wall - start[k] - durations[k] - max(tail.values())
        choice = network_aware_clock(
            p, p["sigma"] if use_network else 1.0, slack, old.r37.GRIDS[16][1:]
        )
        if not use_network:
            # Charge both policies under the same phase physics. The baseline
            # only knows compute-only feasibility when choosing the rung.
            mhz = choice["mhz"]
            choice = network_aware_clock(p, p["sigma"], slack, [mhz])
        durations[k] += choice["extra_ms"]
        saved += choice["saved_j"]
        locks[k] = choice["mhz"]
    if timeline(dag, durations)[1] > wall + 1e-6:
        raise ValueError("joint deadline miss")
    return saved, locks


def placement(dag, phases, params):
    """Global rank permutations preserve all serialization and data-source edges."""

    def score(mapping):
        left = {r for r in range(16) if mapping[r] < 8}
        candidate = []
        durations = {}
        for k, _ in dag:
            p = phases[k]
            g = p["ranks"]
            cross = len({r in left for r in g}) > 1
            b = p["bytes"]
            tier = "cross" if cross else "intra"
            comm = (
                params["alpha_" + tier + "_ms"] + params["beta_" + tier] * b
                if b
                else 0.0
            )
            durations[k] = p["compute"] + comm
            # A bijection within each side suffices for the score.
            candidate.append(
                dict(
                    ranks=[mapping[r] for r in g],
                    bytes=b,
                    comp_ms=p["compute"],
                    gang_w=p["watts"] * len(g),
                )
            )
        start, _ = timeline(dag, durations)
        for row, (k, _) in zip(candidate, dag):
            row["start_ms"] = start[k]
        return dict(network_aware_score(candidate, params), permutation=mapping)

    left = set(range(8))
    mapping = list(range(16))
    base = best = score(mapping)
    # Try packing each heavy gang first; accept only feasible whole-rank permutations.
    for p in sorted(phases.values(), key=lambda p: -p["bytes"]):
        if not p["cross_node"] or p["sp"] > 8 or not p["bytes"]:
            continue
        g = set(p["ranks"])
        for side in (left, set(range(8, 16))):
            mapping = list(range(16))
            for a, b in zip(sorted(g - side), sorted(side - g)):
                mapping[a], mapping[b] = b, a
            trial = score(mapping)
            if (
                trial["wall_ms"] <= base["wall_ms"]
                and trial["energy_j"] <= base["energy_j"]
                and trial["max_concurrent_cross_node_bytes"]
                <= base["max_concurrent_cross_node_bytes"]
            ):
                if (trial["score_ms"], trial["energy_j"]) < (
                    best["score_ms"],
                    best["energy_j"],
                ):
                    best = trial
    return base, best


def remap(phases, permutation, params):
    """Recompute elasticity after routing a gang to its new collective tier."""
    changed = {}
    for name, p in phases.items():
        ranks = [permutation[r] for r in p["ranks"]]
        tier = "cross" if cross_node(ranks) else "intra"
        ms = p["compute"]
        if p["bytes"]:
            ms += params["alpha_" + tier + "_ms"] + params["beta_" + tier] * p["bytes"]
        changed[name] = dict(
            p, ranks=ranks, cross_node=cross_node(ranks), ms=ms, sigma=p["compute"] / ms
        )
    return changed


def summary(rows):
    active = sum(sum(p["active_ms"]) for p in rows)
    comm = sum(sum(p["comm_ms"]) for p in rows)
    return dict(
        n=len(rows),
        active_rank_ms=active,
        comm_rank_ms=comm,
        sigma=1 - comm / active if active else None,
    )


def analyze(doc, plans, traces, cell, sparse):
    l1 = doc["arms"]["L1"]["iterations"]
    locks = {s["iter"]: s for s in doc["arms"]["L1+L2"]["iterations"]}
    idle = [
        r["energy_j"] / r["time_s"] for s in l1 for r in s["ranks"] if not r["phases"]
    ]
    model = old.Physics(sparse, 16)
    _, _, alpha, gamma = model.fits["DIT", "steady"]
    samples = []
    iterations = []
    for s, observed in zip(l1, traces["L1"], strict=True):
        tasks = plans[s["iter"]]["arms"]["cs"]["tasks"]
        dag = graph(tasks, s)
        admitted = defaultdict(list)
        for r in locks[s["iter"]]["ranks"]:
            for ph in r["phases"]:
                admitted[ph["phase"]].append(ph["admitted"])
        phases = {}
        for task, g in zip(tasks, observed["gangs"], strict=True):
            name = task["name"]
            ranks = g["ranks"]
            b = volume(task, cell[1])
            if b:
                for source, ms in zip(g["attribution"], g["comm_ms"], strict=True):
                    if source == "direct":
                        samples.append((g["cross_node"], b, ms))
            ms = max(g["active_ms"])
            bsz, frames, width, height = map(int, name.split("_")[:4])
            key = (cell[1], cell[2], height, width, g["op"], bsz, frames, len(ranks), 0)
            boost = model.predict(key)
            phases[name] = dict(
                **g,
                bytes=b,
                ms=ms,
                compute=ms * g["sigma"],
                admitted=len(admitted[name]) == len(ranks) and all(admitted[name]),
                watts=1000 * boost["energy_j"] / (boost["ms"] * len(ranks)),
                switch_ms=doc["switch_ms"],
                peak=model.peak,
                board_w=model.tdp,
                gamma=gamma,
                idle_w=median(idle) if idle else None,
            )
        iterations.append((dag, phases))
    params = fit_link(samples)
    rows = [p for _, phases in iterations for p in phases.values()]
    dit = [p for p in rows if p["op"] == "DIT"]
    intra = summary([p for p in dit if not p["cross_node"]])
    cross = summary([p for p in dit if p["cross_node"]])
    energy = sum(s["energy_j"] for s in l1)
    watts = median(idle) if idle else None
    result = dict(
        n=len(l1),
        params=params,
        intra=intra,
        cross=cross,
        energy_j=energy,
        wall_s=sum(s["time_s"] for s in l1),
        idle_w=watts,
        gamma=gamma,
        anchor_elasticity=alpha,
        cross_time_pct=100 * cross["active_rank_ms"] / summary(dit)["active_rank_ms"],
        cross_comm_pct=100 * cross["comm_rank_ms"] / summary(dit)["comm_rank_ms"],
        cross_sp_le8=sum(p["sp"] <= 8 and p["cross_node"] for p in dit),
    )
    result["decisions"] = [dict(iter=s["iter"]) for s in l1]
    if params["alpha_cross_ms"] is None:
        result["placement"] = None
    else:
        totals = Counter()
        for (dag, phases), record in zip(iterations, result["decisions"], strict=True):
            # Explicit ideal lower service time for an unobserved local collective.
            scenario = dict(params)
            if scenario["alpha_intra_ms"] is None:
                scenario.update(alpha_intra_ms=0.0, beta_intra=0.0)
            base, best = placement(dag, phases, scenario)
            record.update(base=base, packed=best)
            if idle:
                packed = remap(phases, best["permutation"], scenario)
                gain, levels = clock_replay(dag, packed, True)
                record.update(packed_clock_j=gain, packed_mhz=levels)
                totals.update(packed_clock_j=gain)
            if params["alpha_intra_ms"] is None:
                # Sensitivity endpoint: equal collective costs; only contention
                # and its estimated penalty can change with rank permutation.
                parity = dict(
                    params,
                    alpha_intra_ms=params["alpha_cross_ms"],
                    beta_intra=params["beta_cross"],
                )
                start, end = placement(dag, phases, parity)
                record.update(parity=end)
                totals.update(
                    parity_score_ms=end["score_ms"], parity_base_ms=start["score_ms"]
                )
            totals.update(
                moved=int(best != base),
                wall_ms=base["wall_ms"],
                packed_ms=best["wall_ms"],
                score_ms=base["score_ms"],
                packed_score_ms=best["score_ms"],
                peak_bytes=base["max_concurrent_cross_node_bytes"],
                packed_peak_bytes=best["max_concurrent_cross_node_bytes"],
                energy_j=base["energy_j"],
                packed_j=best["energy_j"],
            )
        result["placement"] = dict(
            totals,
            parity_score_reduction_pct=(
                100 * (1 - totals["parity_score_ms"] / totals["parity_base_ms"])
                if totals["parity_base_ms"]
                else None
            ),
            speedup=totals["wall_ms"] / totals["packed_ms"],
            wall_reduction_pct=100 * (1 - totals["packed_ms"] / totals["wall_ms"]),
            score_reduction_pct=100
            * (1 - totals["packed_score_ms"] / totals["score_ms"]),
        )
    if idle:
        plain = aware = deeper = 0
        for (dag, phases), record in zip(iterations, result["decisions"], strict=True):
            a, x = clock_replay(dag, phases, False)
            b, y = clock_replay(dag, phases, True)
            if b < a:
                b, y = a, x
            record.update(compute_mhz=x, aware_mhz=y, compute_j=a, aware_j=b)
            plain += a
            aware += b
            deeper += sum(y[k] and (not x[k] or y[k] < x[k]) for k in x)
        result["clock"] = dict(
            compute_j=plain,
            aware_j=aware,
            deeper=deeper,
            incremental_kj_iter=(aware - plain) / 1000 / len(l1),
            incremental_pct=100 * (aware - plain) / energy,
            total_pct=100 * aware / energy,
        )
    else:
        result["clock"] = None
    return result

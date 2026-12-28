"""D57 sparse FlexSP plan generation. Only prices from the training split enter placement."""

from collections import defaultdict
import ast
from canonical58 import D55, source, LENGTH_TEST
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from functools import lru_cache
import io
import itertools
import math
import os
from pathlib import Path
import statistics
import sys
import types
import numpy as np
from clockstrider import roofline_sparse_planner as roof
from d38_flex_plan import load
from register import read, write, FLEX, CLOCKS, BASELEN, FITLEN, sha, git
from plan58 import (
    base_dir,
    committed,
    check_list,
    check_source_env,
    digest_file,
    package,
    pilot_source,
    seal,
    score_fields,
)
from policy58 import Graph, predecessors, pair

# Nominal H200 parameters are the same on both widths. No data from the oracle.
for n in (8, 16):
    roof.HW_NOMINAL[n] = (989.0, 4.8, 1980)


def corrected(blob):
    lines = blob.splitlines(keepends=True)
    assert (
        lines[16]
        == b"        return quadratic_predict(s, strategy['a'], strategy['b'], 0)\n"
    )
    lines[16] = lines[16].replace(b", 0)", b", strategy['c'])")
    patched = b"".join(lines)
    assert (
        sum(
            a != b for a, b in zip(patched.splitlines(), blob.splitlines(), strict=True)
        )
        == 1
    )
    module = types.ModuleType("intercept_only")
    exec(compile(patched, "cost_model.py", "exec"), module.__dict__)
    return module, sha(patched)


@lru_cache(None)
def original():
    path = Path(os.environ["F"]).parents[2]
    assert git(path, "rev-parse", "HEAD").decode().strip() == FLEX
    planner, nd, cost, _ = load(path)
    for mod in (cost, nd):
        file = Path(mod.__file__)
        digest_file(file, str(file.relative_to(path)))
    assert not git(path, "status", "--porcelain", "--", "examples/hydraulis/strategy")
    patch, digest = corrected(Path(cost.__file__).read_bytes())
    return planner, nd, cost, patch, digest


def extract(data, spec, split):
    assert spec["held"] == LENGTH_TEST
    lengths = FITLEN if split == "fit" else spec["held"]
    samples = {}
    for r in data:
        if r["split"] != split:
            continue
        w, f, s = r["sp"], r["target"], r["length"]
        assert s in lengths and w in spec["widths"] and f in CLOCKS
        assert len(r["groups"]) == spec["world"] // w
        assert (w, f, s) not in samples and all(
            t["ms"] > 0 and t["j"] > 0 for t in r["groups"]
        )
        samples[w, f, s] = dict(
            sp=w,
            target_sm_mhz=f,
            effective_mhz=r["sm_mhz"],
            s_full=s,
            ms_scaled=statistics.median(t["ms"] for t in r["groups"]),
            energy_j_scaled=statistics.median(t["j"] for t in r["groups"]),
        )
    assert set(samples) == set(itertools.product(spec["widths"], CLOCKS, lengths))
    return samples


@lru_cache(None)
def normalized():
    code = source(D55)
    tree = ast.parse(code)
    tree.body = [
        a for a in tree.body if isinstance(a, ast.FunctionDef) and a.name == "quadratic"
    ]
    assert len(tree.body) == 1
    env = {"np": np}
    exec(compile(tree, D55, "exec"), env)
    return env["quadratic"], sha(code)


def abc(rows):
    assert len(rows) == 3 and sorted(t["s_full"] for t in rows) == BASELEN
    assert all(t["target_sm_mhz"] == 0 for t in rows)
    assert [t["s_full"] for t in rows] == BASELEN
    return [normalized()[0](BASELEN, [t[k] for t in rows]) for k in roof.METRICS]


def fit(train, n, widths):
    assert set(train) == set(itertools.product(widths, CLOCKS, FITLEN))
    native = {w: abc([dict(train[w, 0, s]) for s in BASELEN]) for w in widths}
    physics = roof.fit_sparse_roofline(train.values(), n, FITLEN)
    folds = defaultdict(list)
    for s in FITLEN:
        sub = [v for k, v in train.items() if k[1] == 0 and k[2] != s]
        mod = roof.fit_sparse_roofline(sub, n, [u for u in FITLEN if u != s])
        for w in widths:
            ms, _ = roof.predict_roofline(mod, n, w, 0, s)
            folds[w].append(abs(ms / train[w, 0, s]["ms_scaled"] - 1))
    allowed = {}
    for w in widths:
        h = min(train[w, 0, s]["effective_mhz"] for s in FITLEN)
        permitted = [0]
        for f in CLOCKS[1:]:
            heavier = [s for s in FITLEN if f >= train[w, 0, s]["effective_mhz"]]
            if not heavier or all(
                (train[w, 0, s]["energy_j_scaled"] - train[w, f, s]["energy_j_scaled"])
                / w
                > 21
                for s in heavier
            ):
                permitted.append(f)
        allowed[w] = dict(rungs=permitted, boost_min=h)
    desc = dict(
        normalized_sha=normalized()[1],
        permitted=allowed,
        native=native,
        physics=[dict(sp=w, target=f, coef=c) for (w, f), c in sorted(physics.items())],
        native_keys=[[w, 0, s] for w in widths for s in BASELEN],
        fit_keys=sorted(train),
        folds=folds,
        reserve={w: statistics.median(v) for w, v in folds.items()},
        hw=roof.HW_NOMINAL[n],
        intercept_sha=original()[-1],
    )
    return native, physics, desc


def upstream(n, widths, seq, native, parts, intercept):
    _, nd, cost, patch, _ = original()
    assert nd.dynamic_strategy_time_cost is cost.dynamic_strategy_time_cost
    price = (patch if intercept else cost).dynamic_strategy_time_cost
    # Only the three short Boost time coefficients pass this boundary.
    pool = dict(
        strategies=[
            dict(sp=w, tp=w, pp=1, **dict(zip("abc", native[w][0]))) for w in widths
        ]
    )
    jobs = np.asarray(seq, dtype=np.int64)
    assert min(seq) >= 512 and max(seq) <= 32000
    trials = []
    try:
        nd.dynamic_strategy_time_cost = price
        for part in parts:
            ids = [widths.index(w) for w in part]
            with redirect_stdout(io.StringIO()):
                score, res = nd.dynamic_strategy(pool, ids, [32768] * len(ids), jobs)
            if res is None:
                assert math.isinf(score)
                trials.append(dict(widths=part, rejected=True))
                continue
            layout = tuple((w, tuple(map(int, res[i]))) for i, w in enumerate(part))
            assert sorted(q for w, g in layout for q in g) == list(range(n)) and all(
                g for w, g in layout
            )
            exact = max(
                math.fsum(price(pool, sid, jobs[q]) for q in g)
                for sid, (w, g) in zip(ids, layout, strict=True)
            )
            assert math.isclose(score, exact, rel_tol=1e-11) and sum(part) == n
            trials.append(dict(widths=part, objective=float(score), layout=layout))
    finally:
        nd.dynamic_strategy_time_cost = cost.dynamic_strategy_time_cost
    winner = min((v for v in trials if "layout" in v), key=lambda x: x["objective"])
    return dict(trials=trials, layout=winner["layout"], objective=winner["objective"])


def alternatives(seq, parts, point, seed_layouts):
    # Only L1 sees these placements. Keep a whole document on each width.
    unique = dict.fromkeys(seed_layouts)
    n = len(seq)
    for widths in parts:
        for first in (True, False):
            loads = [0.0] * len(widths)
            batch = [[] for w in widths]
            for j, i in enumerate(sorted(range(n), key=lambda i: -seq[i])):
                test = [loads[k] + point(w, i, 0)[0] for k, w in enumerate(widths)]
                k = (
                    j
                    if first and j < len(widths)
                    else min(range(len(widths)), key=test.__getitem__)
                )
                loads[k] = test[k]
                batch[k].append(i)
            if all(batch):
                layout = tuple((w, tuple(sorted(g))) for w, g in zip(widths, batch))
                unique[layout] = None
    return list(unique)


def solve(arg):
    n, widths, source, native, physics, reserve, idle, balanced, legal = arg
    seq = source["lengths"]
    assert (
        len(seq) == n
        and sum(seq) == source["sum_l"]
        and sum(s * s for s in seq) == source["sum_l2"]
    )
    parts = original()[0].enumerate_sp_partitions(n, widths)
    if n == 16:
        # Validate the unfiltered upstream partition set.
        assert all(8 in itertools.accumulate(part) for part in parts)
    a, b = (
        upstream(n, widths, seq, native, parts, intercept)
        for intercept in (False, True)
    )

    @lru_cache(None)
    def price(w, i, f):
        return roof.predict_roofline(physics, n, w, f, seq[i])

    def graph(layout):
        offset = 0
        tasks = []
        for w, slots in layout:
            table = [
                list(map(math.fsum, zip(*(price(w, i, f) for i in slots))))
                for f in CLOCKS
            ]
            tasks.append(
                dict(
                    name="docs_" + "_".join(map(str, slots)),
                    gpus=list(range(offset, offset + w)),
                    slots=slots,
                    args=dict(task_type="decoder", target_sm_mhz=0),
                    prices=table,
                    reserve=reserve[w],
                    eligible=True,
                    allowed_mhz=legal[w]["rungs"],
                )
            )
            offset += w
        assert offset == n and sorted(i for t in tasks for i in t["slots"]) == list(
            range(n)
        )
        return Graph(predecessors(tasks), n, idle)

    menu = alternatives(seq, parts, price, (b["layout"], a["layout"]))
    base = graph(b["layout"]).plan()
    plans = [base]
    for layout in menu[1:]:
        v = graph(layout)
        if any(v.boost[k] > base["boost"][k] + 1e-8 for k in v.boost):
            continue
        p = v.plan()
        if balanced and not roof.has_sufficient_energy_gain(
            base["boost"]["E_j"], p["joint"]["E_j"]
        ):
            continue
        plans.append(p)
    first = min(
        plans,
        key=lambda p: (p["joint"]["T_ms"] * p["joint"]["E_j"], p["joint"]["T_ms"]),
    )
    return pair(source, base, first), dict(
        N0=a,
        C0=b,
        C1=dict(layout=b["layout"], targets=base["targets"]),
        layout_candidates=len(menu),
        admitted=len(plans),
        native_pool_points=len(widths) * len(BASELEN),
        locked_points=0,
    )


def build(folder, dest, workers):
    check_source_env()
    spec, data, provenance = pilot_source(folder, "flexpilot")
    n, widths = spec["world"], spec["widths"]
    native, physics, desc = fit(extract(data, spec, "fit"), n, widths)
    del data
    inputs = read(base_dir() / "r108/documents.json")
    assert spec["inputs"] == committed(base_dir() / "r108/documents.json")
    dest.mkdir()
    with ProcessPoolExecutor(workers) as executor:
        for domain in ("github", "common_crawl", "wikipedia", "balanced"):
            records = inputs[domain][str(n)]
            tasks = [
                (
                    n,
                    widths,
                    r,
                    native,
                    physics,
                    desc["reserve"],
                    provenance["idle_w"],
                    domain == "balanced",
                    desc["permitted"],
                )
                for r in records
            ]
            # Balanced repeats identical input vectors. Memoize only identical searches.
            if domain == "balanced":
                assert all(r["lengths"] == records[0]["lengths"] for r in records)
                rec, ledger = solve(tasks[0])
                out = [(dict(rec, source=r), ledger) for r in records]
            else:
                out = list(executor.map(solve, tasks))
            rows, ledger = map(list, zip(*out))
            doc = package("flex", spec, domain, rows, provenance, desc)
            if n == 16:
                mesh = base_dir() / "transport" / "mesh01"
                check_list(mesh)
                choice = read(mesh / "choice.json")
                assert choice["channels"] == 4
                doc["transport"] = dict(
                    choice=committed(mesh / "choice.json"),
                    channels=choice["channels"],
                    bucket_bytes=2**30,
                    medium="two NV18 groups + Gloo/TCP",
                )
            write(dest / (domain + ".json"), doc)
            write(dest / (domain + "-ledger.json"), ledger)
            print(domain, doc["control"], flush=True)
    seal(dest)


def held(folder, dest):
    check_list(dest)
    plan_digest = committed(dest / "SHA256SUMS")
    spec, data, provenance = pilot_source(folder, "flexpilot")
    saved = read(dest / "github.json")
    assert saved["provenance"]["manifest"] == provenance["manifest"]
    desc = saved["fit"]
    baseline = desc["native"]
    physics = {(x["sp"], x["target"]): x["coef"] for x in desc["physics"]}
    records = defaultdict(list)
    for (w, f, s), r in extract(data, spec, "held").items():
        y = [r[k] for k in roof.METRICS]
        p = roof.predict_roofline(physics, spec["world"], w, f, s)
        records["CS_all"].append(dict(key=[w, f, s], predicted=p, measured=y))
        if f == 0:
            records["CS_boost"].append(records["CS_all"][-1])
            v = [a * s * s + b * s + c for a, b, c in baseline[str(w)]]
            records["Base_boost"].append(dict(key=[w, f, s], predicted=v, measured=y))
    return dict(
        plan=plan_digest,
        tests=records,
        errors={k: score_fields(v) for k, v in records.items()},
        paired_short={
            k: score_fields([r for r in v if r["key"][-1] != 65536])
            for k, v in records.items()
        },
        extra_65536={
            k: score_fields([r for r in v if r["key"][-1] == 65536])
            for k, v in records.items()
        },
    )


if __name__ == "__main__":
    operation, raw, plans, *extra = sys.argv[1:]
    if operation == "build":
        build(Path(raw), Path(plans), int(extra[0]))
    elif operation == "held":
        write(extra[0], held(Path(raw), Path(plans)))
    else:
        raise ValueError(operation)

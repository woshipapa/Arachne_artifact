"""R103 pure Ulysses placements using the original GA v2 trace conversion."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import sys
from ga58 import search, SEEDS, GA
from link58 import bytes_per_direction
from canonical58 import digest
from price_video import tables, extract, Prices, train_native, verify, reference
from policy58 import Graph, predecessors, pair
from register import read, write, pure, FRAMES
from plan58 import (
    base_dir,
    check_list,
    committed,
    pilot_source,
    package,
    seal,
    score_fields,
    check_source_env,
)


def shape_key(t):
    return tuple(t["shape"]), t["args"]["task_type"], len(t["gpus"])


def choose(source, runs, spec, prices, desc, warm, idle):
    original, alternatives = runs
    baseline = min(original["trials"], key=lambda x: x["score"])

    def graph(v):
        tasks = predecessors(deepcopy(v["tasks"]))
        for t in tasks:
            s, op, w = shape_key(t)
            pure(spec["model"], w, spec["world"])
            row = prices[s, op, w]
            table = row["cs"]
            if spec["world"] == 16 and op == "DIT":
                left = sum(rank < 8 for rank in t["gpus"])
                table = row["by_left"][left]
                b, frames, h, width = s
                t["remote_bytes_per_direction"] = bytes_per_direction(
                    (spec["model"], spec["res"], h, width, op, b, frames, w, 0), left
                )
            t.update(
                prices=table,
                reserve=desc["reserve"][op],
                eligible=shape_key(t) in warm,
                allowed_mhz=desc["permitted"][op]["rungs"],
            )
        return Graph(tasks, spec["world"], idle)

    b = graph(baseline).plan()
    pool = [(None, b)]
    known = set()

    def unique(p):
        key = tuple((t["name"], tuple(t["gpus"]), tuple(t["dependencies"])) for t in p)
        if key in known:
            return False
        known.add(key)
        return True

    unique(b["tasks"])
    for v in alternatives["trials"]:
        if not unique(v["tasks"]):
            continue
        g = graph(v)
        if all(g.boost[k] <= b["boost"][k] + 1e-8 for k in g.boost):
            pool.append((v["seed"], g.plan()))
    seed, cs = min(
        pool,
        key=lambda v: (
            v[1]["joint"]["T_ms"] * v[1]["joint"]["E_j"],
            v[1]["joint"]["T_ms"],
        ),
    )
    if source["warmup"]:
        warm.update(shape_key(t) for p in (b, cs) for t in p["tasks"])
    # Overlay separate masked clocks without assigning a single Native target.
    for t, f in zip(b["tasks"], b["targets"], strict=True):
        t["args"]["l2_sm_mhz"] = f
    for t, f in zip(cs["tasks"], cs["targets"], strict=True):
        t["args"]["joint_sm_mhz"] = f
    rec = pair(source, b, cs)
    rec.update(native_seed=baseline["seed"], l1_seed=seed, eligible_plans=len(pool))
    return rec


def build(folder, dest, workers):
    check_source_env()
    spec, data, provenance = pilot_source(folder, "video-pilot")
    inputs = read(base_dir() / "r108/videos.json")[spec["model"] + "-" + spec["res"]]
    assert spec["inputs"] == digest(inputs)
    train = extract(spec, data, "fit")
    del data
    shapes = sorted({tuple(s) for source in inputs for s in source["shapes"]})
    prices, desc = tables(spec, train, shapes)
    dest.mkdir()
    work = dest / "search"
    work.mkdir()
    warm = set()
    records = []
    opts = [(spec, src, prices, src["index"] == 0) for src in inputs]
    with ProcessPoolExecutor(workers) as pool:
        for source, runs in zip(inputs, pool.map(search, opts), strict=True):
            # All placements are sealed, including the ones not admitted.
            write(work / f"{source['index']:02d}.json", runs)
            record = choose(
                source, runs, spec, prices, desc, warm, provenance["idle_w"]
            )
            records.append(record)
            print(
                source["index"],
                record["native_seed"],
                record["l1_seed"],
                record["base"]["targets"],
                record["l1"]["targets"],
                flush=True,
            )
    doc = package("video", spec, spec["res"], records, provenance, desc)
    doc.update(menu=spec["menu"], largest=spec["largest"], seeds=SEEDS, ga=GA)
    write(dest / "plan.json", doc)
    write(
        dest / "table.json",
        [dict(shape=s, op=op, sp=w, **v) for (s, op, w), v in sorted(prices.items())],
    )
    seal(dest)
    print(doc["control"])


def held(folder, dest):
    check_list(dest)
    plan_digest = committed(dest / "SHA256SUMS")
    spec, data, provenance = pilot_source(folder, "video-pilot")
    plan = read(dest / "plan.json")
    assert plan["provenance"]["manifest"] == provenance["manifest"]
    train = extract(spec, data, "fit")
    boost = {k: v for k, v in train.items() if k[-1] == 0}
    model = Prices(train, spec)
    nt, nt_hash = train_native(spec, boost, "ms")
    ne, ne_hash = train_native(spec, boost, "energy_j")
    # Reproducibility against committed predictions before decoding held values.
    for row in read(dest / "table.json"):
        from price_video import key

        k = key(spec, row["op"], row["shape"], row["sp"])
        assert tuple(row["cs"][0]) == model(k) and nt(k) == row["ms"]
    tests = defaultdict(list)
    for k, v in extract(spec, data, "held").items():
        assert k[6] in FRAMES[spec["res"]][1]
        for name, p in [("Base", [nt(k), ne(k)]), ("CS", model(k))]:
            tests[name + "_" + k[4]].append(
                dict(key=k, predicted=p, measured=[v["ms"], v["energy_j"]])
            )
    return dict(
        plan=plan_digest,
        tests=tests,
        errors={k: score_fields(v) for k, v in tests.items()},
        native_time=nt_hash,
        native_eval_energy=ne_hash,
    )


if __name__ == "__main__":
    operation, raw, plans, extra = sys.argv[1:]
    verify()
    reference()
    if operation == "build":
        build(Path(raw), Path(plans), int(extra))
    elif operation == "held":
        write(extra, held(Path(raw), Path(plans)))
    else:
        raise ValueError(operation)

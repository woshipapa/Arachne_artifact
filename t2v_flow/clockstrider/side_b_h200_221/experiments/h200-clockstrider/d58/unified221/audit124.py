"""CPU replay for two-host video plans, without launch, new GA calls or oracle access."""

from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
import sys

from ga58 import GA, SEEDS
from plan58 import base_dir, check_list, committed, seal
from register import read, write, pure
from unified221.decision import pair
from unified221.fabric124 import verify_training
from unified221.plans import control, describe_video
from unified221.registry import widths
from unified221.revision import PLANS124
from unified221.trace import verify


def counts(method):
    """Require both single-node corners in each search, never fabricate a zero-width task."""
    c = method["feasible_splits"]
    assert type(c["calls"]) is int and c["calls"] > 0
    totals = [0, 0]
    for k, v in c.items():
        if k == "calls":
            continue
        l, r = map(int, k.split("+"))
        assert 0 <= l <= 8 and 0 <= r <= 8 and l + r > 0
        assert type(v) is int and v > 0
        totals[0] += v if r == 0 else 0
        totals[1] += v if l == 0 else 0
    assert min(totals) > 0
    return dict(calls=c["calls"], left=totals[0], right=totals[1])


def relocated(tasks):
    """Independent placements from VAE dependencies, excluding multi-consumer tasks."""
    out = deepcopy(tasks)
    moved = 0
    for t in out:
        if t["args"]["task_type"] != "VAE":
            continue
        consumers = [
            q
            for q in tasks
            if q["args"]["task_type"] == "DIT" and t["name"] in q["dependencies"]
        ]
        if len(consumers) == 1:
            src, dst = t["gpus"], consumers[0]["gpus"]
            s, d = ({g // 8 for g in ranks} for ranks in (src, dst))
            if len(s) == len(d) == 1 and s != d and len(src) <= len(dst):
                t["gpus"] = sorted(dst)[: len(src)]
                moved += 1
    return out, moved


def checked(tasks, shapes, model):
    pairs = set()
    cross = Counter()
    for t in tasks:
        ranks = t["gpus"]
        slot, op = t["slot"], t["args"]["task_type"]
        assert (slot, op) not in pairs and t["shape"] == shapes[slot]
        assert ranks == sorted(set(ranks)) and 0 <= min(ranks) <= max(ranks) < 16
        sp = t["args"]["sp"]
        assert len(ranks) == sp and sp in widths(16, model)
        assert pure(model, sp, 16) == (sp, 1) and t["args"]["target_sm_mhz"] == 0
        pairs.add((slot, op))
        cross[op] += int(min(ranks) < 8 <= max(ranks))
    assert pairs == {(s, k) for s in range(4) for k in ("DIT", "VAE")}
    return cross


def inputs(search, field, plan, shapes, rates):
    """Check units and Eq. 3 independently of the cost encoder."""
    from link58 import bytes_per_direction

    cfg = plan["chronology"]["tcp124"]["calibration"]
    assert search["topology"] == cfg["fit"]
    menu = list(widths(16, plan["model"]))
    ledger = []
    total = 0
    assert len(search["inputs"]) == len(shapes) == 4
    for i, (job, shape) in enumerate(zip(search["inputs"], shapes, strict=True)):
        b, f, h, w = shape
        assert set(job) == {"task_id", "dataset_id", "dit", "vae"}
        assert job["task_id"] == i and job["dataset_id"] == f"{b}_{f}_{w}_{h}_{i}"
        for op in ("DIT", "VAE"):
            values = job[op.lower()]
            assert [sp for sp, _ in values] == menu
            for sp, sec in values:
                row = rates[tuple(shape), op, sp]
                assert not row.get("uniform_only")
                ms = row[field]
                if sp > 8 and op == "DIT":
                    if field == "boost":
                        ms = row["physical"][sp // 2]["ms"]
                    key = plan["model"], plan["domain"], h, w, op, b, f, sp, 0
                    size = bytes_per_direction(key, sp // 2)
                    term = cfg["wide"][str(sp)]
                    wire = size * (term["ms"] / term["directed_bytes"])
                    fact = cfg["fit"]["fit_params"][str(sp)]
                    factor = 1 + fact["A"] * math.exp(-fact["B"])
                    assert size > 0 and math.isclose(
                        sec * 1000 * factor, max(ms, wire), rel_tol=1e-12
                    )
                    ledger.append(
                        dict(
                            slot=i,
                            sp=sp,
                            shape=shape,
                            bytes_per_direction=size,
                            inclusive_input_ms=ms,
                            communication_ms=wire,
                            residual_ms=max(0.0, ms - wire),
                            aligned_factor=factor,
                            aligned_ms=max(ms, wire),
                            job_ms=max(ms, wire) / factor,
                        )
                    )
                else:
                    assert sec == ms / 1000
                total += 1
    verify(search["wide"], ledger)
    return total


def replay(plan, folder):
    assert plan["scheme"] == "five" and plan["kind"] == "video" and plan["world"] == 16
    assert plan["ga"] == GA and GA["use_topology"] and plan["seeds"] == list(SEEDS)
    assert plan["menu"] == [[w, 1] for w in widths(16, plan["model"])]
    verify(plan["control"], control(plan["records"]))
    rates = {}
    for row in read(folder / "table.json"):
        key = tuple(row["shape"]), row["op"], row["sp"]
        assert key not in rates
        if "physical" in row:
            row["physical"] = {int(k): v for k, v in row["physical"].items()}
        rates[key] = row
    spec = dict(model=plan["model"], world=16, res=plan["domain"])
    rows = []
    for i, rec in enumerate(plan["records"]):
        src = rec["source"]
        shapes = src["shapes"]
        native, joint = read(folder / "search" / f"{i:02d}.json")
        line = dict(index=i, warmup=i < 10)
        for method, field in ((native, "native"), (joint, "boost")):
            assert [x["seed"] for x in method["trials"]] == list(SEEDS)
            assert method["checked"] is (i == 0)
            line.update({field + "_" + key: v for key, v in counts(method).items()})
            line[field + "_inputs"] = inputs(method, field, plan, shapes, rates)
            for trial in method["trials"]:
                checked(trial["tasks"], shapes, plan["model"])
        old = min(native["trials"], key=lambda q: q["score"])
        population = [old, *joint["trials"]]
        baseline = describe_video(old["tasks"], spec, rates)
        placements = [relocated(q["tasks"]) for q in population]
        candidates = [describe_video(t, spec, rates) for t, _ in placements]
        expected = pair(src, baseline, candidates, 16, plan["provenance"]["idle_w"])
        pick = expected["l1"].get("candidate")
        expected.update(
            native_seed=old["seed"],
            l1_seed=population[pick]["seed"] if pick is not None else None,
        )
        verify(rec, expected)
        source = old["tasks"] if pick is None else population[pick]["tasks"]
        assert all(
            t["gpus"] == q["gpus"]
            for t, q in zip(source, rec["l1"]["tasks"], strict=True)
            if t["args"]["task_type"] == "DIT"
        )
        line.update(
            changed=rec["changed"],
            colocations=placements[pick][1] if pick is not None else 0,
            candidates=len(candidates),
            candidate_colocations=sum(m for _, m in placements),
            candidate_dit_cross=sum(
                checked(v, shapes, plan["model"])["DIT"] for v in candidates
            ),
        )
        for a in ("base", "l1"):
            c = checked(rec[a]["tasks"], shapes, plan["model"])
            line[a + "_dit_cross"] = c["DIT"]
            line[a + "_vae_cross"] = c["VAE"]
            line[a + "_locks"] = sum(map(bool, rec[a]["targets"]))
        rows.append(line)
    sums = Counter()
    for line in rows[10:]:
        sums.update(
            {k: int(v) for k, v in line.items() if k not in ("index", "warmup")}
        )
    for a, b in (
        ("changed", "changed"),
        ("base_locks", "l2_only_locks"),
        ("l1_locks", "joint_locks"),
    ):
        assert sums[a] == plan["control"][b]
    return dict(measured=dict(sums), rows=rows, trials=2 * len(rows) * len(SEEDS))


def export(pilot):
    assert pilot and Path(pilot).name == pilot
    base = base_dir()
    folder = base / PLANS124 / pilot
    check_list(folder)
    manifest = committed(folder / "SHA256SUMS")
    plan = read(folder / "plan.json")
    assert plan["provenance"]["pilot"] == pilot
    verify_training(base, plan)
    proof = replay(plan, folder)
    dest = base / "ga-audit-124" / pilot
    dest.mkdir(exist_ok=False, parents=True)
    write(dest / "audit.json", dict(manifest=manifest, **proof))
    seal(dest)
    print(pilot, proof["trials"], proof["measured"])


if __name__ == "__main__":
    export(sys.argv[1])

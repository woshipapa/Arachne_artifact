"""Verify the exact per-rank FlexSP initialization union against the sealed plan."""

import json
import math
from pathlib import Path
from audit205_b300 import ROOT, EXP, check, load, lines, digest
from audit205_cell import write


def prove(data, plan, strict):
    (meta,) = [r for r in data if r["kind"] == "replay"]
    rows = plan["models"][meta["model"]]["cells"][meta["dataset"]]
    check(
        len(rows) == 60
        and list(plan["arms"]) == meta["arms"]
        and len(plan["arms"]) == 5,
        "replay contract",
    )
    (prime,) = [r for r in data if r["kind"] == "prime"]
    steps = [r for r in data if r["kind"] == "iteration"]
    check(
        len(steps) == 300
        and data.index(prime) < data.index(steps[0])
        and len(prime["ranks"]) == 8
        and prime["depth"] == 1,
        "prime boundary",
    )
    check(
        [r["index"] for r in steps] == [i // 5 for i in range(300)]
        and all(
            sorted(q["arm"] for q in steps[i : i + 5]) == sorted(meta["arms"])
            for i in range(0, 300, 5)
        ),
        "input coverage",
    )
    expected = [set() for _ in range(8)]
    for i, row in enumerate(rows):
        check(row["case"]["index"] == i, "noncanonical input order")
        for a in meta["arms"]:
            g = row["actions"][a]["groups"]
            check(
                sorted(r for gang in g for r in gang["ranks"]) == list(range(8)),
                "rank partition",
            )
            for gang in g:
                w = gang["sp"]
                check(w == len(gang["ranks"]) and w in (1, 2, 4, 8), "group width")
                for slot in gang["slots"]:
                    s = row["case"]["lengths"][slot]
                    for r in gang["ranks"]:
                        expected[r].add((w, s))
    seal = []
    energies = []
    durations = []
    for i, q in enumerate(prime["ranks"]):
        valid = sorted(expected[i])
        check(valid and q["shapes"] == [list(x) for x in valid], "prime shape mismatch")
        check(math.isfinite(q["seconds"]) and q["seconds"] > 0, "bad priming duration")
        seal.append(valid)
        durations.append(q["seconds"])
        if strict:
            check(
                q["rank"] == i
                and q["t0_ns"]
                < q["t1_ns"]
                < min(r["records"][i]["t0_ns"] for r in steps)
                and q["e0_mj"]
                < q["e1_mj"]
                <= min(r["records"][i]["e0_mj"] for r in steps)
                and math.isclose(q["seconds"], (q["t1_ns"] - q["t0_ns"]) / 1e9),
                "prime overlap",
            )
            energies.append((q["e1_mj"] - q["e0_mj"]) / 1000)
    if strict:
        check(
            max(q["t1_ns"] for q in prime["ranks"])
            < min(q["t0_ns"] for q in steps[0]["records"]),
            "cross-rank overlap",
        )
    return dict(
        global_shapes=len(set.union(*expected)),
        rank_counts=[len(s) for s in expected],
        union_sha256=digest(json.dumps(seal, separators=(",", ":")).encode()),
        duration_s=max(durations),
        excluded_j=math.fsum(energies) if strict else None,
        depth=prime["depth"],
        measured_depth="all layers",
        counters_verified=strict,
        scope="Sorted union of (SP, document length) per rank on both warmup and measured inputs, prior to iteration zero.",
    )


def analyze(n):
    raw = ROOT / "results" / EXP / f"run-{n}/artifacts/outputs"
    details = load(raw / "details.json")
    block = details["block"]
    check(block["worker"] == "flex/replay.py" and block["run"] == n, "wrong worker")
    plan = (
        ROOT
        / "experiments"
        / EXP
        / "b300v58"
        / next(v for v in block["argv"] if v.endswith("/plan.json")).removeprefix(
            "@SRC@/"
        )
    )
    log = raw / "iter_progress.jsonl"
    data = lines(log)
    check(
        block["plan_sha256"] == digest(plan.read_bytes()) == data[1]["plan_sha256"],
        "plan drift",
    )
    return dict(
        run=n,
        code_sha=details["sha"],
        plan_sha256=block["plan_sha256"],
        raw_sha256=digest(log.read_bytes()),
        **prove(data, load(plan), "cycle_sha256" in block),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, analyze(args.run))

"""Binding for the peer-reviewed, immutable eight-card Arachne inputs."""

from functools import lru_cache
from pathlib import Path
import hashlib
import json
import math

TAPE = (
    Path(__file__).resolve().parents[4]
    / "references/side_a_clockstrider_canonical_tapes_and_r108/canonical_tapes/arachne_stages_w8_w16.json"
)
TAPE_SHA256 = "0c1a5304b07364f8bbdac04da19d1576f48a39bb2b9527df14b7c7e226184476"
STAGES = {"360p": "Stage1_360p", "720p": "Stage2_720p", "1080p": "Stage3_1080p_F57"}
VALIDATE = {"360p": (33, 97), "720p": (25, 81, 105), "1080p": (17, 45)}
CLOCKS = {"boost": 0, "locked_low_dit": 1350, "locked_low_vae": 1650}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(record):
    return hashlib.sha256(
        json.dumps(record, separators=(",", ":"), sort_keys=True).encode()
    ).hexdigest()


@lru_cache(None)
def world():
    data = TAPE.read_bytes()
    check(hashlib.sha256(data).hexdigest() == TAPE_SHA256, "Arachne input drift")
    obj = json.loads(data)["worlds"]["8"]
    check(len(obj) == 9, "missing W8 stage")
    for stage in STAGES.values():
        series = [
            [[f for b, f in row["clips"]] for row in v["iters"]]
            for k, v in obj.items()
            if k.endswith("__" + stage)
        ]
        check(
            len(series) == 3 and series[0] == series[1] == series[2],
            "frame tapes differ",
        )
    return obj


def cell(model, res):
    name = model + "__" + STAGES[res]
    stage = world()[name]
    check(stage["model"] == model and stage["world_size"] == 8, "wrong cell")
    rows = stage["iters"]
    check(len(rows) == 60, "incomplete tape")
    for i, r in enumerate(rows):
        # The frozen 1080p source omits ID 35 and ends at ID 60.
        # Alternate arms by tape position, preserve original IDs in receipts.
        src = i + int(res == "1080p" and i >= 35)
        check(
            r["iter"] == src and r["warmup"] is (i < 10) and len(r["clips"]) == 4,
            "invalid 10 + 50 DP4 sequence",
        )
        check(
            all(
                (b == 1 or model == "hunyuan_60l" and 1 <= b <= 6)
                and 0 < f <= (57 if res == "1080p" else 129)
                for b, f in r["clips"]
            ),
            "batch or frame drift",
        )
    return stage


def inputs(model, res):
    rows = []
    for i, r in enumerate(cell(model, res)["iters"]):
        clips = [(b, f, r["h"], r["w"]) for b, f in r["clips"]]
        rows.append(
            dict(
                iter=i,
                source_iter=r["iter"],
                clips=clips,
                source=clips,
                phase="warmup" if r["warmup"] else "measure",
            )
        )
    return rows


def provenance(model, res):
    stage = cell(model, res)
    frames = [[f for b, f in r["clips"]] for r in stage["iters"]]
    return dict(
        world_size=8,
        cell=model + "__" + STAGES[res],
        tape_sha256=TAPE_SHA256,
        iters_sha256=sha(stage["iters"]),
        frame_sha256=sha(frames),
        anchors_sha256=sha(stage["anchors_template"]),
        clock_roles=CLOCKS,
    )


def design(model, res, rungs, widths, heads, hw):
    stage = cell(model, res)
    check(
        tuple(stage["pure_ulysses_sps"]) == widths
        and all(math.gcd(heads, width) == width for width in widths),
        "Ring fallback",
    )
    check(all((r["h"], r["w"]) == hw for r in stage["iters"]), "resolution mismatch")
    train = {}
    for p in stage["anchors_template"]:
        op, width, role = p["task_type"], p["sp"], p["clock_role"]
        check(
            p["model"] == model
            and p["resolution"] == res
            and (p["h"], p["w"]) == hw
            and width in widths
            and role in ("boost", "locked_low_" + op.lower()),
            "unexpected anchor",
        )
        key = (op, p["batch"], p["frames"], *hw, width, CLOCKS[role])
        check(
            key not in train and p["frames"] not in VALIDATE[res],
            "anchor/holdout overlap",
        )
        train[key] = ["native", "cs"] if not key[-1] else ["cs"]
    jobs = dict(train)
    for op in ("VAE", "DIT"):
        (low,) = [k for k in train if k[0] == op and k[-1]]
        boost = [k for k in train if k[0] == op and not k[-1]]
        check(
            len(boost) == len(widths) + 2
            and {k[5] for k in boost} == set(widths)
            and low[:-1] + (0,) in boost,
            "not sparse or missing low pair",
        )
        for f in VALIDATE[res]:
            (b,) = {b for r in stage["iters"] for b, frame in r["clips"] if frame == f}
            jobs[(op, b, f, *hw, low[5], 0)] = ["held"]
        for freq in rungs:
            if freq and freq != low[-1]:
                jobs[low[:-1] + (freq,)] = ["held"]
    check(len(set(rungs)) == len(rungs), "rung duplicate")
    for k in sorted(
        jobs, key=lambda t: (rungs.index(t[-1]) if t[-1] in rungs else -1, t)
    ):
        if k[-1] in rungs:
            yield k, jobs[k]

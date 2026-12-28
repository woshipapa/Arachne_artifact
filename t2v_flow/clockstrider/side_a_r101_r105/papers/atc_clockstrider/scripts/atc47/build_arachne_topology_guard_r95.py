#!/usr/bin/env python3
"""Filter an R76 Stage 2 replay using only its sparse R72 Boost scores and DiT mesh."""

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_arachne_3model_monotonic_r72 as r72  # noqa: E402

ROOT = r72.NOTES / "r76_arachne_turnkey"
INPUTS = ROOT / "h100_9of9_per_cell_s2"
PILOT = ROOT / "h100_arachne_9of9_bundle/merged_h100_r76.jsonl"
DEFAULT = INPUTS / "h100_8g__cogvideox_5b__Stage1_360p.json"
OUTPUT = r72.NOTES / "r95_cogvideox_360p_topo_guard"
require = r72.core.require


def fit(stage, pilot=PILOT):
    model = stage["stage"].split("__")[0]
    (resolution,) = (res for res in r72.RESOLUTIONS if res in stage["stage"])
    keys = r72.anchor_design(stage, resolution)["cs"]
    rows = {}
    with pilot.open() as stream:
        for row in map(json.loads, stream):
            if row["kind"] != "measured_knot":
                continue
            key = tuple(row[field] for field in r72.r45.KEY)
            if key in keys:
                require(
                    key not in rows and row["status"] == "ok", "invalid sparse knot"
                )
                rows[key] = r72.g.measurement(row)
    require(len(rows) == len(keys), "incomplete CS pilot")
    physics = r72.Physics({k: rows[k] for k in keys}, 8)
    physics.model = model
    return physics


def rings(tasks, heads):
    # Keep the occurrence suffix (_rN) so repeated equal shapes stay distinct.
    return {
        t["name"].rsplit("_g", 1)[0]
        for t in tasks
        if t["args"]["task_type"] == "DIT" and heads % len(t["gpus"])
    }


def boost(tasks):
    return [dict(t, args=dict(t["args"], target_sm_mhz=0)) for t in tasks]


def guard(source, physics):
    """Return an audited copy and one decision per plan, including warmups."""
    require(source["status"] == "READY", "blocked input")
    config, _ = r72.d.preflight(source, 8)
    require(config["stage"].split("__")[0] == physics.model, "model mismatch")
    heads = r72.r9.MODELS[physics.model][1]
    result = copy.deepcopy(source)
    decisions = []
    for pair in result["receipts"]["plans"]:
        base = pair["arms"]["native"]["tasks"]
        cs = pair["arms"]["cs"]
        candidate = cs["tasks"]
        changed = r72.r9.placement_hash(base) != r72.r9.placement_hash(candidate)
        native = r72.materialize(base, physics, 8)["forecast"]
        proposed = r72.materialize(boost(candidate), physics, 8)["forecast"]
        weak = changed and r72.core.weak(proposed, native)
        new = rings(candidate, heads) - rings(base, heads)
        keep = weak and not new
        decisions.append(dict(changed=changed, weak=weak, new=len(new), keep=keep))
        if not keep:
            # R91 substitutes Native at Boost, including on DVFS-only proposals.
            cs["tasks"] = copy.deepcopy(base)
            cs["selected_seed"] = None
    r72.d.preflight(result, 8)
    return result, decisions


def build(path=DEFAULT, out=OUTPUT):
    source = json.loads(path.read_bytes())
    result, decisions = guard(source, fit(source["stage"]))
    data = (
        json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode()
    digest = hashlib.sha256(data).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    target = out / path.name
    sums = out / "SHA256SUMS"
    require(target.resolve() != path.resolve(), "output must differ from input")
    manifest = f"{digest}  {target.name}\n".encode()
    files = [(target, data), (sums, manifest)]
    for dest, raw in files:
        if dest.exists():
            require(dest.read_bytes() == raw, f"different output exists at {dest}")
    for dest, raw in files:
        if not dest.exists():
            with dest.open("xb") as stream:
                stream.write(raw)
    return dict(
        bundle=target.name, sha256=digest, kept=sum(d["keep"] for d in decisions[10:])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument(
        "--out", type=Path, default=OUTPUT, help="one directory per cell"
    )
    args = parser.parse_args()
    print(json.dumps(build(args.input, args.out)))

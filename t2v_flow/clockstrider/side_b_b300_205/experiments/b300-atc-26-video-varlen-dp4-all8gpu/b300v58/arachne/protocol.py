"""B300, D58 protocol. All coordinates are B,F,H,W except upstream task names."""

import hashlib
import json
from pathlib import Path

REFERENCE = (
    Path(__file__).resolve().parents[4]
    / "references/side_a_clockstrider_r100_r105/papers/atc_clockstrider/scripts"
)
PINS = {
    "atc47/arachne_d46_models.py": "9ea31659f4105eb74abe375541cc060d9d281eeb53fccc81baf370a86311e9f7",
    "atc47/exec_arachne_upstream_flow_r102.py": "97a7d29e1edc146a96ee81427ad6707a2074f07e0c9177817ccb0b5b18de6497",
    "common/arachne_runtime_broker_r102.py": "0019fc191f62d79529c76ccf954cef96bb7f9754e3fe120efc3be7c344020788",
}
MODELS = {
    "wan21_1_3b": (30, 12, 128),
    "cogvideox_5b": (42, 48, 64),
    "hunyuan_60l": (60, 24, 128),
}
SP = {
    "wan21_1_3b": (1, 2, 3, 4, 6),
    "cogvideox_5b": (1, 2, 3, 6),
    "hunyuan_60l": (2, 4, 6, 8),
}
HW = {"360p": (352, 656), "720p": (1280, 720), "1080p": (1072, 1936)}
RUNGS = (0, 1350, 1500, 1650, 1800)
ARMS = ("Native", "L1", "L2", "L1+L2", "Closed")
WORLD = 8
TDP = 1100.0
TAGS = dict(
    recompute="non_reentrant_per_block",
    vae_mode="D46_frozen_no_grad",
    cpu_offload=False,
    gradient_offload=False,
    offload_ms=0.0,
    reload_ms=0.0,
    gradient_policy="bf16_micrograd_copy_then_add",
    precision="bf16",
    world=WORLD,
    attention="pure_ulysses",
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def keys(model, res, rungs):
    from canonical import design

    require(set(rungs) <= set(RUNGS), "unsupported clock")
    yield from design(model, res, rungs, SP[model], MODELS[model][1], HW[res])


def phase_key(task):
    b, f, w, h = map(int, task["name"].split("_")[:4])
    return task["args"]["task_type"], b, f, h, w, len(task["gpus"])


def make_task(key, slot, ranks):
    op, b, f, h, w, sp = key[:6]
    require(len(ranks) == sp, "SP mismatch")
    name = f"{b}_{f}_{w}_{h}_r{slot}_{op}"
    return dict(
        name=name,
        gpus=list(ranks),
        dependencies=[],
        args=dict(task_type=op, slot=slot, sp=sp),
    )

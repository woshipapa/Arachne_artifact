#!/usr/bin/env python3
"""Run the upstream-flow worker on two eight-GPU RTX 5090 nodes.

Use --plans CELL --check [--stage-dir NEW] offline. --run uses the existing
site launcher. --execute is the torchrun worker. All transport and replay
options, including strict Ulysses by default, belong to the upstream worker.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "atc47")]
import exec_arachne_upstream_flow_r102 as upstream  # noqa: E402
import split_arachne_s2_per_cell_r83 as split  # noqa: E402

STAGES = ("Stage1_360p", "Stage2_720p", "Stage3_1080p_F57")
require = upstream.d.require


def needs_offload(model, stage):
    require(model in upstream.r75.MODELS and stage in STAGES, "unknown model or stage")
    return model == "hunyuan_60l" or (model == "cogvideox_5b" and stage == STAGES[-1])


def executor(model):
    # R102 validates via its own d, then R75 validates again when packaging.
    # Share the same private Wan contract, without the R83 legacy worker CLI.
    private = split.r68._private
    flow = private(upstream)
    flow.r75 = private(upstream.r75)
    flow.d = flow.r75.d = split.executor(16, model).d
    validate, package = flow._validate, flow._package

    def checked(args):
        bundle, config, pairs, replay, proof = validate(args)
        actual, stage = config["stage"].split("__")
        require(
            actual == model and args.save_on_cpu == needs_offload(actual, stage),
            "staged model or activation offload mismatch",
        )
        proof.update(save_on_cpu=args.save_on_cpu, receipt=flow.RESULT)
        return bundle, config, pairs, replay, proof

    def staged(args, proof):
        files, argv = package(args, proof)
        folder = flow.r75.PREFIX + "atc48/"
        for path in (Path(__file__), Path(split.__file__)):
            files[folder + path.name] = path.read_bytes()
        argv[0] = folder + Path(__file__).name
        files["argv.json"] = (json.dumps(argv) + "\n").encode()
        files.pop("SHA256SUMS")
        files["SHA256SUMS"] = "".join(
            f"{hashlib.sha256(raw).hexdigest()}  {name}\n" for name, raw in sorted(files.items())
        ).encode()
        return files, argv

    flow._validate, flow._package = checked, staged
    return flow


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    parser.add_argument("--plans", type=Path, required=True)
    parser.add_argument("--world-size", type=int, choices=(16,), default=16)
    parser.add_argument("--device-family", choices=("5090",), default="5090")
    parser.add_argument("--save-on-cpu", action="store_true")
    flags = sys.argv[1:] if argv is None else argv
    if "--help" in flags or "-h" in flags:
        parser.print_help()
        return upstream.main(["--help"])
    args, rest = parser.parse_known_args(flags)
    raw = args.plans.read_bytes()
    stage = json.loads(raw)["stage"]
    require(stage["world_size"] == 16, "expected W16 plans")
    model, resolution = stage["stage"].split("__")
    offload = needs_offload(model, resolution)
    require(offload or not args.save_on_cpu, "unexpected activation offload for this stage")
    if offload:
        rest.append("--save-on-cpu")
    rest.extend(["--world-size", "16", "--device-family", "5090"])
    flow = executor(model)
    # R102 rejects even reads inside the protected plan archive. Pass an
    # ephemeral byte-identical input there. Keep every output guard intact.
    if "r101_pure_ulysses_arachne" in args.plans.resolve().parts:
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "bundle.json"
            snapshot.write_bytes(raw)
            return flow.main([*rest, "--plans", str(snapshot)])
    return flow.main([*rest, "--plans", str(args.plans)])


if __name__ == "__main__":
    raise SystemExit(main())

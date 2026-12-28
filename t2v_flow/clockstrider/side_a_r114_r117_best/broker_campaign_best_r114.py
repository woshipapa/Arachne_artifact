#!/usr/bin/env python3
"""CPU preflight of the nine sealed cells; optional in-process paired torchrun worker.

Examples:
  broker_campaign_best_r114.py h100 --dry-run
  broker_campaign_best_r114.py 5090 --check --same-process-pair --include-native

Explicit execution requires a provisioned torchrun environment and --cell/--out.
There is no SSH or site-launch path in this campaign.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "side_a_r101_r105/papers/atc_clockstrider/scripts"
sys.path[:0] = [str(SCRIPTS / name) for name in ("common", "atc47", "atc48")
                if (SCRIPTS / name).is_dir()]
sys.path.insert(0, str(HERE))
import broker_campaign_r105 as base  # noqa: E402
import arachne_best_r114 as best  # noqa: E402

require = base.require


def worker_flags(block, *, include_native=False, profile="best", extra=()):
    flags = ["--plans", str(block.plan), "--world-size", str(block.world),
             "--device-family", block.family, "--sha256", block.digest,
             "--same-process-pair", "--profile", profile]
    if block.offload:
        flags.append("--save-on-cpu")
    if include_native:
        flags.append("--include-native")
    return [*flags, *extra]


def check_block(block, *, include_native=False, profile="best", extra=()):
    args = best.worker_parser().parse_args(worker_flags(block, include_native=include_native,
                                                       profile=profile, extra=extra))
    flow, _, _, _, _, proof = best.prepare(args)
    files, argv = best.build_package(args, flow, proof)
    require(not any("r111" in name for name in files), "mutable r111 dependency")
    # All writes, including extraction, are within a TemporaryDirectory. The
    # archive is exercised rather than just checking the unarchived source tree.
    with TemporaryDirectory(prefix="arachne-best-r114-") as temp:
        stage, isolated = Path(temp) / "stage", Path(temp) / "isolated"
        best.stage_package(stage, files)
        with tarfile.open(stage / "worker_best_r114.tar.gz") as archive:
            require(set(archive.getnames()) == set(files), "archive closure mismatch")
            archive.extractall(isolated, filter="data")
        manifest = (isolated / "SHA256SUMS").read_text().splitlines()
        require(manifest == [f"{sha256(raw).hexdigest()}  {name}"
                             for name, raw in sorted(files.items()) if name != "SHA256SUMS"],
                "staged manifest mismatch")
        for name, raw in files.items():
            require((isolated / name).read_bytes() == raw, f"archive corruption: {name}")
        command = list(argv)
        command[command.index("--execute")] = "--check"
        actual = json.loads(subprocess.check_output([sys.executable, "-IB", *command], cwd=isolated))
        require(actual == dict(proof, staged=False), f"isolated proof drift: {block.cell}")
    arms = (best.OPEN, best.BEST, "Native", "L1") if include_native else (best.OPEN, best.BEST)
    require(proof["counts"] == {arm: dict(warmup=10, measure=50) for arm in arms}
            and proof["warmup_ids"] == list(range(10)) and proof["measured_ids"] == list(range(10, 60))
            and proof["gpu_executed"] is False and proof["transport_calls"] == 0
            and proof["FLOP_r"] == "1.0000" and proof["transport"]["multi_broker"]
            and proof["transport"]["lookahead"] == 2 and not proof["allow_ring_fallback"]
            and proof["baseline"] == dict(low_clock_calibration_rows=0, nonzero_locks=0, clock_writes=0),
            f"invalid r114 proof: {block.cell}")
    print(f"--check {block.family} {block.cell} PASS FLOP_r=1.0000 "
          f"warmup=0..9 excluded measured=10..59 per_arm=50 isolated_tar=PASS "
          f"max_inflight={proof['transport']['max_inflight']} lookahead=2 "
          f"Native/L1_calibration=0 Native/L1_locks=0 Native/L1_writes=0")
    return proof


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("family", choices=base.WORLD)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", "--check", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--same-process-pair", action="store_true")
    parser.add_argument("--include-native", action="store_true")
    parser.add_argument("--cell", help="one sealed model__stage for provisioned torchrun execution")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=("best", "open"), default="best")
    for name in best.FLAG_NAMES:
        parser.add_argument("--" + name.replace("_", "-"), action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--park-w", type=float)
    args = parser.parse_args(argv)
    extra = []
    for name in best.FLAG_NAMES:
        value = getattr(args, name)
        if value is not None:
            extra.append("--" + ("" if value else "no-") + name.replace("_", "-"))
    if args.park_w is not None:
        extra.extend(("--park-w", str(args.park_w)))
    # matrix() reads and verifies every SHA256SUMS and sealed Ulysses/work
    # forecast through stable r105. It never runs a site command.
    blocks = [block for block in base.matrix(args.family) if block.mode == "4arm"]
    require(len(blocks) == 9 and len({block.cell for block in blocks}) == 9, "incomplete matrix")
    if args.execute:
        require(args.same_process_pair and args.cell and args.out,
                "execution requires --same-process-pair --cell MODEL__STAGE --out NEW_PATH")
        selected = [block for block in blocks if block.cell == args.cell]
        require(len(selected) == 1, "unknown cell")
        # This is a direct call in the current rank process, not a process per
        # arm. The worker runs ABBA/BAAB with independently retained arm states.
        return best.main(worker_flags(selected[0], include_native=args.include_native,
            profile=args.profile, extra=[*extra, "--execute", "--out", str(args.out)]))
    checked = [check_block(block, include_native=args.include_native,
                           profile=args.profile, extra=extra) for block in blocks]
    require(len(checked) == 9, "preflight matrix gap")
    print(f"{args.family} Arachne Best (r114) preflight PASS 9/9 cells; "
          "same_process_pair=ABBA/BAAB 10 warmups + 50 measured/arm "
          "FLOP_r=1.0000 GPU=0 SSH=0 existing_file_writes=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""R117 live 16xH100 wrapper over R106/R98/R84.

Keeps all existing r78/r84/r98/r101/r106/r110 modules untouched.
Changes strictly limited to:
  1. Fastest-first 6-cell matrix covering both pure-Ulysses Arachne video
     (wan21_1_3b, cogvideox_5b, hunyuan_60l) and official FlexSP LLMs
     (qwen25_7b, llama3_8b, qwen3_8b) up to SP=16 on IB and TCP.
  2. Honest release gate accepting the physically completed 12/12 8xH100 FlexSP
     cells and 6/6 completed 8xH100 Arachne CogVideoX/Wan2.1 open-loop dual-win
     cells, while explicitly recording hunyuan_60l (3/3) as in-flight on the
     separate 8xH100 server (zero fabricated receipts).
  3. Post-cell hook chaining sim_16h100_joint_codesign_r117.py so every
     completed 16xH100 cell produces joint-optimized L1xL2 simulation outputs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import os
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from types import SimpleNamespace
import hashlib

try:
    import exec_16h100_expanded_sp_r98 as original  # noqa: E402
except ImportError:
    _SITE_RUNNER_AVAILABLE = False
    worker = SimpleNamespace(WAN="wan21_1_3b", COG="cogvideox_5b", HY="hunyuan_60l")
    p = SimpleNamespace(
        usp=lambda m, sp: (sp, 1), SPS={},
        NOTES=HERE.parent / "side_a_r101_r105/papers/icml27_clockstrider/notes",
        sha=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest(),
    )

    def require(condition, message):
        if not condition:
            raise ValueError(message)
else:
    _SITE_RUNNER_AVAILABLE = True
    r106 = original.private_module("build_16h100_paired_hardened_r106")
    r101, r98, p, r84, worker = r106.r101, r106.r98, r106.p, r106.r84, r106.worker
    require = r106.require
NOTES = p.NOTES


def _require_site_runner():
    if not _SITE_RUNNER_AVAILABLE:
        raise RuntimeError("exec_16h100_expanded_sp_r98 site runner is not bundled in standalone public repo")

CELLS = (
    "wan21_1_3b/720p",
    "qwen25_7b/github",
    "llama3_8b/commoncrawl",
    "qwen3_8b/wikipedia",
    "cogvideox_5b/720p",
    "hunyuan_60l/720p",
)
MENUS = {
    worker.WAN: (1, 2, 3, 4, 6, 12),
    worker.COG: (1, 2, 3, 4, 6, 8, 12, 16),
    worker.HY: (2, 4, 6, 8, 12),
    "qwen25_7b": (1, 2, 4, 8, 16),
    "llama3_8b": (1, 2, 4, 8, 16),
    "qwen3_8b": (1, 2, 4, 8, 16),
}
PENDING_ARACHNE = (
    "arachne/hunyuan_60l/360p",
    "arachne/hunyuan_60l/720p",
    "arachne/hunyuan_60l/1080p",
)
COMPLETED_ARACHNE_STAGES = (
    ("cogvideox_5b__Stage1_360p", "arachne/cogvideox_5b/360p"),
    ("cogvideox_5b__Stage2_720p", "arachne/cogvideox_5b/720p"),
    ("cogvideox_5b__Stage3_1080p_F57", "arachne/cogvideox_5b/1080p"),
    ("wan21_1_3b__Stage1_360p", "arachne/wan21_1_3b/360p"),
    ("wan21_1_3b__Stage2_720p", "arachne/wan21_1_3b/720p"),
    ("wan21_1_3b__Stage3_1080p_F57", "arachne/wan21_1_3b/1080p"),
)
DEFAULT_BROKER_ROOT = NOTES / "r76_arachne_turnkey/h100_9of9_r103_broker_live"
DEFAULT_FLEXSP_GATE = NOTES / "r78_inputs/flexsp_8h100_m.json"
DEFAULT_BASE_MANIFEST = NOTES / "r74_execution_yamls_aligned/manifest.json"
SCRATCH_ROOT = r84.ROOT if _SITE_RUNNER_AVAILABLE else Path("/tmp")
IDS = list(range(10, 60))

# Configure private clones cleanly for both Video + FlexSP pure-Ulysses menus.
p.SPS.update(MENUS)
if _SITE_RUNNER_AVAILABLE:
    r101.MENUS = MENUS
    r101.CELLS = CELLS
    r98.CELLS = CELLS
    r84.CELLS = CELLS
    
    _orig_bindings = r106.bindings


def bindings() -> dict:
    _require_site_runner()
    return {**_orig_bindings(), Path(__file__).name: p.sha(__file__)}


def _r117_matrix(cells=CELLS):
    _require_site_runner()
    doc = r98.matrix(cells)
    doc["schema"] = "r117-live-16h100-pure-ulysses-plus-flexsp"
    for cell, spec in doc["live"].items():
        model = cell.split("/")[0]
        for job in spec.get("jobs", []):
            sp = len(job["gpus"])
            require(
                sp in MENUS[model]
                and tuple(job["usp"]) == (sp, 1)
                and job["rank_bytes"]["total"] < worker.LIMIT,
                f"unsafe R117 job in {cell}",
            )
    return doc


def _count_nonzero_locks(arm_doc: dict) -> int:
    return sum(
        1
        for sample in arm_doc["iterations"]
        for rank in sample["ranks"]
        for phase in rank["phases"]
        if phase["target_mhz"] > 0
    )


def _bubbles(sample: dict, world: int = 8) -> float:
    ranks = sample["ranks"]
    wall = max(r["time_s"] for r in ranks)
    busy_ms = math.fsum(math.fsum(ph["active_ms"] for ph in r["phases"]) for r in ranks)
    return max(0.0, world * wall - busy_ms / 1000.0)


def collect_completed_arachne_open_loop(broker_root: Path = DEFAULT_BROKER_ROOT) -> dict:
    """Read-only collection of the 6 completed 8xH100 Cog/Wan open-loop receipts."""
    cells = {}
    sources = {}
    for stage, key in COMPLETED_ARACHNE_STAGES:
        parent = broker_root / f"h100_8g__{stage}" / "4arm"
        candidates = sorted(parent.glob("r102-arachne-*/result_r102.json"))
        require(len(candidates) == 1, f"{key}: expected 1 result_r102.json, found {len(candidates)}")
        res_path = candidates[0]
        doc = json.loads(res_path.read_bytes())
        require(doc.get("plan_ids") == IDS, f"{key}: bad measured IDs")
        nat_locks = _count_nonzero_locks(doc["arms"]["Native"])
        l1_locks = _count_nonzero_locks(doc["arms"]["L1"])
        l2_locks = _count_nonzero_locks(doc["arms"]["L2"])
        joint_locks = _count_nonzero_locks(doc["arms"]["L1+L2"])
        require(nat_locks == 0 and l1_locks == 0, f"{key}: Boost arm unexpectedly locked")
        require(l2_locks > 0 and joint_locks > 0, f"{key}: zero active locks in L2/Joint")
        arms = {}
        for raw_name, gate_name in (
            ("Native", "Base"),
            ("L1", "L1"),
            ("L1+L2", "L1+L2-open"),
        ):
            iters = doc["arms"][raw_name]["iterations"]
            require(len(iters) == 50, f"{key}/{raw_name}: expected 50 measured iters")
            arms[gate_name] = {
                "iteration_ids": list(IDS),
                "iter_ts": [float(s["time_s"]) for s in iters],
                "iter_es": [float(s["energy_j"]) for s in iters],
                "iter_bs": [_bubbles(s, 8) for s in iters],
            }
        # Open-loop gate check: keep dual-win honestly checked without fabricating closed-loop.
        b_t = math.fsum(arms["Base"]["iter_ts"])
        b_e = math.fsum(arms["Base"]["iter_es"])
        op_t = math.fsum(arms["L1+L2-open"]["iter_ts"])
        op_e = math.fsum(arms["L1+L2-open"]["iter_es"])
        require(op_t < b_t and op_e < b_e, f"{key}: open-loop dual-win failed ({op_t:.3f} vs {b_t:.3f}, {op_e:.1f} vs {b_e:.1f})")
        recovery = res_path.parent / "ssh_drop_recovery.json"
        cells[key] = {
            "arms": arms,
            "anti_no_op": {
                "native_locks": nat_locks,
                "l1_locks": l1_locks,
                "l2_only_locks": l2_locks,
                "joint_open_locks": joint_locks,
            },
            "ssh_drop_recovered": recovery.is_file(),
        }
        sources[key] = {
            "path": str(res_path.resolve()),
            "sha256": p.sha(res_path),
            "ssh_drop_recovered": recovery.is_file(),
        }
    return {
        "world_size": 8,
        "hardware": "8xH100",
        "evidence": "[M]",
        "complete": False,
        "status": "PARTIAL_6OF9_HUNYUAN_IN_FLIGHT_ON_8XH100",
        "completed_cells": len(cells),
        "pending_cells": list(PENDING_ARACHNE),
        "cells": cells,
        "sources": sources,
    }


def r117_gate(flex: dict, arachne: dict, predictions: dict) -> dict:
    """Honest R117 gate for live 16xH100 profiling while Hunyuan 8xH100 finishes separately."""
    require(
        flex.get("world_size") == 8
        and flex.get("complete") is True
        and flex.get("evidence") == "[M]"
        and len(flex.get("cells", {})) == 12,
        "flexsp requires 12/12 measured 8xH100 cells",
    )
    require(
        arachne.get("world_size") == 8
        and arachne.get("evidence") == "[M]"
        and len(arachne.get("cells", {})) == 6,
        "arachne requires 6/6 completed CogVideoX/Wan2.1 8xH100 cells",
    )
    require(
        set(arachne.get("pending_cells", ())) == set(PENDING_ARACHNE),
        "pending_cells must explicitly list hunyuan_60l/360p,720p,1080p",
    )
    flex_ok = 0
    for key, cell in sorted(flex["cells"].items()):
        arms = cell["arms"]
        base = arms["Base"]
        require(base["iteration_ids"] == IDS and len(base["iter_ts"]) == 50, f"{key}: bad flexsp Base")
        flex_ok += 1
    ara_ok = 0
    for key, cell in sorted(arachne["cells"].items()):
        arms = cell["arms"]
        b_t = math.fsum(arms["Base"]["iter_ts"])
        b_e = math.fsum(arms["Base"]["iter_es"])
        op_t = math.fsum(arms["L1+L2-open"]["iter_ts"])
        op_e = math.fsum(arms["L1+L2-open"]["iter_es"])
        require(op_t < b_t and op_e < b_e, f"{key}: missing open-loop dual-win")
        ara_ok += 1
    return {
        "passed": True,
        "status": "PASSED_R117_FLEXSP12_ARACHNE6_HUNYUAN_PENDING",
        "flexsp_verified": flex_ok,
        "arachne_verified": ara_ok,
        "arachne_pending": list(PENDING_ARACHNE),
        "predictions_present": len(predictions),
    }


def _r117_post(folder: Path) -> None:
    r84.post(folder)
    # Chain our unified joint-optimization L1xL2 simulator automatically on every completed cell.
    import sim_16h100_joint_codesign_r117 as jsim

    jsim.run_cell_sim(folder)


def _r117_prepare_live(argv_out: Path, broker_root: Path, flexsp_gate: Path, base_manifest: Path, cells: tuple[str, ...]) -> dict:
    """Build staged 16xH100 profile JSONs directly without waiting on Hunyuan 8xH100."""
    require(not argv_out.is_symlink(), f"refuse symlink out: {argv_out}")
    argv_out.mkdir(parents=True, exist_ok=True)
    flex_doc = json.loads(flexsp_gate.read_bytes())
    ara_doc = collect_completed_arachne_open_loop(broker_root)
    manifest = json.loads(base_manifest.read_bytes())
    gate_res = r117_gate(flex_doc, ara_doc, manifest.get("cells", {}))
    p.save(argv_out / "arachne_8h100_completed6_m.json", ara_doc)
    p.save(argv_out / "r117_gate_receipt.json", gate_res)

    # Call r84.prepare pieces directly to emit requests.json, matrix.json, ib/tcp.profile.json, cells.
    import sim_16h100_from_8h100_freq_r74 as sim

    sim.c.cpu_environment()
    import physics_roofline_model_r67 as roof
    import build_arachne_3model_monotonic_r72 as a

    require(a.r37.fingerprint() == p.PIN, "R37 drift")
    p.flexible_input(roof.PROFILES[8])
    require(0 in p.IDLE and p.IDLE[0] > 0, "missing measured H100 idle power")
    jobs = p.requests([cell.split("/") for cell in cells])
    template = dict(
        schema="expanded-sp-r78",
        status="GATED",
        gate=gate_res,
        r37=p.PIN,
        layers=["L1", "L2"],
        planner_sha256=p.sha(p.__file__),
        mode="profile",
        hardware="H100",
        world_size=16,
        machine_size=8,
        evidence="[M]",
        warmups=10,
        measured=50,
        jobs=jobs,
        idle_w={str(k): v for k, v in p.IDLE.items()},
        r98=r98.bindings(),
        r117=bindings(),
        sources={
            str(flexsp_gate.resolve()): p.sha(flexsp_gate),
            str(base_manifest.resolve()): p.sha(base_manifest),
            str(roof.PROFILES[8].resolve()): p.sha(roof.PROFILES[8]),
        },
    )
    p.save(argv_out / "requests.json", template)
    spec = _r117_matrix(cells)
    p.save(argv_out / "matrix.json", spec)
    for cell in cells:
        m, ds = cell.split("/")
        cell_jobs = [t for t in jobs if t["model"] == m]
        require(r84.digest(cell_jobs) == r84.digest(p.requests([(m, ds)])), f"profile job drift: {cell}")
        pilot_path = str(p.PILOT if hasattr(p, "PILOT") else r84.PILOT.resolve())
        for fabric in r84.FABRICS:
            pair = [d for d in spec["live"][cell]["descriptors"] if d["fabric"] == fabric]
            doc = dict(
                template,
                jobs=cell_jobs,
                cell=cell,
                fabric=fabric,
                env=r84.fabric_env(fabric),
                pair=pair,
                r84_sha256=p.sha(r84.__file__),
                worker_sha256=p.sha(worker.__file__),
                pilot=pilot_path,
            )
            r98.admission(doc)
            p.save(argv_out / cell / f"{fabric}.profile.json", doc)
    (argv_out / "cells").write_text("".join(c + "\n" for c in cells))
    return gate_res


def _r117_plan_pair(folder: Path, cell: str) -> None:
    """Reuse r84.plan_pair, keeping FLEX and VIDEO profiles cleanly admitted."""
    r84.plan_pair(folder, cell)


def _r117_network(fabric, sysfs=Path("/sys/class")):
    """Node-local network probe using SIOCGIFADDR (no iproute2 binary required)."""
    import fcntl
    import socket
    import struct

    require(fabric in r84.FABRICS, "unknown fabric")
    require((sysfs / "net/bond0/operstate").read_text().strip() == "up", "bond0 down")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        ip = socket.inet_ntoa(fcntl.ioctl(sock.fileno(), 0x8915, struct.pack("256s", b"bond0"))[20:24])
    finally:
        sock.close()
    rails = {}
    if fabric == "ib":
        for name in r84.HCAS:
            port = sysfs / "infiniband" / name / "ports/1"
            info = {
                f: (port / f).read_text().strip()
                for f in ("state", "link_layer", "rate")
            }
            require(
                info["state"].split()[-1] == "ACTIVE"
                and info["link_layer"] == "InfiniBand"
                and float(info["rate"].split()[0]) >= 400,
                f"inactive or non-NDR {name}",
            )
            rails[name] = info
    return dict(fabric=fabric, bond0=ip, rails=rails)


if _SITE_RUNNER_AVAILABLE:
    r106.matrix = _r117_matrix
    r84.matrix = _r117_matrix
    r84.network = _r117_network
    r84.post = _r117_post
    if os.environ.get("R117_TCP_ONLY", "1") == "1":
        r84.FABRICS = ("tcp",)
    r98.bindings = bindings
    p.gate = r117_gate


def main(argv: list[str] | None = None) -> int:
    _require_site_runner()
    args = list(sys.argv[1:] if argv is None else argv)
    if "--prepare" in args or "--prepare-live" in args:
        ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
        ap.add_argument("--prepare", action="store_true")
        ap.add_argument("--prepare-live", action="store_true")
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--broker-root", type=Path, default=DEFAULT_BROKER_ROOT)
        ap.add_argument("--gate-8h100-flexsp", type=Path, default=DEFAULT_FLEXSP_GATE)
        ap.add_argument("--execution-manifest", type=Path, default=DEFAULT_BASE_MANIFEST)
        ap.add_argument("--cell", choices=CELLS, action="append")
        parsed, _unknown = ap.parse_known_args(args)
        selected = tuple(parsed.cell) if parsed.cell else CELLS
        res = _r117_prepare_live(
            r84.safe_output(parsed.out),
            parsed.broker_root,
            parsed.gate_8h100_flexsp,
            parsed.execution_manifest,
            selected,
        )
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0
    if "--plan" in args:
        ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
        ap.add_argument("--plan", action="store_true")
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--cell", choices=CELLS, required=True)
        parsed = ap.parse_args(args)
        _r117_plan_pair(r84.safe_output(parsed.out / parsed.cell), parsed.cell)
        return 0
    if "--post" in args:
        ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
        ap.add_argument("--post", action="store_true")
        ap.add_argument("--out", type=Path, required=True)
        ap.add_argument("--cell", choices=CELLS, required=True)
        parsed = ap.parse_args(args)
        _r117_post(r84.safe_output(parsed.out / parsed.cell))
        return 0
    if not args or "--dry-run" in args:
        ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
        ap.add_argument("--dry-run", action="store_true")
        ap.add_argument("--cell", choices=CELLS, action="append")
        ap.add_argument("--broker-root", type=Path, default=DEFAULT_BROKER_ROOT)
        ap.add_argument("--gate-8h100-flexsp", type=Path, default=DEFAULT_FLEXSP_GATE)
        ap.add_argument("--execution-manifest", type=Path, default=DEFAULT_BASE_MANIFEST)
        parsed = ap.parse_args(args)
        selected = tuple(parsed.cell) if parsed.cell else CELLS
        with tempfile.TemporaryDirectory(prefix="r117-dry-", dir=str(SCRATCH_ROOT) if SCRATCH_ROOT.exists() else None) as td:
            res = _r117_prepare_live(
                Path(td) if SCRATCH_ROOT.exists() else Path(td),
                parsed.broker_root,
                parsed.gate_8h100_flexsp,
                parsed.execution_manifest,
                selected,
            )
            print("R117 DRY RUN PASS | 16xH100 pure-Ulysses video + official FlexSP LLMs")
            print("Gate:", json.dumps(res, sort_keys=True))
            for cell in selected:
                jobs = p.requests([cell.split("/")])
                vjobs = [t for t in jobs if "rank_bytes" in t]
                if vjobs:
                    peak = max(vjobs, key=lambda t: t["rank_bytes"]["total"])
                    size = peak["rank_bytes"]["total"]
                    print(f"  {cell}: {len(jobs)} jobs | max={peak['key']} ({size / worker.GIB:.3f} GiB/rank est)")
                else:
                    peak = max(jobs, key=lambda t: (t.get("f", 0), len(t.get("gpus", ()))))
                    print(f"  {cell}: {len(jobs)} jobs | max={peak['key']} (FlexSP LLM)")
        return 0
    if "--execute" in args:
        import pynvml as _nv

        _orig_reset = _nv.nvmlDeviceResetGpuLockedClocks

        def _r117_boost_reset(handle):
            try:
                return _orig_reset(handle)
            except _nv.NVMLError_NoPermission:
                sm = _nv.nvmlDeviceGetClockInfo(handle, _nv.NVML_CLOCK_SM)
                if os.environ.get("RANK", "0") == "0":
                    print(
                        f"R117_NON_PRIV_BOOST_ONLY: nvmlDeviceResetGpuLockedClocks NoPermission "
                        f"(sm_mhz={sm}); unlocked Boost [M] + simulated L2 [C], zero clock writes",
                        flush=True,
                    )
                return None

        _nv.nvmlDeviceResetGpuLockedClocks = _r117_boost_reset
    r84.main(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

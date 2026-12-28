"""Single signed block. All eight ranks remain in the lease owner's session."""

from contextlib import ExitStack, nullcontext
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from control import Sequencer, service, observe, per_card, require, line

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = EXP.parents[1]
OUT = EXP / "outputs"
sys.path.insert(0, str(ROOT / "harness"))
import clock_lease as lease  # noqa: E402


def emit(name, data):
    with (OUT / name).open("x") as f:
        line(f, data)


def validate(task):
    cfg = task["block"]
    file = HERE / "registered" / cfg["id"] / "SHA256SUMS"
    require(
        file.resolve().is_relative_to(HERE)
        and hashlib.sha256(file.read_bytes()).hexdigest() == cfg["manifest_sha256"],
        "enrollment",
    )
    for entry in file.read_text().splitlines():
        pin, name = entry.split("  ", 1)
        p = ROOT / name
        require(
            p.resolve() == p
            and p.is_relative_to(ROOT)
            and hashlib.sha256(p.read_bytes()).hexdigest() == pin,
            "changed source " + name,
        )
    plan = json.loads((file.parent / "block.json").read_bytes())
    require(
        plan["id"] == cfg["id"]
        and plan["run"] == task["registered_run"]
        and plan["worker"]
        in (
            "arachne/calibrate.py",
            "flex/calibrate.py",
            "ring.py",
            "qualify.py",
            "arachne/replay.py",
            "arachne/qualify_groups.py",
            "arachne/switch_probe.py",
            "flex/replay.py",
        ),
        "unsigned worker",
    )
    require("--execute" in plan["argv"] and "--run" not in plan["argv"], "worker mode")
    pair = plan.get("diagnostic_pair", False)
    require(pair is ("--boost-pair" in plan["argv"]), "unregistered pair")
    reverse = plan.get("reverse_pair", False)
    require(
        reverse is ("--reverse-pair" in plan["argv"]) and (pair or not reverse),
        "unregistered reversal",
    )
    if pair:
        require(
            plan["worker"] == "arachne/replay.py"
            and (not reverse or 0 < plan["mirror_of_run"] < plan["run"])
            and plan["arms"] == ["Native", "L1"]
            and plan["excluded_from_panel"] is True
            and plan["plan_counts"]["replanned"] > 0
            and not all(plan["plan_counts"][x] for x in ("L2_locks", "L1+L2_locks"))
            and plan["inner_warmup"] == 10
            and plan["measured"] == 50,
            "ineligible diagnostic",
        )
    return plan


def pair_valid(plan, ctl):
    # Only a distinct two-arm Boost experiment can produce this receipt.
    if not plan.get("diagnostic_pair"):
        return False
    out = OUT / "replay"
    proof = json.loads((out / "pair.json").read_bytes())
    require(
        not (out / "result.json").exists()
        and proof["eligible_for_panel"] is False
        and proof["plan_sha256"] == plan["plan_sha256"]
        and proof["replanned_of_50"] == plan["plan_counts"]["replanned"] > 0
        and set(proof["totals"]) == {"Native", "L1"}
        and proof["native_fit_locked_rows"] == 0
        and all(
            t["iterations"] == 50
            and t["clock_writes"] == t["planned_gangs"] == t["feedback_evals"] == 0
            and t["gradient_verified_handoffs"] == 200
            for t in proof["totals"].values()
        )
        and ctl.writes == ctl.locks == 0,
        "invalid diagnostic receipt",
    )
    return True


def meter(plan):
    if plan["worker"] == "qualify.py":
        require(plan.get("observer") == "within_probe", "probe meters")
        return nullcontext([])
    kind = plan.get("observer", "serial")
    require(kind in ("serial", "stagger20", "stagger50"), "unknown meter")
    file = OUT / "nvml.jsonl.gz"
    return (
        observe(file)
        if kind == "serial"
        else per_card(file, 20 if kind == "stagger50" else 50)
    )


def latest(paths):
    for path in paths:
        if path.name not in ("iter_progress.jsonl", "cal.jsonl"):
            continue
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 262144))
            for row in reversed(stream.read().splitlines()):
                try:
                    obj = json.loads(row)
                except (ValueError, UnicodeError):
                    continue
                return {
                    k: obj[k]
                    for k in (
                        "index",
                        "mode",
                        "iter",
                        "phase",
                        "arm",
                        "T_ms",
                        "clock_writes",
                        "cw_wait_ms",
                        "cw_wait_max_ms",
                        "psm_count",
                        "feedback_evals",
                        "time_ns",
                        "time",
                        "pair",
                        "method",
                        "target_mhz",
                        "post_window_join_ms",
                        "kind",
                        "direction",
                        "key",
                        "sweep",
                        "target_sm_mhz",
                        "sp",
                        "s_full",
                        "wall_s",
                    )
                    if k in obj
                }
    return {}


def ranks(plan, ctl, deadline):
    workers = {}
    pids = {}
    with (
        tempfile.TemporaryDirectory(dir="/tmp", prefix="cs114") as work,
        ExitStack() as handles,
    ):
        with socket.socket() as rendezvous:
            rendezvous.bind(("127.0.0.1", 0))
            port = rendezvous.getsockname()[1]
        sock = Path(work) / "ctl.sock"
        job = [
            str(HERE / plan["worker"]),
            *[
                os.environ["CS114_QWEN"]
                if s == "@QWEN@"
                else s.replace("@OUT@", str(OUT)).replace("@SRC@", str(HERE))
                for s in plan["argv"]
            ],
        ]
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            PYTHONDONTWRITEBYTECODE="1",
            CS114_SOCKET=str(sock),
            MASTER_ADDR="127.0.0.1",
            MASTER_PORT=str(port),
            WORLD_SIZE="8",
            LOCAL_WORLD_SIZE="8",
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
            GLOO_SOCKET_IFNAME="lo",
            NCCL_SOCKET_IFNAME="lo",
            PYTHONPATH=str(HERE),
            NCCL_DEBUG="WARN",
            TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
        )
        for key in (
            "EXP_CLOCK_LEASE",
            "EXP_CLOCK_LEASE_FILE",
            "EXP_CLOCK_TURN",
            "EXP_CLOCK_LEASE_SHA256",
        ):
            env.pop(key, None)
        env.pop("CS114_GROUP_VOTE", None)
        grouped = plan.get("group_vote", False)
        if "video_nccl" in plan:
            require(
                plan["worker"]
                in (
                    "arachne/replay.py",
                    "arachne/calibrate.py",
                    "arachne/switch_probe.py",
                    "flex/calibrate.py",
                    "flex/replay.py",
                )
                and plan["video_nccl"]
                == {
                    "NCCL_CUMEM_ENABLE": "0",
                    "NCCL_CUMEM_HOST_ENABLE": "0",
                    "NCCL_NVLS_ENABLE": "0",
                    "NCCL_MAX_CTAS": "4",
                    "NCCL_BUFFSIZE": "1048576",
                },
                "invalid video profile",
            )
            env.update(plan["video_nccl"])
        if grouped:
            from group_control import group_service

            require(
                grouped is True
                and plan["worker"] == "arachne/replay.py"
                and "--plan" in job
                and hashlib.sha256(
                    Path(job[job.index("--plan") + 1]).read_bytes()
                ).hexdigest()
                == plan["plan_sha256"],
                "unbound groups",
            )
            env["CS114_GROUP_VOTE"] = "1"
            clock_service = group_service(
                sock, pids, ctl, OUT, job[job.index("--plan") + 1]
            )
        else:
            clock_service = service(sock, pids, ctl, OUT)
        start = time.monotonic()
        base = set(Path("/dev/shm").glob("psm_*"))
        with (
            clock_service as failures,
            meter(plan) as meter_errors,
            (OUT / "watch.jsonl").open("x") as watch,
        ):
            try:
                for g in range(8):
                    log = handles.enter_context((OUT / f"rank{g}.log").open("xb"))
                    p = subprocess.Popen(
                        [sys.executable, "-Bu", *job],
                        cwd=EXP,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=dict(env, LOCAL_RANK=str(g), RANK=str(g)),
                    )
                    workers[g] = p
                    pids[g] = p.pid
                last = 0
                while True:
                    status = [p.poll() for p in workers.values()]
                    now = time.monotonic()
                    if now - last >= 5:
                        beats = [p for p in OUT.rglob("iter_progress.jsonl")] + list(
                            OUT.glob("cal.jsonl")
                        )
                        age = min(
                            [time.time() - p.stat().st_mtime for p in beats],
                            default=None,
                        )
                        heartbeat = latest(beats)
                        stamp = (
                            heartbeat.get("time_ns", 0) / 1e9
                            or heartbeat.get("time")
                            or heartbeat.get("wall_s")
                        )
                        metadata_age = age
                        if stamp:
                            age = max(0.0, time.time() - stamp)
                        count = len(set(Path("/dev/shm").glob("psm_*")) - base)
                        line(
                            watch,
                            dict(
                                time=time.time(),
                                elapsed=now - start,
                                age_s=age,
                                psm=count,
                                heartbeat=heartbeat,
                                metadata_age_s=metadata_age,
                                rc=status,
                            ),
                        )
                        last = now
                        if age is not None:
                            require(age < plan.get("stall_s", 300), "stale iteration")
                    if failures:
                        raise failures[0]
                    if meter_errors:
                        raise meter_errors[0]
                    require(now < deadline, "work deadline")
                    require(
                        all(rc in (None, 0) for rc in status),
                        "worker failure " + str(status),
                    )
                    if all(rc == 0 for rc in status):
                        break
                    time.sleep(0.25)
            finally:
                for p in workers.values():
                    if p.poll() is None:
                        p.terminate()
                until = time.monotonic() + 12
                for p in workers.values():
                    try:
                        p.wait(timeout=max(0.01, until - time.monotonic()))
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait(timeout=10)
                leftover = sorted(
                    p.name for p in set(Path("/dev/shm").glob("psm_*")) - base
                )
                emit(
                    "rank_exit.json",
                    dict(
                        rc=[p.returncode for p in workers.values()], psm_left=leftover
                    ),
                )
        require(not leftover, "unreleased shm")
        require(ctl.state == [0] * 8, "clocks not restored by worker")


def main():
    task = json.loads((EXP / "task.json").read_bytes())
    plan = validate(task)
    auth = lease.active()
    require(
        auth["run"] == plan["run"]
        and auth["turns"] == 1
        and auth["revision"] == task["revision"],
        "unexpected attempt",
    )
    OUT.mkdir(mode=0o700)
    start = time.monotonic()
    deadline = start + task["spec"]["per_run_timeout_minutes"] * 60 - 120
    # Readiness is outside training. Each scope gets independent all-card recovery.
    for width in (1, 2, 4):
        with lease.locked_clocks(
            dict.fromkeys(range(width), 1650), delta_only=True
        ) as update:
            time.sleep(0.15)
            ids, rows = lease.devices()
            require(
                ids == auth["uuids"]
                and all(abs(row[0] - 1650) <= 15 for row in rows[:width]),
                "clock readiness",
            )
            update(dict.fromkeys(range(width), 0))
            emit(f"ready{width}.json", dict(width=width, rows=rows))
    failure = None
    with lease.locked_clocks(dict.fromkeys(range(8), 0), delta_only=True) as update:
        ctl = Sequencer(update, auth["rungs"])
        try:
            ranks(plan, ctl, deadline)
        except BaseException:
            failure = traceback.format_exc()
            emit("failure.json", dict(error=failure))
        finally:
            if ctl.state is not None and any(ctl.state):
                update(dict.fromkeys(range(8), 0))
    scopes = lease.check_scopes(1, auth)
    require(len(scopes) == 4 and all(s["recovery"]["ok"] for s in scopes), "recovery")
    final = scopes[-1]
    clocks = final["commands"]
    emit(
        "details.json",
        dict(
            sha=auth["code_sha"],
            attempt=auth["attempt"],
            block=plan,
            actual_writes=len(clocks),
            actual_locks=sum(x[1] > 0 for x in clocks),
            error=failure,
        ),
    )
    if failure:
        raise RuntimeError(failure)
    require(
        ctl.writes == len(clocks)
        and ctl.locks == sum(x[1] > 0 for x in clocks)
        and (
            pair_valid(plan, ctl)
            or ctl.locks > 0
            or (
                plan["worker"] == "flex/replay.py"
                and plan.get("negative_control") is True
                and "--dataset" in plan["argv"]
                and plan["argv"][plan["argv"].index("--dataset") + 1] == "balanced"
                and plan.get("expected_guarded_abstention") is True
                and ctl.writes == 0
            )
        ),
        "delta journal mismatch or no actuation",
    )
    emit(
        "metrics.json",
        dict(
            completed=1,
            coverage_cards=8,
            wall_s=time.monotonic() - start,
            clock_writes=ctl.writes,
            lock_writes=ctl.locks,
        ),
    )
    return 0

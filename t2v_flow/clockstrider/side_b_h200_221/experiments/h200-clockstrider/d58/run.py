"""Torchrun worker for the registered H200 studies."""

import argparse
import sys
import os
import hashlib
import time
import contextlib
from datetime import timedelta
import torch
import torch.distributed as dist
import pynvml as nv
from register import read, write, filehash
from io58 import Board, Clock, Journal, touch
from fabric import new_group as group


def gather(record):
    allrows = [None] * dist.get_world_size()
    dist.all_gather_object(allrows, record)
    return allrows


def loaded(handle, device):
    x = torch.randn((1536, 1536), device=device, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    obs = []
    # Keep a sustained load past the control and NVML reporting latencies.
    until = time.monotonic() + 0.55
    while time.monotonic() < until or len(obs) < 6:
        for _ in range(500):
            torch.mm(x, x, out=out)
        torch.cuda.synchronize()
        obs.append(nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM))
    return obs


def run():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--execute", action="store_true", required=True)
    ap.parse_args()
    n = int(os.environ["WORLD_SIZE"])
    local = int(os.environ["LOCAL_RANK"])
    plan = read("plan.json")
    assert (
        n == plan["world"] and n in (8, 16) and int(os.environ["LOCAL_WORLD_SIZE"]) == 8
    )
    touch()
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    sys.setswitchinterval(0.0008)
    with contextlib.ExitStack() as stack:
        # Inactive participants wait for a full-depth remote control arm.
        minutes = 120 if n == 16 and plan["kind"] in ("matched", "global-check") else 10
        if n == 16 and plan["kind"] == "video-pilot" and "pair2" in plan:
            from unified221.wide_pilot import default_minutes

            minutes = default_minutes(plan)
        dist.init_process_group("gloo", timeout=timedelta(minutes=minutes))
        stack.callback(dist.destroy_process_group)
        rank = dist.get_rank()
        nv.nvmlInit()
        stack.callback(nv.nvmlShutdown)
        handle = nv.nvmlDeviceGetHandleByIndex(local)
        prop = torch.cuda.get_device_properties(device)
        assert (prop.major, prop.minor, prop.multi_processor_count) == (9, 0, 132), prop
        uid = nv.nvmlDeviceGetUUID(handle)
        assert str(prop.uuid).removeprefix("GPU-") == uid.removeprefix("GPU-")
        ids = gather(
            dict(
                uuid_hash=hashlib.sha256(uid.encode()).hexdigest()[:20],
                site=os.environ["SITE"],
                rank=rank,
                local=local,
                cuda=str(prop),
                torch=torch.__version__,
                plan=filehash("plan.json"),
                code=filehash("source.json"),
            )
        )
        assert (
            len({v["uuid_hash"] for v in ids}) == n
            and len({(v["plan"], v["code"]) for v in ids}) == 1
        )
        assert all(
            v["uuid_hash"] == read("identity.json")[v["site"]][v["local"]] for v in ids
        )
        if local == 0:
            write("workers.json", ids)
        board = Board(rank, handle, nv)
        stack.callback(board.close)
        from clock_segments import single_slot

        if "unified" in plan and (
            plan["kind"] in ("video", "flex", "flexpilot", "pair-layers")
            or (plan["kind"] == "video-pilot" and "direct" in plan)
        ):
            from unified221.clock import MeteredClock

            from unified221.registry import DEVICE

            supported = set(nv.nvmlDeviceGetSupportedGraphicsClocks(handle, 3201))
            assert all(t in supported for t in (*DEVICE.rungs[1:], DEVICE.park_mhz))
            clock = MeteredClock(handle, nv)
        elif single_slot(plan):
            from latest58 import LatestClock

            clock = LatestClock(handle, nv, rank)
        else:
            clock = Clock(handle, nv)
        stack.callback(clock.close)
        progress = Journal("iter_progress.jsonl") if rank == 0 else None
        if progress:
            stack.callback(progress.close)

        def log(row):
            touch()
            if progress is not None:
                progress.push(row)
                print(
                    "heartbeat",
                    time.time(),
                    row.get("cell"),
                    row.get("arm"),
                    row.get("iter"),
                    row.get("T_iter_ms"),
                    row.get("anomaly_flag"),
                    flush=True,
                )

        # Confirm actual settings before and after a real SM write, never inside an arm.
        pre = loaded(handle, device)
        clock.submit(1500, "probe")
        lock = clock.drain()
        at = loaded(handle, device)
        clock.submit(0, "probe reset")
        reset = clock.drain()
        after = loaded(handle, device)
        checks = gather(dict(pre=pre, at=at, after=after, lock=lock, reset=reset))
        if local == 0:
            write("clock-probe.json", checks)
        assert all(max(x["after"]) > 1500 and 1500 in x["at"] for x in checks), checks
        if "unified" in plan and plan["kind"] in ("video", "flex"):
            from unified221.replay import replay as worker
        elif plan["kind"] == "matched":
            from matched import run_matched as worker
        elif plan["kind"] == "flexpilot":
            from flex58 import pilot as worker
        elif plan["kind"] == "hy-flash-check":
            from attention58 import smoke as worker
        elif plan["kind"] == "video-admission":
            from admission58 import smoke as worker
        elif plan["kind"] == "video-pilot":
            from video58 import pilot as worker
        elif plan["kind"] == "global-check":
            from global58 import probe as worker
        elif plan["kind"] == "pair-layers":
            from unified221.pair_ops import probe as worker
        elif plan["kind"] == "paired-link":
            from unified221.network import probe as worker
        elif plan["kind"] == "video-link":
            from lanes58 import probe as worker
        elif plan["kind"] == "mesh":
            from mesh58 import probe as worker
        elif plan["kind"] == "stripe":
            from stripe58 import probe as worker
        elif plan["kind"] == "handoff":
            from handoff58 import probe as worker
        elif plan["kind"] == "smoke":
            from probe58 import probe as worker
        else:
            from replay58 import replay as worker
        from attention58 import fixed

        with fixed(plan, rank, device, gather):
            result = worker(plan, rank, device, gather, group, board, clock, log)
        clock.submit(0, "end")
        rest = clock.drain()
        obs = loaded(handle, device)
        final = gather(dict(rank=rank, spare=rest, sm=obs))
        if local == 0:
            write("loaded-post.json", final)
        assert all(max(x["sm"]) > max(plan.get("clocks", [1500])) for x in final)
        if rank == 0:
            write(
                "result.json",
                dict(
                    plan=filehash("plan.json"),
                    code=read("source.json"),
                    world=n,
                    rows=result,
                ),
            )
        dist.barrier()


if __name__ == "__main__":
    run()

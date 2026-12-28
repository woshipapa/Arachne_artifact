"""Isolated SP1 failure localization. No result produced here is a fit or holdout."""

from collections import Counter
import json
import os
from pathlib import Path
import torch

from video58 import Video, admit
from register import pure, read


def signed(plan):
    assert plan["kind"] == "video-admission"
    assert plan["model"] == "hunyuan_60l" and plan["world"] == 8
    assert plan["res"] == "360p" and plan["largest"] == [4, 129, 352, 656]
    assert plan["menu"] == [[w, 1] for w in (2, 4, 6, 8)]
    assert plan["acts"] == "resident" and plan["sp1_group"]
    assert plan["diagnostic"]["launch_blocking"] is True
    assert "records" not in plan and "grid" not in plan


def smoke(plan, rank, device, gather, group, board, clock, log):
    signed(plan)
    assert os.getenv("CUDA_LAUNCH_BLOCKING") == "1"
    groups = {(k,): group([k]) for k in range(plan["world"])}
    for width, ring in plan["menu"]:
        assert pure(plan["model"], width, plan["world"]) == (width, ring)
        gang = tuple(range(width))
        groups[gang] = group(gang)
    net = Video(plan, rank, device, groups)
    handles = []
    path = Path("admission-trace.jsonl")
    trace = path.open("x", buffering=1) if rank == 0 else None
    visits = Counter()

    def mark(name, cut):
        if trace is None:
            return
        if cut == "enter":
            visits[name] += 1
        print(
            json.dumps(
                dict(
                    op=name,
                    cut=cut,
                    visit=visits[name],
                    peak=torch.cuda.max_memory_allocated(device),
                    reserved=torch.cuda.max_memory_reserved(device),
                    live=torch.cuda.memory_allocated(device),
                )
            ),
            file=trace,
        )

    if trace is not None:
        for label, module in [("vae", net.vae), ("dit", net.mod)]:
            for name, op in module.named_modules():
                key = f"{label}/{name}"
                handles.append(
                    op.register_forward_pre_hook(
                        lambda mod, args, key=key: mark(key, "enter")
                    )
                )
                handles.append(
                    op.register_forward_hook(
                        lambda mod, args, out, key=key: mark(key, "return")
                    )
                )
    try:
        mark("admission", "enter")
        admit(net, plan["largest"], gather, rank)
        mark("admission", "return")
    finally:
        for handle in handles:
            handle.remove()
        if trace is not None:
            trace.close()
    if rank == 0:
        raw = read("max-shape.json")
        assert all(t["error"] is None for t in raw["records"])
        log(
            dict(
                cell="hunyuan_60l/360p",
                arm="diagnostic",
                iter=0,
                peak_gib=max(t["peak"] for t in raw["records"]) / 2**30,
                anomaly_flag=False,
            )
        )
    return []

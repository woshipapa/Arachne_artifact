"""One fail-closed SDPA backend for Hunyuan pilots and all five execution arms."""

from collections import Counter
from contextlib import contextmanager
import os
from unittest.mock import patch

from register import filehash, write

KIND = "hy-flash-check"
ACTIVE = {KIND, "video-pilot", "video"}
EXPECTED = dict(flash=True, math=False, mem_efficient=False, cudnn=False)


def required(plan):
    return plan["kind"] in ACTIVE and plan.get("model") == "hunyuan_60l"


def flags():
    import torch

    return {k: getattr(torch.backends.cuda, k + "_sdp_enabled")() for k in EXPECTED}


def verify(info, world, digest):
    assert len(info) == world
    common = set()
    for j, r in enumerate(info):
        assert r["rank"] == j and r["device"] == j % 8 and r["plan"] == digest
        assert r["backend"] == "FLASH_ATTENTION" and r["blocking"] is False
        assert r["before"] == r["after"] == EXPECTED
        assert r["kernel_available"] is True
        common.add(r["torch"])
    assert len(common) == 1


@contextmanager
def fixed(plan, rank, device, gather):
    if not required(plan):
        yield
        return
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    assert os.getenv("CUDA_LAUNCH_BLOCKING", "0") in ("0", "")
    before = flags()
    assert torch.backends.cuda.is_flash_attention_available()
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        forced = flags()
        assert forced == EXPECTED
        yield
        digest = filehash("plan.json")
        info = gather(
            dict(
                rank=rank,
                device=device.index,
                plan=digest,
                backend="FLASH_ATTENTION",
                before=forced,
                after=flags(),
                kernel_available=True,
                blocking=False,
                torch=torch.__version__,
                prior=before,
            )
        )
        verify(info, plan["world"], digest)
        if device.index == 0:
            write("sdpa-backend.json", info)
    assert flags() == before


def compare(torch, dev):
    """Small independent FP64 attention and vector-Jacobian check. No pilot data."""
    import torch.nn.functional as F

    gen = torch.Generator(device="cpu").manual_seed(82471)
    items = [
        torch.randn(1, 24, 127, 128, generator=gen, dtype=torch.bfloat16)
        for _ in range(4)
    ]
    ref = [t.double().requires_grad_() for t in items[:3]]
    q, k, v = ref
    y = ((q @ k.transpose(-1, -2)) / 128**0.5).softmax(-1) @ v
    grad_ref = torch.autograd.grad(y, ref, items[-1].double())
    work = [t.to(dev).requires_grad_() for t in items[:3]]
    assert torch._fused_sdp_choice(*work) == int(
        torch.nn.attention.SDPBackend.FLASH_ATTENTION
    )
    out = F.scaled_dot_product_attention(*work)
    grad = torch.autograd.grad(out, work, items[-1].to(dev))
    diff = {}
    for key, a, b in zip(
        ("out", "dq", "dk", "dv"), (out, *grad), (y, *grad_ref), strict=True
    ):
        diff[key] = float(
            ((a.detach().cpu().double() - b.detach()).norm() / b.detach().norm()).item()
        )
    assert max(diff.values()) < 0.015 and all(0 <= d < 0.015 for d in diff.values())
    return diff


def smoke(plan, rank, device, gather, group, board, clock, log):
    import torch
    from torch.nn import functional as F
    from video58 import Video, admit
    from register import read

    assert required(plan) and plan["kind"] == KIND and plan["world"] == 8
    assert plan["largest"] == [4, 129, 352, 656] and not (
        {"records", "grid"} & plan.keys()
    )
    assert plan["menu"] == [[w, 1] for w in (2, 4, 6, 8)]
    assert flags() == EXPECTED
    groups = {(k,): group([k]) for k in range(plan["world"])}
    for w, _ in plan["menu"]:
        gang = tuple(range(w))
        groups[gang] = group(gang)
    net = Video(plan, rank, device, groups)
    numerical = gather(compare(torch, device))
    assert len(numerical) == 8
    fn = F.scaled_dot_product_attention
    calls = Counter()

    def checked(q, k, v):
        assert flags() == EXPECTED and q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert q.shape == k.shape == v.shape and q.is_cuda
        backend = torch._fused_sdp_choice(q, k, v)
        assert backend == int(torch.nn.attention.SDPBackend.FLASH_ATTENTION)
        calls[tuple(q.shape)] += 1
        return fn(q, k, v)

    # Diagnostic process only. Never interpose on pilot or measured operators.
    with patch.object(F, "scaled_dot_product_attention", checked):
        admit(net, plan["largest"], gather, rank)
    if rank == 0:
        assert calls == Counter({(4, 24, 29766, 128): 120, (4, 24, 64, 128): 40}), calls
        mem = read("max-shape.json")
        assert all(x["error"] is None for x in mem["records"])
        output = dict(
            backend="FLASH_ATTENTION",
            relative_l2=numerical,
            counts=[
                dict(shape=list(shape), calls=n) for shape, n in sorted(calls.items())
            ],
            active_rank=rank,
            visits=net.visits,
            gradient=net.gradient_check,
        )
        write("flash-check.json", output)
        log(
            dict(
                cell="hunyuan_60l/360p",
                arm="diagnostic",
                iter=0,
                peak_gib=max(r["peak"] for r in mem["records"]) / 2**30,
                anomaly_flag=False,
            )
        )
    return []

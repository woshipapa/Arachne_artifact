"""CPU-only all-to-all numerical tests on the pinned D46 self-attention.

Use Gloo and small synthetic padded inputs. Only CUDA timing is stubbed out.
The non-padded comparison diagnoses how tail padding changes the operator.
This is not a CUDA, wall time, quality, or end-to-end equivalence test.
"""

import inspect
import json
import os
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from device import deferred_builder
from protocol import MODELS, SP, WORLD, REFERENCE, require


class NoTiming:
    def __init__(self, *, enable_timing):
        require(enable_timing, "expected timer")

    def record(self):
        pass


def direct(q, k, v):
    return (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        .transpose(1, 2)
        .contiguous()
    )


def probe(
    rank, group, model, width, heads, dim, attention, context, comm, dtype, padding
):
    length = 7
    total = length * width - padding
    padded = length * width
    ranks = list(range(width))
    ctx = context(ranks, heads, rank)
    require(ctx["u"] == width and ctx["r"] == 1, "Ring path")
    if width > 1:
        require(ctx["u_pg"] == group and ctx["r_pg"] is None, "group")
    comm.reset()
    comm.pending = []
    gen = torch.Generator(device="cpu").manual_seed(
        20003 + width * 101 + heads + padding
    )

    def tensor():
        x = torch.randn((2, padded, heads, dim), generator=gen).to(dtype)
        x[:, total:] = 0
        return x.requires_grad_(True)

    qkv = tuple(tensor() for _ in range(3))
    cotangent = tensor().detach()
    expected = direct(*qkv)
    expected_grad = torch.autograd.grad(expected, qkv, cotangent)
    start = rank * length

    def shard(v):
        return v[:, start : start + length].contiguous()

    local = tuple(shard(x).detach().requires_grad_(True) for x in qkv)
    with patch.object(torch.cuda, "Event", NoTiming):
        predicted = attention(*local, ctx)
        actual_grad = torch.autograd.grad(predicted, local, shard(cotangent))
    require(
        len(comm.pending) == (4 if width > 1 else 0) and not comm.ring_ms, "collectives"
    )
    pairs = [
        (predicted, shard(expected)),
        *zip(actual_grad, map(shard, expected_grad), strict=True),
    ]
    scalars = []
    for a, b in pairs:
        require(a.shape == b.shape and a.dtype == b.dtype == dtype, "activation shape")
        scalars.append((a.double() - b.double()).abs().max().item())
    if padding:
        with torch.no_grad():
            short = direct(*(x[:, :total].contiguous() for x in qkv))
            drift = (short.double() - expected[:, :total].double()).abs().max().item()
        require(drift > 0, "padding check insensitive")
    else:
        drift = 0.0
    values = torch.tensor([*scalars, drift], dtype=torch.float64)
    dist.all_reduce(values, op=dist.ReduceOp.MAX, group=group)
    tol = 1.0e-10 if dtype == torch.float64 else 0.03125
    require(
        torch.isfinite(values).all() and values[:4].max() <= tol,
        "padded reference mismatch",
    )
    return dict(
        model=model,
        heads=heads,
        head_dim=dim,
        sp=width,
        u=ctx["u"],
        r=ctx["r"],
        padding=padding,
        batch=2,
        tokens=total,
        dtype=str(dtype),
        forward_backward_calls=len(comm.pending),
        max_abs_out_dq_dk_dv=values[:4].tolist(),
        max_abs_difference_from_unpadded=values[-1].item(),
    )


def worker(rank, folder):
    torch.set_num_threads(1)
    timeout = timedelta(seconds=90)
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=WORLD,
        timeout=timeout,
        init_method=Path(folder, "start").as_uri(),
    )
    groups = {
        tuple(range(k)): dist.new_group(list(range(k)), backend="gloo", timeout=timeout)
        for k in sorted(set().union(*SP.values()))
    }
    entries = []
    for name, (depth, h, d) in MODELS.items():
        with torch.device("meta"):
            _, net, run, geo = deferred_builder(REFERENCE)(
                name, WORLD, "meta", groups, False
            )
        require(geo == (depth, h, d), "D46 geometry")
        block = net[0][0] if name == "hunyuan_60l" else net[0]
        attention = inspect.getclosurevars(block.forward).nonlocals["_u2d_sdpa"]
        env = inspect.getclosurevars(run).nonlocals
        for k in SP[name]:
            if rank < k:
                for dtype in (torch.float64, torch.bfloat16):
                    for padding in sorted({0, k - 1}):
                        result = probe(
                            rank,
                            groups[tuple(range(k))],
                            name,
                            k,
                            h,
                            d,
                            attention,
                            env["_sp_ctx"],
                            env["_CommStats"],
                            dtype,
                            padding,
                        )
                        if not rank:
                            entries.append(result)
            dist.barrier()
    if not rank:
        Path(folder, "data.json").open("x").write(json.dumps(entries))
    dist.destroy_process_group()


if __name__ == "__main__":
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    with TemporaryDirectory() as folder:
        mp.start_processes(worker, args=(folder,), nprocs=WORLD, start_method="fork")
        data = json.loads(Path(folder, "data.json").read_bytes())
    print(
        json.dumps(
            dict(
                scope="CPU Gloo. Synthetic self-attention inputs. No GPU results.",
                torch_version=str(torch.__version__),
                cases=data,
            ),
            allow_nan=False,
        )
    )

"""Verify module inventory and parameter connectivity through the D46 image loss.

Tensors are on the meta device. The all-to-all transfers and CUDA event timing
are shape-only stand-ins. No CUDA kernels, tokens, or weights are materialized.
"""

import inspect
import json
import torch
from unittest.mock import patch
from protocol import MODELS, WORLD, REFERENCE, require
from device import adapter, deferred_builder
from test_ulysses_numerics import NoTiming


def shape_a2a(output, input, *, group):
    require(
        output.device.type == input.device.type == "meta"
        and input.shape == output.shape
        and input.shape[0] == 2,
        "simulated collective",
    )


def verify(name):
    api = adapter(REFERENCE)
    ranks = (0, 1)
    with torch.device("meta"):
        vae, net, run, shape = deferred_builder(REFERENCE)(
            name, WORLD, "meta", {ranks: 2}, False
        )
    require(shape == MODELS[name], "model name")
    layers, heads, dim = shape
    env = inspect.getclosurevars(run).nonlocals
    ctx = env["_sp_ctx"](ranks, heads, 0)
    require(ctx["r"] == 1 and ctx["u"] == 2 and ctx["u_pg"] == 2, "SP coverage")
    stats = env["_CommStats"]
    stats.reset()
    stats.pending = []
    x = torch.empty(
        (1, 7, heads * dim), device="meta", dtype=torch.bfloat16, requires_grad=True
    )
    with (
        patch.object(torch.cuda, "Event", NoTiming),
        patch.object(torch.distributed, "get_world_size", lambda group: group),
        patch.object(torch.distributed, "all_to_all_single", shape_a2a),
    ):
        api._dit(name, net, x, ctx, False)
    require(
        x.grad is not None and x.grad.shape == x.shape and x.grad.dtype == x.dtype,
        "image gradient",
    )
    counts = {}
    missing = {}
    for k, v in net.named_parameters():
        require(v.requires_grad and v.dtype == torch.bfloat16, "parameter")
        counts[k] = v.numel()
        if v.grad is None:
            missing[k] = v.numel()
        else:
            require(
                v.grad.shape == v.shape and v.grad.dtype == v.dtype,
                "parameter gradient",
            )
    if name == "hunyuan_60l":
        dual, single = map(len, net)
        require((dual, single) == (20, 40), "Hunyuan depth")
        require(
            set(missing)
            == {
                f"0.{i}.{part}.weight"
                for i in range(dual)
                for part in ("tn1", "tn2", "tqkv", "txt_out", "tf1", "tf2")
            },
            "text gradients",
        )
    else:
        require(not missing, "missing parameter gradients")
    require(all(not p.requires_grad for p in vae.parameters()), "frozen encoder")
    require(
        len(stats.pending) == 6 * layers and not stats.ring_ms, "collective coverage"
    )
    return dict(
        model=name,
        depth=layers,
        heads=heads,
        head_dim=dim,
        vae_frozen_elements=sum(p.numel() for p in vae.parameters()),
        dit_elements=sum(counts.values()),
        dit_with_grad=sum(counts.values()) - sum(missing.values()),
        text_without_grad=sum(missing.values()),
        unconnected_names=sorted(missing),
        a2a_events_sp2=len(stats.pending),
    )


if __name__ == "__main__":
    models = []
    for name in MODELS:
        r = verify(name)
        models.append(r)
        print(name, r["dit_elements"], r["dit_with_grad"], flush=True)
    print(
        json.dumps(
            dict(
                scope="D46 image loss. CPU meta connectivity only. Synthetic seven local tokens and SP=2. No timing.",
                torch_version=str(torch.__version__),
                models=models,
            )
        )
    )

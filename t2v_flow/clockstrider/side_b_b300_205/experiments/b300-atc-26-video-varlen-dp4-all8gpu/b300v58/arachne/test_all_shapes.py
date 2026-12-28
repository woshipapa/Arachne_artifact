"""Exercise pinned BF16 encoder, interpolation and projection shapes on meta tensors.

This is an offline shape and gradient-connectivity test. It does not run any
GPU kernel, compute a value, or establish memory feasibility of a training job.
"""

import ast
import json
import math
from itertools import product
import torch
from canonical import inputs, provenance
from protocol import MODELS, SP, HW, REFERENCE, make_task, digest, require, PINS
from device import adapter


def encoder():
    rel = "atc47/arachne_d46_models.py"
    path = REFERENCE / rel
    require(digest(path) == PINS[rel], "changed reference")
    tree = ast.parse(path.read_bytes())
    (vae,) = (
        m for m in ast.walk(tree) if isinstance(m, ast.ClassDef) and m.name == "_VAE"
    )
    scope = dict(torch=torch, nn=torch.nn, F=torch.nn.functional)
    exec(compile(ast.Module(body=[vae], type_ignores=[]), str(path), "exec"), scope)
    with torch.device("meta"):
        return scope["_VAE"]().to(dtype=torch.bfloat16).eval().requires_grad_(False)


def run():
    api = adapter(REFERENCE)
    vae = encoder()
    temporal = []
    handle = vae.dt.register_forward_hook(
        lambda m, args, out: temporal.append(args[0].shape[2])
    )
    frames = {}
    report = []
    dtype = torch.bfloat16
    for model, res in product(MODELS, HW):
        data = inputs(model, res)
        p = provenance(model, res)
        require(
            p["frame_sha256"] == frames.setdefault(res, p["frame_sha256"]),
            "frames differ",
        )
        require(
            len(data) == 60
            and [e["phase"] for e in data] == ["warmup"] * 10 + ["measure"] * 50,
            "tape",
        )
        require(
            [e["source_iter"] for e in data]
            == [i + int(res == "1080p" and i >= 35) for i in range(60)],
            "tape IDs",
        )
        clips = sorted({tuple(x) for r in data for x in r["clips"]})
        _, heads, d = MODELS[model]
        widths = SP[model]
        require(model != "cogvideox_5b" or widths == (1, 2, 3, 6), "incorrect SP set")
        proj = torch.empty((heads * d, 48), device="meta", dtype=dtype)
        maximum = 0
        count = edges = down = 0
        for (b, f, h, w), v in product(clips, widths):
            src = make_task(("VAE", b, f, h, w, v), 0, list(range(v)))
            t = math.ceil(math.ceil(f / 4) / v)
            temporal.clear()
            shard = vae(
                torch.empty((b, 12, t, h // 8, w // 8), device="meta", dtype=dtype)
            )
            require(
                temporal == ([t] if t >= 3 else []), "temporal convolution boundary"
            )
            down += int(bool(temporal))
            gathered = torch.cat([shard] * v, dim=2).contiguous()
            require(
                gathered.shape == api.encoder_shape(src) and gathered.dtype == dtype,
                "latent contract",
            )
            maximum = max(maximum, gathered.numel() * 2)
            for sp in widths:
                require(math.gcd(heads, sp) == sp, "not pure Ulysses")
                job = make_task(("DIT", b, f, h, w, sp), 0, list(range(sp)))
                n = ((f + 3) // 4) * (h // 16) * (w // 16)
                per = math.ceil(n / sp)
                require(0 <= per * sp - n < sp, "padding")
                edges += 1
                for rank in range(sp):
                    z = gathered.detach().requires_grad_(True)
                    tok = api.latent_tokens(z, job, rank, proj)
                    require(
                        tok.shape == (b, per, heads * d) and tok.dtype == dtype,
                        "local token geometry",
                    )
                    (g,) = torch.autograd.grad(tok.float().sum(), z)
                    require(
                        g.shape == z.shape and g.dtype == z.dtype,
                        "latent gradient geometry",
                    )
                    count += 1
        report.append(
            dict(
                model=model,
                res=res,
                frames_sha256=p["frame_sha256"],
                SP=widths,
                clips=len(clips),
                encoder_calls=len(clips) * len(widths),
                temporal_conv=down,
                edges=edges,
                local_rank_paths=count,
                maximum_complete_latent_bytes=maximum,
            )
        )
        print(model, res, len(clips), down, edges, count, maximum, flush=True)
    handle.remove()
    return report


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                scope="CPU meta shape and gradient connectivity. No values, time, energy or GPU claim.",
                cells=run(),
            ),
            separators=(",", ":"),
        )
    )

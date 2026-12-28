"""Recompute the DP4 DiT inventory from rank logs. Never promotes a partial block."""

import argparse
from collections import Counter
from pathlib import Path
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
EXP = "b300-atc-26-video-varlen-dp4-all8gpu"
sys.path.insert(0, str(ROOT / "experiments" / EXP / "b300v58" / "arachne"))
from protocol import SP, MODELS, REFERENCE, PINS, digest, require, ARMS
from canonical import inputs, provenance


def audit(path, inventory, model, res, incomplete=False, pair=False):
    (net,) = [r for r in inventory["models"] if r["model"] == model]
    layers, heads, d = MODELS[model]
    require(
        (net["depth"], net["heads"], net["head_dim"]) == (layers, heads, d), "coverage"
    )
    require(
        net["dit_elements"] - net["text_without_grad"] == net["dit_with_grad"] > 0,
        "parameters",
    )
    for rel, h in PINS.items():
        require(digest(REFERENCE / rel) == h, "source drift")
    data = inputs(model, res)
    visits = set()
    expected = ARMS[:2] if pair else ARMS
    counts = Counter()
    groups = Counter()
    per_arm = {k: [] for k in expected}
    for raw in path.open("rb"):
        z = json.loads(raw)
        i, k = z["iter"], z["arm"]
        require(
            type(i) is int and 0 <= i < 60 and k in expected and (i, k) not in visits,
            "duplicate visit",
        )
        visits.add((i, k))
        tape = data[i]
        require(
            tape["source_iter"] == z["source_iter"] and tape["phase"] == z["phase"],
            "tape",
        )
        require([r["rank"] for r in z["ranks"]] == list(range(8)), "rank set")
        members = {}
        refs = {}
        active = 0
        for rank in z["ranks"]:
            for phase in rank["phases"]:
                if phase["identity"][0][0] != "DIT":
                    require(
                        "ngrad" not in phase and "source" not in phase, "unexpected DiT"
                    )
                    continue
                j = phase["index"]
                key, gpus, *_ = phase["identity"]
                _, b, f, h, w, sp = key
                require(
                    len(gpus) == len(set(gpus)) == sp
                    and sp in SP[model]
                    and math.gcd(heads, sp) == sp,
                    "bad SP",
                )
                require(
                    phase["r"] == 1 and phase["u"] == sp and rank["rank"] in gpus,
                    "non-Ulysses",
                )
                real = ((f + 3) // 4) * (h // 16) * (w // 16)
                padded = (real + sp - 1) // sp * sp
                require(
                    (phase["real_tokens"], phase["padded_tokens"]) == (real, padded)
                    and phase["token_shape"] == [b, padded // sp, heads * d],
                    "sequence",
                )
                require(
                    phase["ngrad"] == net["dit_with_grad"]
                    and math.isfinite(phase["latent_grad_l2"])
                    and phase["latent_grad_l2"] > 0,
                    "gradient",
                )
                require(
                    phase["a2a_events"] == (6 * layers if sp > 1 else 0), "A2A count"
                )
                require(
                    phase["attn_flops"] == 16 * layers * b * heads * d * real**2 / sp,
                    "logical attention",
                )
                require(
                    refs.setdefault(j, (key, gpus)) == (key, gpus), "inconsistent group"
                )
                members.setdefault(j, []).append(rank["rank"])
                counts[z["phase"]] += 1
                active += phase["a2a_events"]
        require(len(refs) == 4 and active == z["a2a_events"], "DP4 coverage")
        flops = extra = pad = cases = 0
        clips = []
        for j, (key, gpus) in refs.items():
            _, b, f, h, w, sp = key
            clips.append((b, f, h, w))
            require(sorted(gpus) == members[j], "missing participant")
            n = ((f + 3) // 4) * (h // 16) * (w // 16)
            padded = (n + sp - 1) // sp * sp
            factor = 16 * layers * b * heads * d
            flops += factor * n * n
            extra += factor * (padded * padded - n * n)
            pad += (padded - n) * b
            cases += int(n != padded)
            groups[z["phase"]] += 1
        require(sorted(clips) == sorted(tape["clips"]), "clip substitution")
        require(
            flops == z["attn_flops"] and z["FLOP_r"] == 1 and z["dropped_tokens"] == 0,
            "logical work",
        )
        require(
            math.isclose(flops + extra, z["padded_attention_flops"], rel_tol=1e-14),
            "padded work",
        )
        if i >= 10:
            per_arm[k].append([i, flops, extra, pad, cases])
    full = {(i, k) for i in range(60) for k in expected}
    require(visits < full if incomplete else visits == full, "incorrect completion")
    arms = {}
    if not incomplete:
        for k, steps in per_arm.items():
            steps.sort()
            f, e, p, c = [sum(x) for x in list(zip(*steps, strict=True))[1:]]
            arms[k] = dict(
                logical_attention_flops=f,
                extra_padded_flops=e,
                padded_tokens=p,
                padded_clips=c,
                extra_pct=100 * e / f,
                per_input=steps,
            )
        require(
            len(set(z["logical_attention_flops"] for z in arms.values())) == 1,
            "work differs",
        )
    return dict(
        model=model,
        res=res,
        source_sha256=digest(path),
        frame_sha256=provenance(model, res)["frame_sha256"],
        complete_visits=len(visits),
        incomplete=incomplete,
        dit_rank_windows=dict(counts),
        dit_groups=dict(groups),
        elements_with_gradient=net["dit_with_grad"],
        measured_padding=arms if not incomplete else None,
        scope="DiT image loss and logical image attention. Padding recorded separately. No performance claim or full model equivalence.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("--inventory", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--res", required=True)
    p.add_argument("--incomplete", action="store_true")
    p.add_argument("--pair", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    r = audit(
        a.path,
        json.loads(a.inventory.read_bytes()),
        a.model,
        a.res,
        a.incomplete,
        a.pair,
    )
    encoded = json.dumps(r, indent=2, allow_nan=False) + "\n"
    if a.out.exists():
        require(a.out.read_text() == encoded, "different prior receipt")
    else:
        a.out.open("x").write(encoded)
    print(
        r["model"],
        r["complete_visits"],
        r["dit_rank_windows"],
        {k: round(v["extra_pct"], 7) for k, v in (r["measured_padding"] or {}).items()},
    )

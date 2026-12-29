# SP2 control plan, asserted at execution. Storage and transport probes excluded.

import json
import re

from register import FRAMES, VIDEO, micros, pure
from unified221 import VERSION

PROBE = "link123b"

def payload(pair, method, repeats):
    """Per direction with BF16 local heads, recompute and the original backward."""
    layers, heads, dim = VIDEO[pair["model"]]
    assert pure(pair["model"], pair["sp"], 16) == (2, 1)
    assert method in ("ulysses", "ring")
    assert type(repeats) is int and repeats > 0
    assert pair["total"] % 24 == 0
    # Ulysses exchanges half of each rank's half-length sequence for QKV/O.
    # The SP2 Ring exchanges K,V and their gradients, in half as many calls.
    steps = layers * repeats
    return dict(
        channels=16,
        calls=(6 if method == "ulysses" else 3) * steps,
        bytes=6 * pair["total"] * heads * dim * steps,
    )

def schedule(model, res, pins):
    spec = micros(16)
    indices = [
        i
        for i, pair in enumerate(spec["pairs"])
        if (pair["model"], pair["res"]) == (model, res)
    ]
    assert len(indices) == 2
    spec.update(
        pairs=[spec["pairs"][i] for i in indices],
        indices=indices,
        unified=VERSION,
        partner=2,
        medium="Gloo/TCP",
        channels=16,
        wire_probe=PROBE,
        **pins,
    )
    validate(spec)
    return spec

def validate(plan):
    source = micros(16)
    hashes = {"identity", "source", "wire_manifest", "registration", "protection"}
    additional = {"unified", "partner", "medium", "channels", "wire_probe", "indices"}
    assert set(plan) == set(source) | hashes | additional
    assert plan["unified"] == VERSION and plan["partner"] == 2
    assert type(plan["partner"]) is type(plan["channels"]) is int
    assert (plan["medium"], plan["channels"], plan["wire_probe"]) == (
        "Gloo/TCP",
        16,
        PROBE,
    )
    for k in hashes:
        assert re.fullmatch(r"[a-f0-9]{64}", plan[k]) and int(plan[k], 16) > 0
    i, j = plan["indices"]
    assert type(i) is type(j) is int and 0 <= i < j < len(source["pairs"])
    source["pairs"] = [source["pairs"][i], source["pairs"][j]]
    # Python's plain equality admits booleans for 1 and floats for integer sizes.
    assert json.dumps({k: plan[k] for k in source}, sort_keys=True) == json.dumps(
        source, sort_keys=True
    )
    a, b = plan["pairs"]
    assert (a["target"], b["target"]) == (0, 1500)
    assert a["arms"] == b["arms"][::-1]
    for k in a.keys() - {"target", "arms"}:
        assert a[k] == b[k]
    assert a["ranks"] == [0, 8] and a["frames"] == FRAMES[a["res"]][-1]
    for m in a["arms"]:
        assert payload(a, m, plan["repeats"]) == payload(b, m, plan["repeats"])

"""The new pair must not use a prior host, a different protocol or SP5."""

from copy import deepcopy
from itertools import product

import pytest

from register import FRAMES, VIDEO, micros
from unified221.pair_matched import schedule, validate, payload

PINS = {
    key: "b" * 64
    for key in ("wire_manifest", "registration", "source", "protection", "identity")
}


def test_original_pairs_all_cells_both_directions():
    source = micros(16)
    seen = []
    for model, res in product(VIDEO, FRAMES):
        plan = schedule(model, res, PINS)
        validate(plan)
        for i, p in zip(plan["indices"], plan["pairs"], strict=True):
            seen.append(i)
            assert source["pairs"][i] == p
            u, r = (payload(p, k, 3) for k in ("ulysses", "ring"))
            assert u["bytes"] == r["bytes"] and u["calls"] == 2 * r["calls"]
            assert (
                p["flops"]
                == 4
                * VIDEO[model][0]
                * VIDEO[model][1]
                * VIDEO[model][2]
                * p["total"] ** 2
            )
    assert sorted(seen) == list(range(18))


def test_original_wan_bytes_and_calls():
    q = schedule("wan21_1_3b", "360p", PINS)
    for p in q["pairs"]:
        for method, c in (("ulysses", 540), ("ring", 270)):
            assert payload(p, method, 3) == dict(
                channels=16, bytes=12720291840, calls=c
            )


@pytest.mark.parametrize(
    "field,value",
    [
        ("world", 8),
        ("partner", 1),
        ("partner", 2.0),
        ("stripe_validation", "a" * 64),
        ("warmup", True),
        ("wire_manifest", "A" * 64),
        ("wire_manifest", "0" * 64),
        ("channels", 8),
        ("medium", "IB"),
        ("seed", 2028),
        ("warmup", 0),
        ("repeats", 2),
        ("wire_probe", "link123"),
        ("indices", [3, 0]),
        ("indices", [0, 4]),
        ("indices", [0, 0]),
    ],
)
def test_wrong_link_or_work(field, value):
    q = schedule("wan21_1_3b", "360p", PINS)
    q[field] = value
    with pytest.raises(AssertionError):
        validate(q)


@pytest.mark.parametrize(
    "field,value",
    [
        ("sp", 5),
        ("ranks", [0, 1]),
        ("target", 0),
        ("frames", 2),
        ("arms", ["ring", "ring"]),
        ("flops", 0),
    ],
)
def test_wrong_group_or_input(field, value):
    orig = schedule("cogvideox_5b", "720p", PINS)
    q = deepcopy(orig)
    q["pairs"][1][field] = value
    with pytest.raises(AssertionError):
        validate(q)

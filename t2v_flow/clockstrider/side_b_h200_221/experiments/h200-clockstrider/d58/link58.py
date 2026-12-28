"""Price the measured cross-site Ulysses component without additional anchors."""

from math import ceil
from statistics import median
from register import VIDEO


def bytes_per_direction(k, left=None):
    # One direction crosses left*right directed peer pairs. For every layer
    # QKV and O account for four vectors in forward, recompute and backward.
    model, _, h, w, op, batch, frames, sp, _ = k
    assert op == "DIT" and sp > 0
    assert left is None or 0 <= left <= sp
    left = min(sp, 8) if left is None else left
    right = sp - left
    assert 0 <= min(left, right) and max(left, right) <= 8
    if not left or not right:
        return 0
    depth, heads, dim = VIDEO[model]
    assert heads % sp == 0
    tokens = ceil(frames / 4) * (h // 16) * (w // 16)
    return (
        2 * 12 * depth * batch * ceil(tokens / sp) * (heads // sp) * dim * left * right
    )


def residuals(anchors, local):
    points = []
    for key, obs in anchors.items():
        assert key[4] == "DIT" and key[-1] == 0
        traffic = bytes_per_direction(key)
        assert traffic > 0
        t, j = local(key)
        points.append(
            dict(
                key=key,
                bytes_per_direction=traffic,
                local_ms=t,
                local_j=j,
                ms_per_byte=max(0, obs["ms"] - t) / traffic,
                j_per_byte_rank=max(0, obs["energy_j"] - j) / traffic / key[7],
            )
        )
    return dict(
        points=points,
        ms_per_byte=median(p["ms_per_byte"] for p in points) if points else 0,
        j_per_byte_rank=median(p["j_per_byte_rank"] for p in points) if points else 0,
    )


def apply(local, link, key, left=None):
    volume = bytes_per_direction(key, left)
    return (
        local[0] + link["ms_per_byte"] * volume,
        local[1] + link["j_per_byte_rank"] * volume * key[7],
    )

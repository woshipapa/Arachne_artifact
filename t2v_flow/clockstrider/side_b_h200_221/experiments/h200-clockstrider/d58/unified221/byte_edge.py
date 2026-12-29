"""Independent release check on the first complete copy reaching one third.

All bytes come from existing, participating BF16 gradients. Build the layout
before the first warmup and check it against the real max-shape probe.
No timer, added stream, tensor conversion, extra copy or GPU synchronization.
"""

MODE = "r123-first-third-d2h-v1"
TRIAL = "edge123pc360t"
INITIAL_SITE_TRIAL = "edge124pc360t"
SITE_TRIAL = "edge124pc360f"
SITE_TRIALS = (INITIAL_SITE_TRIAL, SITE_TRIAL)
TRIALS = (TRIAL, *SITE_TRIALS)


def verify_trial(plan, name):
    assert name in TRIALS
    assert ("tcp124" in plan["chronology"]) == (name in SITE_TRIALS)
    if name in SITE_TRIALS:
        from unified221.fabric124 import verify_binding

        verify_binding(plan)


def crossing(sizes):
    assert sizes and all(type(n) is int and n > 0 for n in sizes)
    total = sum(sizes)
    prior = 0
    for ordinal, size in enumerate(sizes, 1):
        if 3 * (prior + size) >= total:
            return dict(
                total=total,
                params=len(sizes),
                first_bytes=sizes[0],
                previous_bytes=prior,
                trigger_bytes=size,
                ordinal=ordinal,
            )
        prior += size
    raise AssertionError("missing cumulative gradient threshold")


def cog_sizes():
    # D46: no affine layer norms or biases. QKV, projection, FFN up, FFN down.
    base = 2 * (48 * 64) ** 2
    return (3 * base, base, 4 * base, 4 * base) * 42


def contract():
    return dict(numerator=1, denominator=3, layout=crossing(cog_sizes()))


def verify(spec, expected):
    if type(expected) is dict:
        assert type(spec) is dict and spec.keys() == expected.keys()
        for key, val in expected.items():
            verify(spec[key], val)
    else:
        assert type(spec) is type(expected) and spec == expected


def bind(host, admission, plan):
    """Use the SP1 gradient result already shared by the existing admission gather."""
    import torch

    link = plan["chronology"]["release_edge"]
    assert link["mode"] == MODE
    verify_trial(plan, link["trial"])
    assert plan["world"] == 16 and plan["model"] == "cogvideox_5b"
    assert plan["geometry"] == [42, 48, 64]
    verify(link["byte_rule"], contract())
    assert host.byte_rule is None
    assert admission["unused"] == [] and admission["peak_abs"] > 0
    assert all(p.dtype == torch.bfloat16 for _, p in host.params)
    sizes = tuple(p.numel() * p.element_size() for _, p in host.params)
    assert sizes == cog_sizes()
    hit = crossing(sizes)
    verify(hit, link["byte_rule"]["layout"])
    verify(admission["bytes"], hit["total"])
    active = set(range(len(sizes)))
    if host.expected is not None:
        assert host.expected == active
    host.expected = active
    host.byte_rule = hit
    return hit.copy()


def verify_copy(mark, gradient):
    """Re-check the exact byte boundary, including warmup and unlocked arms."""
    seen = mark["byte_edge"]
    verify(seen, contract()["layout"])
    verify(mark["copied"], seen["previous_bytes"] + seen["trigger_bytes"])
    verify(gradient["params"], seen["params"])
    verify(gradient["payload_bytes"], seen["total"])
    verify(gradient["unused"], 0)
    assert 3 * seen["previous_bytes"] < seen["total"] <= 3 * mark["copied"]
    assert seen["ordinal"] > 1 and mark["copied"] < seen["total"]

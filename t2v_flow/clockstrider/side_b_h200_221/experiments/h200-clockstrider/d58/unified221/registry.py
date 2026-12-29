"""Bind the exact reference bytes, inputs, legal widths and paired orders."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from canonical58 import digest
from order58 import abba
from plan58 import base_dir, check_list, committed, seal
from register import ARMS, FRAMES, LANG, S8, S16, VIDEO, filehash, pure, read, write
from unified221 import VERSION, PIN
from unified221 import clockstrider_unified_r123 as core
from unified221.megatron_uniform_l2_portable_r123 import (
    abba_order,
    uniform_flexsp_layout,
    uniform_video_layout,
)

DEVICE = core.get_unified_device("h200")
LOCK = (
    "arachne_best_r122_portable.py",
    "clockstrider_unified_r123.py",
    "build_arachne_net_comm_plans_r122.py",
    "flexsp_comm_barrier_r123.py",
    "megatron_uniform_l2_portable_r123.py",
)


def prior_lock(root):
    """Verify the historical grid provenance without refitting or rewriting it."""
    items = read(root / "r123-references/pins.json")
    assert PIN == items["exp-exchange"]["pin"]
    records = (
        (root / "r123-references/exp-exchange/git-verified.sha256")
        .read_text()
        .splitlines()
    )
    expected = {Path(path).name: h for h, path in (x.split() for x in records)}
    return {p: expected[p] for p in LOCK}


def verify_lock(root):
    from unified221.revision import DEEP

    folder = root / "r123-ref9"
    check_list(folder)
    info = read(folder / "ref.json")
    assert info["rev"] == DEEP and info["original"] == PIN
    before = prior_lock(root)
    hashes = {p: ("8cb73cf7ba8a50b014d4f24730c20a8792579936b99249adc3d23d2fd76c7b81" if p == "flexsp_comm_barrier_r123.py" else filehash(Path(__file__).parent / p)) for p in LOCK}
    assert hashes == {p: info["files"][p] for p in LOCK}
    assert {k for k in hashes if hashes[k] != before[k]} == {
        "clockstrider_unified_r123.py",
        "megatron_uniform_l2_portable_r123.py",
    }
    return hashes


def widths(world, model):
    assert world in (8, 16)
    # The 16-GPU Cog expansion remains a separate record, not a primary candidate.
    return list(S8[model] if world == 8 or model == "cogvideox_5b" else S16[model])


def pilot(spec):
    m, w, res = spec["model"], spec["world"], spec["res"]
    assert spec["kind"] == "video-pilot" and spec["acts"] == "resident"
    pilot = deepcopy(spec)
    menu = widths(w, m)
    pilot["menu"] = [list(pure(m, k, w)) for k in menu]
    pilot.update(
        unified=VERSION,
        pins=PIN,
        calibration="blocking-host-bf16",
        template_sha=digest(spec),
    )
    base = [p for p in spec["grid"] if p["split"] == "fit"]
    hold = [p for p in spec["grid"] if p["split"] == "held"]
    for op in ("DIT", "VAE"):
        (center,) = [p for p in base if p["op"] == op and p["target"]]
        assert center["shape"][1] == FRAMES[res][2] and center["sp"] in menu
        for k in sorted(set(menu) - {a for a, _ in spec["menu"]}):
            base.append(dict(center, sp=k, target=0))
        anchors = [p for p in base if p["op"] == op]
        assert len(anchors) == len(menu) + 3
        assert sum(int(p["target"] != 0) for p in anchors) == 1
        assert {(p["sp"], p["shape"][1]) for p in anchors if not p["target"]} == (
            {(center["sp"], f) for f in FRAMES[res][0]}
            | {(k, FRAMES[res][2]) for k in menu}
        )
    pilot["grid"] = base + hold
    for point in pilot["grid"]:
        assert point["sp"] in menu
        assert (point["shape"][1] in FRAMES[res][1]) == (point["split"] == "held")
    return pilot


def protocols():
    five = abba()
    assert all(sorted(x) == sorted(ARMS) for x in five)
    assert all(five[i] == five[i + 1][::-1] for i in range(0, 60, 2))
    assert all(set(Counter(c).values()) == {10} for c in zip(*five[10:], strict=True))
    two = [abba_order(i) for count in (10, 50) for i in range(count)]
    assert all(set(Counter(c).values()) == {25} for c in zip(*two[10:], strict=True))
    layouts = {}
    for world in (8, 16):
        family = "h200" if world == 8 else "h200_n16"
        for m in [*LANG, *VIDEO]:
            layout = uniform_flexsp_layout if m in LANG else uniform_video_layout
            dp, sp, groups = layout(family, m)
            assert [r for g in groups for r in g] == list(range(world))
            assert dp * sp == world and all(len(g) == sp for g in groups)
            if m in VIDEO:
                assert pure(m, sp, world) == (sp, 1)
            else:
                assert all(x % sp == 0 for x in LANG[m][-2:])
            layouts[f"{world}-{m}"] = dict(dp=dp, sp=sp, groups=groups)
    return dict(
        version=VERSION,
        device=dict(asdict(DEVICE), rungs=(0, 1650, 1500, 1350, 1200)),
        five=five,
        megatron=two,
        layouts=layouts,
        kept_separate=S16["cogvideox_5b"],
        warmup=10,
        measured=50,
        perm=core.FIXED_PERM_2X8,
        phase_ema_span=2,
        overshoot_ratio=1.005,
        queue_alarm_ms=5,
        descent_slack=0.03,
        rollback_slack=0.01,
    )


def generate(dest):
    root = base_dir()
    for leaf in ("r123-references", "r108"):
        check_list(root / leaf)
        committed(root / leaf / "SHA256SUMS")
    inputs = read(root / "r108/videos.json")
    config = protocols()
    config.update(
        lock=prior_lock(root),
        pins=committed(root / "r123-references/pins.json"),
        inputs=committed(root / "r108/SHA256SUMS"),
    )
    dest.mkdir()
    write(dest / "protocol.json", config)
    for w in (8, 16):
        for m in VIDEO:
            for res in FRAMES:
                key = f"{m}-{res}"
                path = f"{w}-{key}.json"
                spec = read(root / "r108" / path)
                assert spec["inputs"] == digest(inputs[key])
                data = pilot(spec)
                write(dest / path, data)
                print(path, len(data["grid"]), len(data["menu"]))
    seal(dest)


if __name__ == "__main__":
    import sys

    generate(Path(sys.argv[1]))

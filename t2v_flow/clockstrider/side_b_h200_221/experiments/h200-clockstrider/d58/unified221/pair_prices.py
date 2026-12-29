"""Pin each two-site service grid to a verified wire probe and operator control."""

from pathlib import Path
import sys
from plan58 import base_dir, committed, check_list, seal
from register import read, write
from unified221.calibration import GRID
from unified221.registry import DEVICE

SERVICES = "pair2-services"


def price(name):
    from unified221.pair_audit import audit

    assert name and Path(name).name == name
    base = base_dir()
    raw = base / "raw" / name
    d = base / "pair2-prices" / name
    check_list(d)
    manifest = committed(d / "SHA256SUMS")
    p = read(d / "prices.json")
    assert p == audit(raw)
    return p, manifest


def binding(p, manifest):
    return dict(
        operators=p["name"],
        manifest=manifest,
        raw=p["raw_sha"],
        wire=p["wire_manifest"],
        channels=p["channels"],
    )


def emit(name):
    data, manifest = price(name)
    grid = base_dir() / GRID
    check_list(grid)
    out = base_dir() / SERVICES / name
    out.mkdir(parents=True)
    paths = sorted(list(grid.glob("16-*.json")) + list(grid.glob("pilot16-*.json")))
    assert len(paths) == 12
    for path in paths:
        committed(path)
        spec = read(path)
        assert spec["world"] == 16
        write(out / path.name, dict(spec, pair2=binding(data, manifest)))
    seal(out)


def confirm(spec, folder):
    p = spec["pair2"]
    assert spec["world"] == 16 and folder == base_dir() / SERVICES / p["operators"]
    control, manifest = price(p["operators"])
    assert binding(control, manifest) == p
    return control


def enrich(grid, folder, ref):
    from site58 import workers

    binding0 = grid["pair2"]
    name = binding0["operators"]
    operator = base_dir() / "raw" / name
    assert workers(operator) == workers(folder)
    p, manifest = price(name)
    assert binding(p, manifest) == binding0 and binding0["wire"] == ref["probe_sha"]
    assert (
        p["channels"] == ref["channels"]
        if ref["kind"] == "video"
        else ref["channels"] == 4
    )
    return dict(
        ref,
        operators=binding0,
        layer_pairs=p["pairs"],
        handoff=p["handoff"],
        gradient=p["allreduce"],
        barrier=p["wait"],
    )


def charge(physical, link, model_link, k, left):
    """Select one incremental curve. Single-site placements pay zero bytes."""
    from link58 import apply, bytes_per_direction

    v = bytes_per_direction(k, left)
    if not v:
        return physical
    w = k[7]
    if w > 8:
        assert model_link["points"]
        return apply(physical, model_link, k, left)
    (same,) = [x for x in link["layer_pairs"] if x["sp"] == w]
    return apply(physical, same, k, left)


def gradient_charge(params, allreduce):
    """The additive, all-rank DP phase is outside compute slack on every placement."""
    small, large = allreduce
    assert [r["mib"] for r in allreduce] == [64, 1024]
    volume = params * 2
    assert params > 0 and volume % 256 == 0
    n, left = divmod(volume, 2**30)

    def partial(key):
        x = left / 2**20
        if x <= 64:
            return small[key] * x / 64
        return small[key] + (large[key] - small[key]) * (x - 64) / 960

    return dict(
        bytes_per_direction=volume,
        buckets=n + int(left > 0),
        **{
            k: n * large[k] + partial(k)
            for k in ("ms", "total_j", "local_ms", "tcp_ms")
        },
    )


def measured_wait(prov, link):
    barrier = link["barrier"]
    assert (
        barrier["net_w"] >= 0
        and barrier["wait_equivalent_w"] == DEVICE.park_w + barrier["net_w"]
    )
    if barrier["flags"]:
        assert barrier["net_w"] == 0
    # Keep dynamic and dedicated barrier evidence separate and take the more
    # conservative savings when both were observed on that workload.
    prov["service_wait_w"] = prov["wait_w"]
    other = prov.get("barrier", {}).get("wait_equivalent_w")
    prov["wait_w"] = (
        min(barrier["wait_equivalent_w"], other)
        if other is not None
        else barrier["wait_equivalent_w"]
    )


def install(spec, handles, rank, device, gather, group):
    from video_link import install as attach
    from video_inputs import task

    assert spec["kind"] == "video-pilot" and spec["world"] == 16
    crossed = [
        task(spec["largest"], i, range(w), "DIT")
        for i, (w, _) in enumerate(spec["menu"])
        if w > 8
    ]
    if not crossed:
        return
    record = dict(tasks=crossed)
    frame = dict(
        kind="video",
        world=16,
        chronology=dict(video_link=spec["pair2"]),
        records=[dict(base=record, l1=record)],
    )
    attach(frame, handles, rank, device, gather, group)


if __name__ == "__main__":
    emit(sys.argv[1])

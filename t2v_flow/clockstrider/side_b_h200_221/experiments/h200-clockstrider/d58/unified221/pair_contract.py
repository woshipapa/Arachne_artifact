"""Two-site operator controls. Only use the channel chosen by the earlier wire probe."""

from math import ceil
from pathlib import Path

from register import VIDEO, pure, read, write
from plan58 import base_dir, committed, check_list, seal
from unified221 import VERSION

MODEL = "cogvideox_5b"
SHAPE = [1, 13, 352, 656]
LOCAL = (1, 2, 3, 4, 6, 8)
SPLIT = (2, 3, 4, 6, 8, 12, 16)
FOLDER = "pair2-operators"
PROTOCOL = "PAIR-2-OPS.md"
BATCH_PROTOCOL = "PAIR-2-OPS-GRADIENT-8.md"
CALLS = 8


def groups():
    order = []
    for w in (*LOCAL, 12, 16):
        if w in LOCAL:
            for start in (0, 8):
                order.append(list(range(start, start + w)))
        if w in SPLIT:
            left = w // 2
            order.append(list(range(left)) + list(range(8, 8 + w - left)))
    return order


def direction(gang):
    """BF16 QKV/O forward, rematerialization and backward, one real block."""
    b, f, h, w = SHAPE
    s = len(gang)
    left = sum(i < 8 for i in gang)
    _, heads, dim = VIDEO[MODEL]
    assert pure(MODEL, s, 16) == (s, 1)
    return (
        2
        * 12
        * b
        * ceil(ceil(f / 4) * (h // 16) * (w // 16) / s)
        * (heads // s)
        * dim
        * left
        * (s - left)
    )


def schedule(*, grouped=False):
    # Repeats for high-throughput NVLink groups keep meter deltas identifiable.
    out = []
    for gang in groups():
        cross = bool(direction(gang))
        out.append(
            dict(
                op="layer",
                gang=gang,
                medium="Gloo/TCP" if cross else "NVLink",
                repeats=3 if cross else 48,
                bytes_per_direction=direction(gang),
            )
        )
    for size in (64, 1024):
        out.append(
            dict(
                op="allreduce",
                mib=size,
                repeats=3,
                channels=4,
                bytes_per_direction=size * 2**20,
            )
        )
    if grouped:
        assert out[-2]["mib"] == 64
        out[-2]["calls_per_window"] = CALLS
    out.append(dict(op="handoff", shape=[1, 13, 352, 656], repeats=8))
    for target in (0, 900, 900, 0, 900, 0, 0, 900):
        out.append(dict(op="barrier", target=target, ns=2000000000))
    return out


def validate(p):
    assert p["kind"] == "pair-layers" and p["world"] == 16
    assert p["unified"] == VERSION and p["partner"] == 2
    assert p["shape"] == SHAPE and p["model"] == MODEL
    grouped = "batch_protocol" in p
    if grouped:
        ref = p["batch_protocol"]
        assert len(ref) == 64 and int(ref, 16) > 0
    assert p["rows"] == schedule(grouped=grouped) and p["clocks"] == [0, 1500, 900]
    assert p["channels"] in (0, 4, 8, 16) and p["medium"] == "Gloo/TCP"
    assert p["transport"] == dict(
        lookahead=2,
        max_inflight=1,
        multi_broker=True,
        parallel_h2d=True,
        prefetch=True,
        timeout=120,
    )
    for k in ("identity", "wire_manifest", "registration"):
        assert len(p[k]) == 64 and int(p[k], 16) > 0


def declaration(raw, *, grouped=False):
    from unified221.network import reconstruct

    ref = reconstruct(raw)
    base = base_dir()
    source = base / "pair2"
    check_list(source)
    check_list(base / "handoff")
    result = dict(
        kind="pair-layers",
        unified=VERSION,
        world=16,
        partner=2,
        identity=committed(source / "identity.json"),
        clocks=[0, 1500, 900],
        wire_manifest=committed(raw / "SHA256SUMS"),
        wire_probe=raw.name,
        registration=committed(base / PROTOCOL),
        channels=ref["video"]["channels"],
        medium=ref["video"]["medium"],
        shape=SHAPE,
        model=MODEL,
        rows=schedule(grouped=grouped),
        transport=read(base / "handoff/broker16.json")["transport"],
    )
    if grouped:
        result["batch_protocol"] = committed(base / BATCH_PROTOCOL)
    assert ref["flex"]["channels"] == 4
    validate(result)
    return result


def generate(raw, folder, *, grouped=False):
    assert folder.resolve().parent == base_dir() / FOLDER
    result = declaration(raw, grouped=grouped)
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "plan.json", result)
    seal(folder)
    print(result["channels"], len(result["rows"]), result["wire_manifest"])


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("probe", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--group-64", action="store_true")
    args = parser.parse_args()
    generate(args.probe, args.destination, grouped=args.group_64)

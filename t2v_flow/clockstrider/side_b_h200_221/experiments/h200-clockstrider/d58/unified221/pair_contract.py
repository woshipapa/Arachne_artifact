"""Two-site operator controls. Only use the channel chosen by the earlier wire probe."""

from math import ceil
from pathlib import Path
import sys

from register import VIDEO, pure, read, write
from plan58 import base_dir, committed, check_list, seal
from unified221 import VERSION

MODEL = "cogvideox_5b"
SHAPE = [1, 13, 352, 656]
LOCAL = (1, 2, 3, 4, 6, 8)
SPLIT = (2, 3, 4, 6, 8, 12, 16)
FOLDER = "pair2-operators"
PROTOCOL = "PAIR-2-OPS.md"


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


def schedule():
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
    out.append(dict(op="handoff", shape=[1, 13, 352, 656], repeats=8))
    for target in (0, 900, 900, 0, 900, 0, 0, 900):
        out.append(dict(op="barrier", target=target, ns=2000000000))
    return out


def validate(p):
    assert p["kind"] == "pair-layers" and p["world"] == 16
    assert p["unified"] == VERSION and p["partner"] == 2
    assert p["shape"] == SHAPE and p["model"] == MODEL
    assert p["rows"] == schedule() and p["clocks"] == [0, 1500, 900]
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


def declaration(raw):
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
        rows=schedule(),
        transport=read(base / "handoff/broker16.json")["transport"],
    )
    assert ref["flex"]["channels"] == 4
    validate(result)
    return result


def generate(raw, folder):
    assert folder.resolve().parent == base_dir() / FOLDER
    result = declaration(raw)
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "plan.json", result)
    seal(folder)
    print(result["channels"], len(result["rows"]), result["wire_manifest"])


if __name__ == "__main__":
    generate(*map(Path, sys.argv[1:]))

"""R123 additional sparse, delivered-clock anchors. Older grids remain immutable."""

from copy import deepcopy
from pathlib import Path
from register import read, write, CLOCKS, FRAMES, VIDEO, LANG
from plan58 import base_dir, committed, check_list, seal

DIRECT = (1050, 900)
LANGUAGE = CLOCKS + DIRECT
GRID = "unified-reg-3"
NOTE = "UNIFIED-3.md"
TAG = "r123-direct-1050-900-v1"


def extended(spec):
    if "direct" not in spec:
        return False
    binding = spec["direct"]
    assert binding["version"] == TAG and tuple(binding["mhz"]) == DIRECT
    assert len(binding["parent"]) == len(binding["protocol"]) == 64
    return True


def flex_clocks(spec):
    legal = LANGUAGE if extended(spec) else CLOCKS
    assert tuple(spec["clocks"]) == legal
    return legal


def extend(source, parent_sha, protocol_sha):
    """Keep the Boost budget identical. No access to measurements or test values."""
    assert not extended(source)
    data = deepcopy(source)
    data["direct"] = dict(
        version=TAG, parent=parent_sha, protocol=protocol_sha, mhz=list(DIRECT)
    )
    assert tuple(source["clocks"]) == CLOCKS
    data["clocks"] = list(LANGUAGE)
    if source["kind"] == "flexpilot":
        assert flex_clocks(data) == LANGUAGE
        return data
    assert source["kind"] == "video-pilot"
    fit = [p for p in data["grid"] if p["split"] == "fit"]
    test = [p for p in data["grid"] if p["split"] == "held"]
    assert fit + test == data["grid"]
    for op in ("DIT", "VAE"):
        (lock,) = [p for p in fit if p["op"] == op and p["target"]]
        assert lock["target"] == source["roles"]["locked_low_" + op.lower()]
        assert lock["shape"][1] == FRAMES[source["res"]][2]
        assert dict(lock, target=0) in fit
        fit.extend(dict(lock, target=t) for t in DIRECT)
    data["grid"] = fit + test
    assert [p for p in data["grid"] if p["target"] not in DIRECT] == source["grid"]
    assert all(
        (p["shape"][1] in FRAMES[data["res"]][1]) == (p["split"] == "held")
        for p in data["grid"]
    )
    return data


def filename(kind, world, model, res=None):
    if kind in ("flex", "flexpilot"):
        return f"pilot{world}-{model}.json"
    assert kind in ("video", "video-pilot") and res in FRAMES
    return f"{world}-{model}-{res}.json"


def declaration(kind, world, model, res=None):
    name = filename(kind, world, model, res)
    original = (
        base_dir() / ("unified-flex-reg-1" if model in LANG else "unified-reg-1") / name
    )
    return extend(read(original), committed(original), committed(base_dir() / NOTE))


def check_source(path, spec):
    if extended(spec):
        args = spec["kind"], spec["world"], spec["model"], spec.get("res")
        assert path.name == filename(*args)
        expected = declaration(*args)
        if spec["world"] == 16:
            from unified221.pair_prices import confirm

            confirm(spec, path.parent)
            assert spec == dict(expected, pair2=spec["pair2"])
        else:
            assert path.parent == base_dir() / GRID and spec == expected
    else:
        prior = "unified-flex-reg-1" if spec["kind"] == "flexpilot" else "unified-reg-1"
        assert path.parent == base_dir() / prior


def verify_plan(data):
    """Bind each new application back to the exact grid used on those devices."""
    if not extended(data):
        return
    grid = base_dir() / GRID
    check_list(grid)
    args = data["kind"], data["world"], data["model"], data["domain"]
    spec = declaration(*args)
    path = grid / filename(*args)
    assert data["direct"] == spec["direct"] and read(path) == spec
    if data["world"] == 16:
        from unified221.pair_prices import SERVICES
        from unified221.network import link_receipt

        proof = data["provenance"]
        observed = link_receipt(base_dir() / "raw" / proof["pilot"])
        for key, val in observed.items():
            assert proof["link"][key] == val
        if data["kind"] == "video":
            assert data["chronology"]["video_link"] == proof["link"]
        else:
            assert data["transport"] == proof["link"]
        grid = base_dir() / SERVICES / observed["operators"]["operators"]
        check_list(grid)
        path = grid / path.name
        assert read(path) == dict(spec, pair2=observed["operators"])
    assert data["provenance"]["grids"] == committed(grid / "SHA256SUMS")
    raw = base_dir() / "raw" / data["provenance"]["pilot"] / "receipt.json"
    from plan58 import root

    meta = read(raw)
    assert root() / meta["plan"] == path and meta["plan_sha256"] == committed(path)


def generate(dest):
    assert dest.resolve() == base_dir() / GRID
    for name in ("unified-flex-reg-1", "unified-reg-1"):
        check_list(base_dir() / name)
        committed(base_dir() / name / "SHA256SUMS")
    dest.mkdir()
    for world in (8, 16):
        specs = [("video-pilot", world, m, r) for m in VIDEO for r in FRAMES]
        specs += [("flexpilot", world, m, None) for m in LANG]
        for args in specs:
            data = declaration(*args)
            out = dest / filename(*args)
            write(out, data)
            n = (
                len(data["grid"])
                if "grid" in data
                else len(flex_clocks(data))
                * len(data["widths"])
                * (len(data["fit"]) + len(data["held"]))
            )
            print(out.name, n)
    seal(dest)


if __name__ == "__main__":
    import sys

    generate(Path(sys.argv[1]))

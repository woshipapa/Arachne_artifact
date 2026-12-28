"""Bind a new execution variant to an immutable video plan, including all vetoes."""

from copy import deepcopy
from pathlib import Path
import sys

from plan58 import base_dir, root, check_list, seal, committed
from clock_segments import latest
from order58 import original
from register import read, write
from .dispatch import VERSION, POLL_S
from .evidence import MAX_SAMPLE_GAP_NS

SPEC = "TERMINAL-1.md"


def current(plan):
    return "terminal" in plan.get("chronology", {})


def binding(path, original_plan):
    path = path.resolve()
    assert path.name == "ordered.json" and path.parent.parent == base_dir() / "orders"
    assert not current(original_plan) and latest(original_plan)
    assert "video_init" not in original_plan["chronology"]
    assert original_plan["kind"] == "video"
    assert path.parent.name.isalnum() and original_plan == read(path)
    check_list(path.parent)
    original(path, original_plan)
    return dict(
        mode=VERSION,
        purpose="engineering_validation",
        marker="ceil(depth/4) checkpoint recomputes remaining",
        phase="last local DiT only",
        poll_us=int(POLL_S * 1_000_000),
        max_gap_ns=MAX_SAMPLE_GAP_NS,
        min_time_fraction=[1, 2],
        registration=committed(base_dir() / SPEC),
        parent=str(path.relative_to(root())),
        sha256=committed(path),
    )


def check(plan):
    assert current(plan)
    clone = deepcopy(plan)
    spec = clone["chronology"].pop("terminal")
    path = (root() / spec["parent"]).resolve()
    assert spec == binding(path, clone)
    return spec


def build(path, dest):
    src = read(path)
    spec = binding(path, src)
    assert (
        src["world"] == 8 and src["model"] == "wan21_1_3b" and src["domain"] == "360p"
    )
    plan = deepcopy(src)
    plan["chronology"]["terminal"] = spec
    assert check(plan) == spec
    assert dest.parent.resolve() == base_dir() / "orders"
    dest.mkdir(exist_ok=False)
    write(dest / "ordered.json", plan)
    seal(dest)


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))

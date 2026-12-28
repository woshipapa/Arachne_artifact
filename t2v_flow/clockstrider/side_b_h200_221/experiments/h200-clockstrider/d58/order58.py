"""Optional, separately sealed order control. The original plan is never edited."""

from collections import Counter
from pathlib import Path
import random
import sys
from register import ARMS, read, write, filehash
from plan58 import root, seal, committed, check_list


def design():
    # Ten sequences for five treatments, including the reversed square.
    # Across every 10 inputs each arm appears twice at every position and
    # each directed predecessor pair occurs twice within an input.
    rng = random.Random(2027)
    square = [[(i + j) % 5 for j in (0, 1, 4, 2, 3)] for i in range(5)]
    rows = square + [g[::-1] for g in square]
    orders = []
    for block in range(5):
        labels = list(ARMS)
        indices = list(range(10))
        if block:
            rng.shuffle(labels)
            rng.shuffle(indices)
        else:
            tail = indices[1:]
            rng.shuffle(tail)
            indices = [0] + tail
        q = [[labels[i] for i in rows[j]] for j in indices]
        assert all(
            Counter(col) == Counter({a: 2 for a in ARMS})
            for col in zip(*q, strict=True)
        )
        assert Counter((a, b) for line in q for a, b in zip(line, line[1:])) == Counter(
            {(a, b): 2 for a in ARMS for b in ARMS if a != b}
        )
        orders.extend(q)
    assert len(orders) == 50 and orders[0][0] == "Base"
    return orders


def abba():
    # Each pair shares its own Williams row. Position and predecessor
    # frequencies are also exact over each complete group of ten inputs.
    rng = random.Random(2027)
    result = []
    for block in range(6):
        labels = [ARMS[k] for k in (0, 1, 3, 4, 2)]
        shifts = list(range(5))
        if block > 1:
            rng.shuffle(labels)
            rng.shuffle(shifts)
        group = []
        for i in shifts:
            forward = [labels[(i + j) % 5] for j in (0, 1, 4, 2, 3)]
            group.extend([forward, forward[::-1]])
        assert all(
            Counter(col) == Counter({a: 2 for a in ARMS})
            for col in zip(*group, strict=True)
        )
        assert Counter(
            (a, b) for row in group for a, b in zip(row, row[1:])
        ) == Counter({(a, b): 2 for a in ARMS for b in ARMS if a != b})
        result += group
    assert result[10] == result[0] == list(ARMS)
    assert all(result[i] == result[i + 1][::-1] for i in range(0, 60, 2))
    return result


def link_spec():
    from plan58 import base_dir
    from lanes_audit import choose

    selected = base_dir() / "transport" / "lanes01"
    check_list(selected)
    data = read(selected / "choice.json")
    raw = base_dir() / "raw" / "lanes01"
    assert committed(raw / "SHA256SUMS") == data["raw"]
    timing = {k: [] for k in (0, 4, 8, 16)}
    for x in data["cells"]:
        timing[x["lanes"]].append(x["ms"])
    assert all(len(v) == 2 for v in timing.values())
    count, totals = choose(timing)
    assert count == data["channels"] and all(
        data["sums_ms"][str(k)] == v for k, v in totals.items()
    )
    return dict(
        choice=committed(selected / "choice.json"), channels=count, medium="Gloo/TCP"
    )


def validate(plan):
    z = plan["chronology"]
    if plan.get("canonical"):
        assert z["kind"] == "ABBA-Williams-2027"
        assert z["warmup"] + z["sequences"] == abba()
    else:
        assert z["sequences"] == design()


def warmup_order(plan):
    groups = plan.get("chronology", {}).get("warmup", [ARMS] * 10)
    assert len(groups) == 10
    return [(i, a) for i, g in enumerate(groups) for a in g]


def order(plan):
    if "chronology" not in plan:
        return [(i, a) for a in ARMS for i in range(10, 60)]
    rows = plan["chronology"]["sequences"]
    validate(plan)
    return [(i, a) for i, v in enumerate(rows, 10) for a in v]


def original(path, plan):
    if "chronology" not in plan:
        return path
    source = plan["chronology"]
    cap = root() / source["base_plan"]
    check_list(cap.parent)
    assert filehash(cap) == source["parent"]
    assert read(cap) == {k: v for k, v in plan.items() if k != "chronology"}
    validate(plan)
    if "terminal" in source:
        from terminal.envelope import check

        check(plan)
    if "flex_timing" in source:
        from causal58 import REGISTRATION, enabled

        assert enabled(plan)
        spec = source["flex_timing"]
        assert spec["registration"] == committed(
            root() / "results/h200-clockstrider/d58" / REGISTRATION
        )
        parent = root() / spec["plan"]
        assert parent.name == "ordered.json"
        assert (
            parent.resolve().parent.parent
            == (root() / "results/h200-clockstrider/d58/orders").resolve()
        )
        check_list(parent.parent)
        assert spec["sha256"] == committed(parent)
        old = read(parent)
        assert old["chronology"] == {
            k: v for k, v in source.items() if k != "flex_timing"
        }
        assert set(old) == set(plan)
        assert all(plan[k] == v for k, v in old.items() if k != "chronology")
    if "video_init" in source or "video_init_ref" in source:
        from video_init58 import binding
        from clock_segments import latest

        assert latest(plan) and "shape_init" not in source
        ref = source["video_init_ref"]
        assert ref["registration"] == committed(
            root() / "results/h200-clockstrider/d58/VIDEO-PRIMING-1.md"
        )
        parent = root() / ref["plan"]
        check_list(parent.parent)
        assert ref["sha256"] == committed(parent)
        assert source["video_init"] == binding(plan)
        previous = read(parent)
        assert previous["chronology"] == {
            k: v for k, v in source.items() if k not in {"video_init", "video_init_ref"}
        }
        assert all(previous[k] == plan[k] for k in previous if k != "chronology")
        assert set(previous) == set(plan)
    if "shape_init" in source or "prime_registration" in source:
        from primes58 import binding

        assert plan.get("canonical") and source["shape_init"] == binding(plan)
        assert source["prime_registration"] == committed(
            root() / "results/h200-clockstrider/d58/PRIMING-1.md"
        )
    if "flex_clock" in source or "flex_clock_registration" in source:
        from clock_segments import flex_latest

        assert flex_latest(plan) and source["flex_clock_registration"] == committed(
            root() / "results/h200-clockstrider/d58/FLEX-CLOCK-1.md"
        )
    if "clock_mode" in source or "clock_registration" in source:
        from clock_segments import enabled, registration

        assert enabled(plan)
        assert source["clock_registration"] == committed(
            root()
            / "results/h200-clockstrider/d58"
            / registration(source["clock_mode"])
        )
    if plan.get("canonical") and plan["world"] == 16 and plan["kind"] == "video":
        assert source["video_link"] == link_spec()
    return cap


def register(cap, dest):
    check_list(cap.parent)
    doc = read(cap)
    assert "chronology" not in doc
    spec = dict(
        base_plan=str(cap.resolve().relative_to(root())),
        parent=committed(cap),
        sequences=design(),
    )
    if doc.get("canonical"):
        a = abba()
        spec.update(warmup=a[:10], sequences=a[10:], kind="ABBA-Williams-2027")
    if doc.get("canonical") and doc["kind"] == "flex":
        from primes58 import binding

        from clock_segments import FLEX

        spec["flex_clock"] = FLEX
        spec["flex_clock_registration"] = committed(
            root() / "results/h200-clockstrider/d58/FLEX-CLOCK-1.md"
        )
        spec["shape_init"] = binding(doc)
        spec["prime_registration"] = committed(
            root() / "results/h200-clockstrider/d58/PRIMING-1.md"
        )
    if doc.get("canonical") and doc["kind"] == "video":
        from clock_segments import LATEST, registration

        spec["clock_mode"] = LATEST
        spec["clock_registration"] = committed(
            root() / "results/h200-clockstrider/d58" / registration(LATEST)
        )
    if doc.get("canonical") and doc["world"] == 16 and doc["kind"] == "video":
        spec["video_link"] = link_spec()
    doc["chronology"] = spec
    assert original(cap, doc) == cap.resolve()
    dest.mkdir(parents=True)
    write(dest / "ordered.json", doc)
    seal(dest)


def diagnostic(parent, dest):
    from video_init58 import binding
    from clock_segments import latest

    doc = read(parent)
    assert parent.name == "ordered.json" and parent.parent.name in (
        "wan8p360",
        "cog8p360",
    )
    assert latest(doc) and "video_init" not in doc["chronology"]
    assert original(parent, doc) != parent
    doc["chronology"]["video_init"] = binding(doc)
    doc["chronology"]["video_init_ref"] = dict(
        plan=str(parent.resolve().relative_to(root())),
        sha256=committed(parent),
        registration=committed(
            root() / "results/h200-clockstrider/d58/VIDEO-PRIMING-1.md"
        ),
    )
    original(parent, doc)
    dest.mkdir(parents=True)
    write(dest / "ordered.json", doc)
    seal(dest)


def timing(parent, dest):
    from causal58 import VERSION, REGISTRATION
    from clock_segments import flex_latest

    doc = read(parent)
    assert flex_latest(doc) and "flex_timing" not in doc["chronology"]
    assert original(parent, doc) != parent
    doc["chronology"]["flex_timing"] = dict(
        version=VERSION,
        plan=str(parent.resolve().relative_to(root())),
        sha256=committed(parent),
        registration=committed(root() / "results/h200-clockstrider/d58" / REGISTRATION),
    )
    original(parent, doc)
    dest.mkdir(parents=True)
    write(dest / "ordered.json", doc)
    seal(dest)


if __name__ == "__main__":
    if sys.argv[1] == "--causal":
        timing(*map(Path, sys.argv[2:]))
    elif sys.argv[1] == "--video-init":
        diagnostic(*map(Path, sys.argv[2:]))
    else:
        register(*map(Path, sys.argv[1:]))

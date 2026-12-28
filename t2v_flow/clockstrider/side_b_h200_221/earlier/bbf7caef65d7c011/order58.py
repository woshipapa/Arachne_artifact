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


def order(plan):
    if "chronology" not in plan:
        return [(i, a) for a in ARMS for i in range(10, 60)]
    rows = plan["chronology"]["sequences"]
    assert rows == design()
    return [(i, a) for i, v in enumerate(rows, 10) for a in v]


def original(path, plan):
    if "chronology" not in plan:
        return path
    source = plan["chronology"]
    cap = root() / source["base_plan"]
    check_list(cap.parent)
    assert filehash(cap) == source["parent"]
    assert read(cap) == {k: v for k, v in plan.items() if k != "chronology"}
    assert source["sequences"] == design()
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
    doc["chronology"] = spec
    assert original(cap, doc) == cap.resolve()
    dest.mkdir(parents=True)
    write(dest / "ordered.json", doc)
    seal(dest)


if __name__ == "__main__":
    register(*map(Path, sys.argv[1:]))

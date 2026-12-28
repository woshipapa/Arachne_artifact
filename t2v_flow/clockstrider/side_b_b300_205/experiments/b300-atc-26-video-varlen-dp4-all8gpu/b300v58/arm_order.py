"""Five-arm Williams design, with a mirrored odd step for each even step."""

from collections import Counter

SCHEDULE = "williams5-even-forward-odd-reverse"


def order(arms, index):
    if len(set(arms)) != 5 or len(arms) != 5 or not 0 <= index < 60:
        raise ValueError("expected five distinct arms and a W8 tape position")
    offset = index // 2 % 5
    seq = tuple(arms[(offset + j) % 5] for j in (0, 1, 4, 2, 3))
    return seq[::-1] if index % 2 else seq


def validate(arms):
    for indices, expected in ((range(10), 2), (range(10, 60), 10)):
        rows = [order(arms, i) for i in indices]
        slots = Counter((a, i) for row in rows for i, a in enumerate(row))
        pairs = Counter((a, b) for row in rows for a, b in zip(row, row[1:]))
        if (
            len(slots) != 25
            or len(pairs) != 20
            or set(slots.values()) != set(pairs.values())
            or set(slots.values()) != {expected}
        ):
            raise ValueError("unbalanced slots or first-order carryover")
        if any(a != b[::-1] for a, b in zip(rows[::2], rows[1::2], strict=True)):
            raise ValueError("broken mirrored pair")

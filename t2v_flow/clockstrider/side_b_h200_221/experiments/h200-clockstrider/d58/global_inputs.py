"""Derive additional one-layer controls from the exact registered R104 rows."""

from global58 import design
from plan58 import base_dir, seal
from register import write, VIDEO

if __name__ == "__main__":
    dest = base_dir() / "global"
    dest.mkdir()
    write(dest / "local.json", design(8))
    remote = design(16)
    union = []
    for name in VIDEO:
        indices = [q["source"] for q in remote["pairs"] if q["model"] == name]
        piece = design(16, indices)
        union.extend(piece["pairs"])
        write(dest / (name + ".json"), piece)
    assert union == remote["pairs"]
    seal(dest)

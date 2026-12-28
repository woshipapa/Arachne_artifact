"""Create same-input, independently sealed R104 model/geometry blocks for the slow link."""

from pathlib import Path
import sys
from register import read, write, filehash, micros, VIDEO, FRAMES
from plan58 import base_dir, check_list, seal
from package58 import EXP


def make(dest):
    folder = base_dir() / "raw/stripe01"
    check_list(folder)
    assert read(folder / "receipt.json")["process_pass"]
    rows = read(folder / "a" / EXP / "result.json")["rows"]
    counts = [1, 4, 16, 32, 64]
    assert sorted((r["mib"], r["stripes"]) for r in rows) == [
        (m, c) for m in [16, 64] for c in counts
    ]
    count = min(
        counts, key=lambda k: sum(r["T_iter_ms"] for r in rows if r["stripes"] == k)
    )
    assert count == 16
    source = base_dir() / "registration/matched16.json"
    plan = read(source)
    assert plan == micros(16)
    dest.mkdir()
    seen = []
    for model in VIDEO:
        for res in FRAMES:
            indices = [
                i
                for i, p in enumerate(plan["pairs"])
                if (p["model"], p["res"]) == (model, res)
            ]
            assert len(indices) == 2
            seen += indices
            batch = dict(
                plan,
                source=filehash(source),
                stripe_validation=filehash(folder / "SHA256SUMS"),
                channels=count,
                indices=indices,
                pairs=[plan["pairs"][i] for i in indices],
            )
            write(dest / f"{model}-{res}.json", batch)
    assert sorted(seen) == list(range(18))
    seal(dest)


if __name__ == "__main__":
    make(Path(sys.argv[1]))

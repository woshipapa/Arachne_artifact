#!/usr/bin/env python3
"""R98's paired video experiment with pure Ulysses at both SP caps."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exec_16h100_expanded_sp_r98 as original  # noqa: E402

# Give the R98 builder its own worker, R84 coordinator and R78 planner. Restore
# the public import immediately so other experiments retain their own menus.
worker = original.private_module(original.__name__)
sys.modules[original.__name__] = worker
try:
    r98 = worker.private_module("build_16h100_paired_matrix_r98")
finally:
    sys.modules[original.__name__] = original

p, require = r98.p, r98.require
MENUS = {
    worker.WAN: (1, 2, 3, 4, 6, 12),
    worker.HY: (2, 4, 6, 8, 12),
    worker.COG: (1, 2, 3, 4, 6, 8, 12, 16),
}
p.SPS.update(MENUS)
CELLS = r98.r84.CELLS = r98.PRIMARY
for model, menu in MENUS.items():
    require(all(sp <= 16 and p.usp(model, sp) == (sp, 1) for sp in menu), "impure R101 menu")


# Bind the wrapper on both hosts and at receipt verification. R98 admission
# checks the exact job grid, cap-specific widths, replay tasks and peak budget.
_bindings = r98.bindings


def bindings():
    return {**_bindings(), Path(__file__).name: p.sha(__file__)}


def matrix(cells=CELLS):
    doc = r98.matrix(cells)
    doc["schema"] = "r101-pure-ulysses"
    for cell, spec in doc["live"].items():
        model = cell.split("/")[0]
        for job in spec["jobs"]:
            sp = len(job["gpus"])
            require(
                sp in MENUS[model]
                and tuple(job["usp"]) == (sp, 1)
                and job["rank_bytes"]["total"] < worker.LIMIT,
                "unsafe R101 job",
            )
    return doc


r98.bindings = bindings
r98.r84.matrix = matrix
admission = r98.admission
fabric_env = r98.fabric_env


def main(argv=None):
    os.environ["GA_NUM_CORES"] = os.environ["OMP_NUM_THREADS"] = "1"
    r98.main(argv)


if __name__ == "__main__":
    main()

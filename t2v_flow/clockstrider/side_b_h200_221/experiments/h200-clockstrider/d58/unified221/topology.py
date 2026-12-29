"""Run native GA unchanged. Use a private split enumerator only in the L1 search."""

from collections import Counter
from contextlib import contextmanager
from copy import deepcopy

from unified221.arachne_best_r122_portable import (
    ArachneUnifiedConfig,
    ArachneUnifiedPolicy,
)
from unified221.clockstrider_unified_r123 import feasible_splits, FIXED_PERM_2X8
from unified221.build_arachne_net_comm_plans_r122 import (
    feasible_splits as reference_splits,
)


def candidate_splits(width, groups):
    if not set(groups).issubset({0, 1}):
        raise ValueError("expected two physical hosts")
    sizes = tuple(len(groups.get(i, ())) for i in range(2))
    splits = feasible_splits(width, *sizes)
    assert set(splits) == set(reference_splits(width, *sizes))
    # Do not pass count 0 to the stock candidate routine. gpus[-0:] is the
    # entire host. Omitting the empty factor is the same Cartesian product.
    return [{i: k for i, k in enumerate(split) if k} for split in splits]


@contextmanager
def local_options(scheduler):
    original = scheduler._generate_split_plans
    counts = Counter()

    def expanded(width, groups):
        options = candidate_splits(width, groups)
        counts["calls"] += 1
        for option in options:
            counts[f"{option.get(0, 0)}+{option.get(1, 0)}"] += 1
        return options

    try:
        scheduler._generate_split_plans = expanded
        yield counts
    finally:
        scheduler._generate_split_plans = original


def physical(tasks, world):
    policy = ArachneUnifiedPolicy(ArachneUnifiedConfig.default_for("h200", world))
    result = policy.prepare_dag_tasks(deepcopy(tasks))
    for a, b in zip(tasks, result, strict=True):
        assert {**a, "gpus": b["gpus"]} == b
        assert len(a["gpus"]) == len(set(b["gpus"]))
        if world == 16:
            assert sorted(FIXED_PERM_2X8[g] for g in a["gpus"]) == b["gpus"]
        else:
            assert a["gpus"] == b["gpus"]
    return result


def search(arg):
    from ga58 import trial_set, verify

    spec, source, table, check = arg
    world = spec["world"]
    shapes = source["shapes"]

    def jobs(field):
        rows = []
        for i, shape in enumerate(shapes):
            b, f, h, w = shape
            row = dict(task_id=i, dataset_id=f"{b}_{f}_{w}_{h}_{i}")
            for op in ("DIT", "VAE"):
                row[op.lower()] = [
                    (sp, table[tuple(shape), op, sp][field] / 1000)
                    for sp, _ in spec["menu"]
                ]
            rows.append(row)
        return rows

    native = trial_set(spec, shapes, jobs("native"), check)
    if world == 16:
        scheduler = verify()[0]
        previous = scheduler._generate_split_plans
        with local_options(scheduler) as counts:
            joint = trial_set(spec, shapes, jobs("boost"), check)
        assert scheduler._generate_split_plans is previous
        assert counts["calls"] > 0
        joint["feasible_splits"] = dict(counts)
    else:
        joint = trial_set(spec, shapes, jobs("boost"), check)
    return native, joint

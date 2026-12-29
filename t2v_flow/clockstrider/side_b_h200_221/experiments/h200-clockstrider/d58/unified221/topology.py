"""Unchanged native regressors, shared R124 topology and L1-only VAE colocation."""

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


def joint_placement(tasks, world):
    if world == 16:
        # The GA assigned physical devices using site-aware costs.
        # Preserve every DiT rank and the original order within each gang.
        from unified221.fabric124 import colocate

        return colocate(deepcopy(tasks))
    assert world == 8
    return physical(tasks, world)


@contextmanager
def counted(scheduler):
    """Delegate to the installed enumerator without sorting or filtering."""
    from unified221.fabric124 import tcp

    original = scheduler._generate_split_plans
    assert original is tcp.fair_priority1_split_plans
    counts = Counter()

    def enumerate_groups(k, machine_groups):
        options = original(k, machine_groups)
        counts["calls"] += 1
        for x in options:
            assert x and min(x.values()) > 0 and sum(x.values()) == k
            counts[f"{x.get(0,0)}+{x.get(1,0)}"] += 1
        return options

    try:
        scheduler._generate_split_plans = enumerate_groups
        yield counts
    finally:
        scheduler._generate_split_plans = original


def search(arg):
    from ga58 import trial_set, verify

    spec, source, table, check = arg
    world = spec["world"]
    shapes = source["shapes"]

    def jobs(field):
        rows = []
        ledger = []
        for i, shape in enumerate(shapes):
            b, f, h, w = shape
            row = dict(task_id=i, dataset_id=f"{b}_{f}_{w}_{h}_{i}")
            for op in ("DIT", "VAE"):
                choices = []
                for sp, ring in spec["menu"]:
                    assert ring == 1
                    data = table[tuple(shape), op, sp]
                    if world == 16:
                        from unified221.fabric124 import ga_time

                        ms, receipt = ga_time(spec, shape, op, sp, data, field)
                        if receipt is not None:
                            ledger.append(dict(slot=i, **receipt))
                    else:
                        ms = data[field]
                    choices.append((sp, ms / 1000))
                row[op.lower()] = choices
            rows.append(row)
        return rows, ledger

    if world == 8:
        assert "tcp124" not in spec
        return tuple(
            trial_set(spec, shapes, jobs(field)[0], check)
            for field in ("native", "boost")
        )

    from unified221.fabric124 import require_reference, tcp, MODULE_SHA

    require_reference()
    assert world == 16 and spec["tcp124"]["sha256"] == MODULE_SHA
    topo_fit = spec["tcp124"]["fit"]
    scheduler = verify()[0]
    previous = scheduler.TopologyModel.__init__, scheduler._generate_split_plans
    result = []
    with tcp.calibrated_topology_session(scheduler, topo_fit):
        for field in ("native", "boost"):
            data, ledger = jobs(field)
            with counted(scheduler) as counts:
                run = trial_set(spec, shapes, data, check)
            assert counts["calls"] > 0
            run.update(feasible_splits=dict(counts), wide=ledger, topology=topo_fit)
            result.append(run)
    assert previous == (
        scheduler.TopologyModel.__init__,
        scheduler._generate_split_plans,
    )
    return tuple(result)

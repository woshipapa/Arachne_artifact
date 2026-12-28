"""Use upstream GA v2 identically in both arms. Cache only deterministic calls."""

import io
import math
import os
import random
from contextlib import redirect_stdout, redirect_stderr, contextmanager
from functools import lru_cache
from price_video import verify
from register import pure

SEEDS = (101, 211, 307, 409, 521, 631, 743, 857)
GA = dict(population_size=50, num_generations=50, machine_size=8, use_topology=True)


@contextmanager
def memo(scheduler, jobs, n):
    """No randomness in either memoized function. No topology filter."""
    evaluate = scheduler.evaluate_chromosome_wrapper
    allocate = scheduler.find_best_gpu_allocation_v6
    first = []

    @lru_cache(maxsize=65536)
    def fitness(chromosome):
        return evaluate(list(chromosome), jobs, n, first[0], True)

    @lru_cache(maxsize=65536)
    def lookup(times, k, duration, start, threshold, beam, task_key):
        return allocate(
            list(times), k, duration, start, first[0], threshold, beam, task_key
        )

    def checked(topology):
        assert topology.enable_topology and topology.machine_size == 8
        if not first:
            first.append(topology)
        assert topology.fit_params == first[0].fit_params

    def cached_evaluation(
        chromosome, tasks_input, total_gpus, topology_model, use_topology
    ):
        assert tasks_input is jobs and total_gpus == n and use_topology
        checked(topology_model)
        return fitness(tuple(chromosome))

    def cached_allocation(
        gpu_timeline,
        k,
        base_duration,
        earliest_start_time,
        topology_model,
        lookahead_threshold=20.0,
        beam_width=5,
        task_key=None,
        log_file=None,
    ):
        checked(topology_model)
        assert log_file is None
        g, a, b, p = lookup(
            tuple(gpu_timeline),
            k,
            base_duration,
            earliest_start_time,
            lookahead_threshold,
            beam_width,
            task_key,
        )
        return list(g), a, b, p

    try:
        scheduler.evaluate_chromosome_wrapper = cached_evaluation
        scheduler.find_best_gpu_allocation_v6 = cached_allocation
        yield fitness, lookup
    finally:
        scheduler.evaluate_chromosome_wrapper = evaluate
        scheduler.find_best_gpu_allocation_v6 = allocate
        fitness.cache_clear()
        lookup.cache_clear()


def run_one(scheduler, jobs, n, seed):
    os.environ["GA_NUM_CORES"] = "1"
    random.seed(seed)
    output = io.StringIO()
    with redirect_stdout(output), redirect_stderr(output):
        trace, score = scheduler.genetic_algorithm_schedule_v2(jobs, n, **GA)
    assert "Falling back" not in output.getvalue()
    assert len(trace) == 2 * len(jobs) and math.isclose(max(v[5] for v in trace), score)
    return trace, score


def ordered(scheduler, trace, model, n, shapes):
    assert not scheduler.find_conflict_task_names(trace)
    raw = scheduler.trace_to_yaml_with_correct_deps(trace)
    assert len(raw) == 2 * len(shapes)
    ordered = []
    seen = set()
    while len(ordered) < len(raw):
        before = len(ordered)
        for t in raw:
            if t["name"] in seen or not set(t["dependencies"]).issubset(seen):
                continue
            slot = int(t["name"].split("_")[4])
            t.update(slot=slot, shape=shapes[slot])
            t["args"]["target_sm_mhz"] = 0
            assert t["args"]["sp"] == len(set(t["gpus"])) == len(t["gpus"])
            pure(model, len(t["gpus"]), n)
            if t["args"]["task_type"] == "DIT":
                assert t["args"]["data_source_task"] in t["dependencies"]
            ordered.append(t)
            seen.add(t["name"])
        assert len(ordered) > before
    return ordered


def trial_set(spec, shapes, jobs, compare=False):
    s = verify()[0]
    n = spec["world"]
    runs = []
    if compare:
        original = run_one(s, jobs, n, SEEDS[0])
    with memo(s, jobs, n) as cache:
        for seed in SEEDS:
            trace, score = run_one(s, jobs, n, seed)
            if seed == SEEDS[0] and compare:
                assert original == (trace, score)
            tasks = ordered(s, trace, spec["model"], n, shapes)
            runs.append(dict(score=score, seed=seed, trace=trace, tasks=tasks))
        stats = [v.cache_info()._asdict() for v in cache]
    return dict(trials=runs, cache=stats, inputs=jobs, checked=compare)


def search(arg):
    spec, source, table, compare = arg
    shapes = source["shapes"]
    widths = [w for w, _ in spec["menu"]]
    for w in widths:
        pure(spec["model"], w, spec["world"])

    def cost(i, op, sp, native):
        rec = table[tuple(shapes[i]), op, sp]
        return (rec["ms"] if native else rec["cs"][0][0]) / 1000.0

    def jobs(native):
        values = []
        for i, (b, f, h, w) in enumerate(shapes):
            v = dict(task_id=i, dataset_id=f"{b}_{f}_{w}_{h}_{i}")
            for op in ("VAE", "DIT"):
                v[op.lower()] = [(sp, cost(i, op, sp, native)) for sp in widths]
            values.append(v)
        return values

    return [trial_set(spec, shapes, jobs(native), compare) for native in (True, False)]

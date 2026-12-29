"""R72 unmeasured shape initialization. The dense oracle never enters this path."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from time import monotonic_ns
from register import filehash, sha, write, read

BUILD = "build_flexsp_monotonic_r72.py"
EXEC = "exec_flexsp_monotonic_r72.py"
SOURCES = {
    BUILD: "4516d652dd29b27bc1f1b399e658cc3be36cfee24ce62789f3ac3cdcd26874eb",
    EXEC: "16887ba6c9941adc741d4eae6258bdaaa718c38f9dd0f15767dfbf7c5e17dcb5",
}


def digest(obj):
    return sha(json.dumps(obj, separators=(",", ":"), sort_keys=True).encode())


def reference(folder):
    """Extract the upstream shape deduplication and ordered per-rank priming loop."""
    env = {}
    for key in (BUILD, EXEC):
        file = folder / key
        assert filehash(file) == SOURCES[key]
        tree = ast.parse(file.read_bytes())
        if key == EXEC:
            cls = [
                z
                for z in tree.body
                if isinstance(z, ast.ClassDef) and z.name == "Gates"
            ]
            assert len(cls) == 1
            tree.body = cls[0].body
        name = "prime_shapes" if key == BUILD else "prime"
        tree.body = [
            z for z in tree.body if isinstance(z, ast.FunctionDef) and z.name == name
        ]
        assert len(tree.body) == 1
        exec(compile(tree, str(file), "exec"), env)
    return env["prime_shapes"], env["prime"]


def all_rows(plan, fn=None):
    assert plan["kind"] == "flex"
    rows = plan["records"][10:]
    assert [x["source"]["index"] for x in rows] == list(range(10, 60))
    result = []
    for r in rows:
        assert not r["source"]["warmup"]
        shapes = set()
        arms = {}
        for arm in plan["arms"]:
            original = arm in ("Base", "L2-only", "Megatron_Boost", "Megatron_L2_DVFS")
            path = r["base" if original else "l1"]
            group = []
            for t in path["tasks"]:
                lengths = [r["source"]["lengths"][i] for i in t["slots"]]
                g = tuple(t["gpus"])
                assert (
                    tuple(sorted(set(g))) == g
                    and g
                    and max(g) < plan["world"]
                    and min(g) >= 0
                )
                sp = len(g)
                group.append(dict(seqs=lengths, ranks=g, sp=sp))
                assert all(length % sp == 0 for length in lengths)
                shapes.update((sp, length, g) for length in lengths)
            assert [k for t in group for k in t["ranks"]] == list(range(plan["world"]))
            arms[arm] = dict(groups=group)
        expected = [dict(sp=w, s_full=s, ranks=list(g)) for w, s, g in sorted(shapes)]
        if fn is not None:
            assert fn(arms) == expected
        result.append(dict(prime_shapes=expected))
    return result


def unique(rows):
    return sorted(
        {
            (t["sp"], t["s_full"], tuple(t["ranks"]))
            for r in rows
            for t in r["prime_shapes"]
        }
    )


def binding(plan):
    shapes = unique(all_rows(plan))
    return dict(
        protocol="R72",
        source=SOURCES,
        after=20 if plan.get("scheme") == "megatron" else 50,
        total=len(shapes),
        digest=digest(shapes),
        rank_counts=[sum(r in g for w, s, g in shapes) for r in range(plan["world"])],
    )


def coverage(plan, records):
    spec = binding(plan)
    assert plan["chronology"]["shape_init"] == spec
    assert len(records) == plan["world"]
    full = unique(all_rows(plan))
    assert len(full) == spec["total"]
    for r, x in enumerate(records):
        assert x["rank"] == r
        assert x["n_before"] == x["n_after"] == spec["after"]
        assert x["end_ns"] > x["start_ns"] and x["delta_mj"] >= 0
        expected = [(w, s, g) for w, s, g in full if r in g]
        assert x["layer_visits"] == 2 * len(expected) > 0
        assert [(w, s, tuple(g)) for w, s, g in x["shapes"]] == expected
        assert (
            x["rng_same"]
            and x["versions_same"]
            and x["timer_disabled"]
            and x["zero_grad"]
        )
    return full


def run(plan, engine, rank, clock, board, gather):
    import torch
    import torch.distributed as dist
    from io58 import touch

    prime_shapes, prime = reference(Path(__file__).parent)
    rows = all_rows(plan, prime_shapes)
    n = board.index
    net = engine.net
    assert (
        n == binding(plan)["after"]
        and not board.current
        and not clock.requested
        and not clock.all
    )
    assert not net.timer.enabled and binding(plan) == plan["chronology"]["shape_init"]
    prior = list(net.visits)
    device = engine.dev
    cpu0, cuda0 = torch.random.get_rng_state(), torch.cuda.get_rng_state(device)
    versions = [p._version for p in net.layers.parameters()]
    seen = []

    def reset():
        assert not clock.requested and not clock.all
        dist.barrier()

    def replay(w, length, ranks):
        assert not net.timer.enabled and board.current is None
        net.opt.zero_grad(set_to_none=True)
        net.execute(length, engine.groups[ranks], w, 221000 + length, prime=True)
        net.opt.zero_grad(set_to_none=True)
        seen.append((w, length, ranks))
        if len(seen) % 16 == 0:
            touch()

    gate = SimpleNamespace(
        rank=rank,
        torch=torch,
        reset=reset,
        device=device,
        dist=dist,
        gloo=dist.group.WORLD,
        gather=gather,
    )
    t0 = monotonic_ns()
    e0 = board.nv.nvmlDeviceGetTotalEnergyConsumption(board.handle)
    verified = prime(gate, rows, replay)
    e1 = board.nv.nvmlDeviceGetTotalEnergyConsumption(board.handle)
    t1 = monotonic_ns()
    assert seen == verified[rank]["shapes"] and net.visits[1:] == prior[1:]
    result = gather(
        dict(
            rank=rank,
            n_before=n,
            n_after=board.index,
            shapes=seen,
            layer_visits=net.visits[0] - prior[0],
            delta_mj=e1 - e0,
            start_ns=t0,
            end_ns=t1,
            rng_same=torch.equal(cpu0, torch.random.get_rng_state())
            and torch.equal(cuda0, torch.cuda.get_rng_state(device)),
            versions_same=versions == [p._version for p in net.layers.parameters()],
            timer_disabled=not net.timer.enabled,
            zero_grad=all(p.grad is None for p in net.layers.parameters()),
        )
    )
    coverage(plan, result)
    if device.index == 0:
        write("shape-init.json", result)
    touch()


def audit(plan, paths):
    import gzip

    proof = read(paths[0] / "shape-init.json")
    assert all(read(p / "shape-init.json") == proof for p in paths)
    full = coverage(plan, proof)
    after = binding(plan)["after"]
    for r, rec in enumerate(proof):
        with gzip.open(paths[r // 8] / f"telemetry-{r:02d}.jsonl.gz") as f:
            for _ in range(after - 1):
                next(f)
            prev = json.loads(next(f))
            curr = json.loads(next(f))
        assert (prev["i"], curr["i"]) == (after - 1, after)
        assert prev["post"] <= rec["start_ns"] < rec["end_ns"] <= curr["pre"]
        assert rec["delta_mj"] <= curr["e0"] - prev["e1"]
    return dict(
        unique=len(full),
        calls=sum(len(t["shapes"]) for t in proof),
        longest_ms=max(t["end_ns"] - t["start_ns"] for t in proof) / 1e6,
        total_j=sum(t["delta_mj"] for t in proof) / 1000,
        details=filehash(paths[0] / "shape-init.json"),
    )

"""Independent, symmetric video operator initialization. No feedback history or fitting."""

from hashlib import sha256
from math import prod
import json
from time import monotonic_ns as ns

from register import pure, VIDEO, write, read, filehash
from video_inputs import task, tokens

MODE = "video-operator-init-v1"


def digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def pairs(plan):
    """Use both placements and no prices, decisions, input tensors or timings."""
    assert plan["kind"] == "video" and plan["canonical"] and plan["world"] == 8
    assert (
        plan["model"] in ("wan21_1_3b", "cogvideox_5b")
        and plan["domain"] == "360p"
        and len(plan["records"]) == 60
    )
    union = set()
    for index, record in enumerate(plan["records"][10:], 10):
        assert record["source"]["index"] == index
        for arm in ("base", "l1"):
            tasks = record[arm]["tasks"]
            byname = {t["name"]: t for t in tasks}
            assert len(byname) == len(tasks) == 8
            checked = set()
            for dst in tasks:
                if dst["args"]["task_type"] == "VAE":
                    continue
                assert dst["args"]["task_type"] == "DIT"
                src = byname[dst["args"]["data_source_task"]]
                assert src["args"]["task_type"] == "VAE"
                i = dst["slot"]
                assert i == src["slot"] and i not in checked
                checked.add(i)
                shape = tuple(dst["shape"])
                assert all(x > 0 for x in shape)
                assert (
                    shape == tuple(src["shape"]) == tuple(record["source"]["shapes"][i])
                )
                a, b = tuple(src["gpus"]), tuple(dst["gpus"])
                for team in (a, b):
                    assert team and all(type(r) is int and 0 <= r < 8 for r in team)
                    assert tuple(sorted(set(team))) == team
                    assert pure(plan["model"], len(team), 8) == (len(team), 1)
                union.add((shape, a, b))
            assert checked == set(range(4))
    return sorted(union)


def binding(plan):
    keys = pairs(plan)
    return dict(
        protocol=MODE,
        sha256=digest(keys),
        total=len(keys),
        vae_groups=len({(s, a) for s, a, b in keys}),
        dit_groups=len({(s, b) for s, a, b in keys}),
        ranks=[[sum(r in team[i] for team in keys) for i in [1, 2]] for r in range(8)],
    )


def coverage(plan, proof):
    spec = plan["chronology"]["video_init"]
    assert spec == binding(plan)
    keys = pairs(plan)
    assert [x["rank"] for x in proof] == list(range(8))
    depth = VIDEO[plan["model"]][0]
    for rank, r in enumerate(proof):
        assert r["digest"] == spec["sha256"]
        assert r["meter_count"] == [50, 50] and r["clock_calls"] == 0
        assert r["start_ns"] < r["end_ns"] and r["end_mj"] >= r["start_mj"]
        assert r["before"] == r["after"]
        assert r["vae"] == [i for i, (_, a, b) in enumerate(keys) if rank in a]
        assert r["dit"] == [i for i, (_, a, b) in enumerate(keys) if rank in b]
        assert r["visits"] == [2 * len(r["dit"])] + [0] * (depth - 1)
        assert r["ring_ms"] == 0 and r["bytes"] > 0 and r["pool_unchanged"]
    assert len({x["bytes"] for x in proof}) == 1
    return keys


def signature(net):
    import torch

    params = list(net.vae.parameters()) + list(net.mod.parameters()) + [net.projection]
    params += list(net.vae.buffers()) + list(net.mod.buffers())
    assert all(p.grad is None for p in params if p.is_leaf)
    return dict(
        versions=digest([(list(p.shape), p._version) for p in params]),
        cpu=sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
        cuda=sha256(torch.cuda.get_rng_state(net.dev).numpy().tobytes()).hexdigest(),
    )


def layer(net, work, latents, seed):
    import torch
    import torch.distributed as dist

    ranks = work["gpus"]
    sc = net.context(ranks, net.heads, net.rank)
    if sc["u"] == 1:
        sc["u_pg"] = net.groups[tuple(ranks)]
    assert (
        sc["r_pg"] is None
        and sc["r"] == 1
        and sc["u"] == dist.get_world_size(sc["u_pg"]) == len(ranks)
    )
    local = net.ref.latent_tokens(latents, work, net.rank, net.projection)
    assert local.size(1) == (tokens(work["shape"]) + len(ranks) - 1) // len(ranks)
    assert net.model in ("wan21_1_3b", "cogvideox_5b")
    with torch.cuda.device(net.dev):
        torch.cuda.manual_seed(seed)
        net.ref._dit(net.model, [net.mod[0]], local, sc, net.offload)
    assert local.grad is not None and local.grad.shape == local.shape
    assert local.dtype == local.grad.dtype == torch.bfloat16
    net.mod.zero_grad(set_to_none=True)


def run(plan, engine, rank, clock, board, gather):
    """Keep the real broker and its warmup cache untouched during this diagnostic."""
    import torch
    import torch.distributed as dist
    from io58 import touch
    from clock_segments import latest

    net = engine.net
    assert latest(plan) and plan["world"] == 8 and dist.get_backend() == "gloo"
    spec = binding(plan)
    assert spec == plan["chronology"]["video_init"]
    keys = pairs(plan)

    def quiet():
        assert board.index == 50 and board.current is None
        assert (
            not clock.requested
            and not clock.all
            and not clock.records
            and not clock.errors
        )
        assert clock.active is clock.pending is None

    touch()
    quiet()
    pool = engine.runtime.pool
    state = pool.stats()
    assert not state["in_use"]
    net.clear()
    prev = list(net.visits)
    v = []
    d = []
    count = 0
    torch.cuda.synchronize(net.dev)
    dist.barrier()
    quiet()
    t0 = ns()
    e0 = board.nv.nvmlDeviceGetTotalEnergyConsumption(board.handle)

    def health():
        return dict(
            temperature_c=board.nv.nvmlDeviceGetTemperature(
                board.handle, board.nv.NVML_TEMPERATURE_GPU
            ),
            allocated=torch.cuda.memory_allocated(net.dev),
            reserved=torch.cuda.memory_reserved(net.dev),
        )

    h0 = health()
    sample0 = board.sample()
    before = signature(net)
    with torch.random.fork_rng(devices=[net.dev.index]):
        for i, (shape, a, b) in enumerate(keys):
            av = task(shape, 0, a, "VAE")
            outshape = net.ref.encoder_shape(av)
            count += 2 * prod(outshape)
            # CPU distribution is only for isolated operator priming. All measured
            # graph edges still go through the sealed asynchronous R102 broker.
            if rank in a:
                latent = net.reconstruct(av, net.encode(av, 700000 + i))
                assert (
                    tuple(latent.shape) == outshape and latent.dtype == torch.bfloat16
                )
                v.append(i)
                if rank == a[0]:
                    raw = latent.contiguous().view(torch.uint8).cpu()
                del latent
            if rank != a[0]:
                raw = torch.empty(outshape, dtype=torch.bfloat16).view(torch.uint8)
            dist.broadcast(raw, src=a[0])
            if rank in b:
                layer(
                    net,
                    task(shape, 0, b, "DIT"),
                    raw.view(torch.bfloat16).to(net.dev),
                    710000 + i,
                )
                d.append(i)
            del raw
            if i % 4 == 0:
                touch()
            quiet()
    torch.cuda.synchronize(net.dev)
    dist.barrier()
    after = signature(net)
    assert after == before
    quiet()
    sample1 = board.sample()
    h1 = health()
    e1 = board.nv.nvmlDeviceGetTotalEnergyConsumption(board.handle)
    t1 = ns()
    proof = gather(
        dict(
            rank=rank,
            digest=spec["sha256"],
            vae=v,
            dit=d,
            meter_count=[50, board.index],
            clock_calls=len(clock.records),
            visits=[j - i for i, j in zip(prev, net.visits, strict=True)],
            ring_ms=net.comm.ring_ms,
            start_ns=t0,
            end_ns=t1,
            start_mj=e0,
            end_mj=e1,
            before=before,
            after=after,
            bytes=count,
            pool_unchanged=pool.stats() == state,
            samples=[sample0, sample1],
            health=[h0, h1],
        )
    )
    coverage(plan, proof)
    if rank == 0:
        write("video-init.json", proof)
    net.clear()
    quiet()
    touch()


def audit(plan, paths):
    import gzip

    from handoff_audit import encoded_bytes

    assert len(paths) == 1
    file = paths[0] / "video-init.json"
    proof = read(file)
    keys = coverage(plan, proof)
    expected = sum(encoded_bytes(task(shape, 0, a, "VAE")) for shape, a, _ in keys)
    for r, rec in enumerate(proof):
        assert rec["bytes"] == expected
        assert set(rec["before"]) == {"cpu", "cuda", "versions"} and all(
            len(d) == 64 for d in rec["before"].values()
        )
        with gzip.open(paths[0] / f"telemetry-{r:02d}.jsonl.gz") as stream:
            for _ in range(49):
                next(stream)
            pre = json.loads(next(stream))
            post = json.loads(next(stream))
        assert (pre["i"], post["i"]) == (49, 50)
        assert all(
            type(item[k]) is int
            for item, keys0 in (
                (rec, ["start_ns", "end_ns", "start_mj", "end_mj"]),
                (pre, ["post", "e1"]),
                (post, ["pre", "e0"]),
            )
            for k in keys0
        )
        assert pre["post"] <= rec["start_ns"] < rec["end_ns"] <= post["pre"]
        assert pre["e1"] <= rec["start_mj"] <= rec["end_mj"] <= post["e0"]
        assert len(rec["health"]) == 2 and all(
            0 < v["temperature_c"] < 110 and v["reserved"] >= v["allocated"] >= 0
            for v in rec["health"]
        )
        assert (
            rec["start_ns"]
            <= rec["samples"][0][0]
            < rec["samples"][1][0]
            <= rec["end_ns"]
        )
    return dict(
        unique=len(keys),
        payload_bytes=expected,
        vae=sum(len(t["vae"]) for t in proof),
        dit=sum(len(t["dit"]) for t in proof),
        dur_ms=max(t["end_ns"] - t["start_ns"] for t in proof) / 1e6,
        total_j=sum(t["end_mj"] - t["start_mj"] for t in proof) / 1000,
        details=filehash(file),
    )

"""Paired transport controls outside application, calibration and validation rows."""

from time import monotonic_ns as ns
from math import ceil
import torch
import torch.distributed as dist

from fabric import counters
from io58 import touch, telemetry
from register import filehash, VIDEO, write
from video_inputs import task, tokens
from unified221.gradient import HostGrads
from unified221.pair_contract import groups, validate, SHAPE, MODEL


def adapters(plan, rank, device, gather, group):
    from video_link import install
    from video58 import upstream
    from matched import build_device

    places = groups()
    # Exercise the very same measured channel, including its bitwise admission.
    for gang in ([2, 3], [8, 9], [10]):
        if gang not in places:
            places.append(gang)
    handles = {tuple(g): group(tuple(g)) for g in places}
    tasks = [task(SHAPE, i, g, "DIT") for i, g in enumerate(places)]
    path = dict(tasks=tasks)
    frame = dict(
        kind="video",
        world=16,
        chronology=dict(video_link=dict(channels=plan["channels"])),
        records=[dict(base=path, l1=path)],
    )
    install(frame, handles, rank, device, gather, group)
    vae, layers, ctx = build_device(MODEL, device, handles, count=True)
    assert len(layers) == VIDEO[MODEL][0]
    layer = layers[:1]
    del layers
    assert len(layer) == 1
    torch.cuda.empty_cache()
    grad = HostGrads(layer)
    api = upstream()
    projection = (
        torch.randn(
            (3072, 48),
            generator=torch.Generator(device=device).manual_seed(2027),
            device=device,
            dtype=torch.bfloat16,
        )
        / 48**0.5
    )
    return handles, vae, ctx, layer, grad, api, projection


def step(model, rank, g, inputs):
    handles, _, ctx, layer, grad, api, _ = model
    p = handles[tuple(g)]
    width = len(g)
    sc = ctx["_sp_ctx"](g, VIDEO[MODEL][1], rank)
    assert sc["u"] == width and sc["r"] == 1 and sc["r_pg"] is None
    if width == 1:
        sc["u_pg"] = p
    assert sc["u_pg"] is p and dist.get_world_size(p) == width
    layer.zero_grad(set_to_none=True)
    grad.start()
    traffic = ctx["traffic"]
    base = traffic.snapshot()
    before = counters(p)
    comm = ctx["_CommStats"]
    comm.reset()
    start, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    # Mark the original forward only. Recomputation belongs to backward.
    mark = []

    def split(*args):
        if not mark:
            mid.record()
        mark.append(1)

    boundary = layer[0].register_forward_hook(split)
    try:
        start.record()
        api._dit(MODEL, layer, inputs, sc, False)
        grad_info = grad.flush()
        end.record()
        end.synchronize()
    finally:
        boundary.remove()
    assert mark and inputs.grad is not None
    assert (
        comm.ring_ms == 0 and grad_info["micro"] == 1 and grad_info["added_bytes"] == 0
    )
    z = traffic.delta(base, width, 1)
    wire = counters(p)
    if wire is not None:
        wire = {k: wire[k] - before[k] for k in wire}
    return dict(
        fwd_ms=start.elapsed_time(mid),
        bwd_ms=mid.elapsed_time(end),
        a2a_ms=comm.a2a_ms,
        ring_ms=comm.ring_ms,
        wire=wire,
        **z,
        **grad_info,
    )


def layer_trial(item, model, rank, device, board):
    g = item["gang"]
    active = rank in g
    size = ceil(tokens(SHAPE) / len(g))
    if active:
        x = (
            torch.randn(
                (1, size, 3072),
                device=device,
                dtype=torch.bfloat16,
                generator=torch.Generator(device=device).manual_seed(
                    921 + g.index(rank)
                ),
            )
            * 0.02
        )
        warm = x.detach().requires_grad_(True)
        step(model, rank, g, warm)
        assert (
            bool(torch.isfinite(warm.grad).all()) and warm.grad.abs().max().item() > 0
        )
    torch.cuda.synchronize()
    dist.barrier()
    readings = []
    board.start()
    if active:
        for _ in range(item["repeats"]):
            cur = x.detach().requires_grad_(True)
            readings.append(step(model, rank, g, cur))
        rec = board.stop()
        dist.barrier()
    else:
        dist.barrier()
        rec = board.stop()
    return dict(rec, readings=readings)


def grouped_dp(item, pipe, rank, device, board):
    """Keep set-up and elementwise checks outside each eight-call meter."""
    from mesh58 import exchange_gradients
    from unified221.pair_contract import CALLS

    assert item["mib"] == 64 and item["calls_per_window"] == CALLS
    assert item["repeats"] == 3
    leaders = list(range(pipe.base, pipe.base + 8))
    params = []
    for _ in range(CALLS):
        data = torch.empty(item["mib"] * 2**19, dtype=torch.bfloat16, device=device)
        q = torch.nn.Parameter(data)
        q.grad = torch.empty_like(q)
        params.append(q)
    results = []
    for j in range(item["repeats"] + 1):
        # Retain one unmetered admission call. Each measured call has a unique
        # exact BF16 result, so reusing a stale gradient cannot pass.
        work = params if j else params[:1]
        offset = 1 + (j - 1) * CALLS if j else 0
        for k, tensor in enumerate(work):
            tensor.grad.fill_(rank + offset + k)
        torch.cuda.synchronize()
        dist.barrier()
        calls = []
        if j:
            board.start()
        for tensor in work:
            a = ns()
            dist.all_reduce(tensor.grad, group=pipe.local)
            torch.cuda.synchronize()
            mid = ns()
            q = exchange_gradients(pipe, [tensor], leaders)
            torch.cuda.synchronize()
            end = ns()
            calls.append(dict(start=a, local_end=mid, end=end, **q))
        if j:
            meter = board.stop()
        for k, (tensor, call) in enumerate(zip(work, calls, strict=True)):
            want = sum(range(16)) + 16 * (offset + k)
            assert bool(tensor.grad.eq(want).all())
            call.update(verified_sum=want, elements=tensor.numel())
        if j:
            results.append(
                dict(
                    meter,
                    calls=calls,
                    local_ns=sum(x["local_end"] - x["start"] for x in calls),
                    tcp_ns=sum(x["end"] - x["local_end"] for x in calls),
                )
            )
        touch()
    return results


def dp_trial(item, pipe, rank, device, board):
    if "calls_per_window" in item:
        return grouped_dp(item, pipe, rank, device, board)

    from mesh58 import exchange_gradients

    leaders = list(range(pipe.base, pipe.base + 8))
    numel = item["mib"] * 2**19
    tensor = torch.nn.Parameter(torch.empty(numel, dtype=torch.bfloat16, device=device))
    tensor.grad = torch.empty_like(tensor)
    results = []
    for j in range(item["repeats"] + 1):
        tensor.grad.fill_(rank + j)
        torch.cuda.synchronize()
        dist.barrier()
        if j:
            board.start()
        a = ns()
        dist.all_reduce(tensor.grad, group=pipe.local)
        torch.cuda.synchronize()
        mid = ns()
        q = exchange_gradients(pipe, [tensor], leaders)
        torch.cuda.synchronize()
        stop = ns()
        if j:
            meter = board.stop()
            results.append(dict(meter, local_ns=mid - a, tcp_ns=stop - mid, **q))
        assert bool(tensor.grad.eq(sum(range(16)) + 16 * j).all())
        touch()
    return results


def latent_trial(item, model, plan, rank, device, board, gather):
    from handoff58 import pools, runtime

    handles, vae, _, _, _, api, projection = model
    before = pools()
    transport = runtime(device, handles, plan["transport"])
    tasks = []
    for i, (src, dst) in enumerate([([0], [8, 9]), ([10], [2, 3])]):
        tasks.extend(
            [task(item["shape"], i, src, "VAE"), task(item["shape"], i, dst, "DIT")]
        )
    mine = [t for t in tasks if rank in t["gpus"]]
    assert len(mine) <= 1
    result = []
    try:
        for i in range(item["repeats"] + 2):
            touch()
            transport.begin_iteration(tasks)
            transport.schedule_prefetch(mine)
            if mine and mine[0]["args"]["task_type"] == "VAE":
                b, f, h, w = api._layout(mine[0])
                with torch.no_grad():
                    z = vae(
                        torch.randn(
                            (b, 12, f, h // 8, w // 8),
                            device=device,
                            dtype=torch.bfloat16,
                        )
                        * 0.02
                    )
                assert tuple(z.shape) == api.encoder_shape(mine[0])
            torch.cuda.synchronize()
            dist.barrier()
            if i >= 2:
                board.start()
            role = None
            latency = 0
            latent = None
            if mine:
                t = mine[0]
                role = t["args"]["task_type"]
                a = ns()
                if role == "VAE":
                    transport.publish_task(t["name"], dict(latents=z))
                    latent = z
                else:
                    latent = transport.get_dependency_data(
                        t["args"]["data_source_task"], t
                    )["latents"]
                    assert latent.dtype == torch.bfloat16
                torch.cuda.synchronize()
                latency = ns() - a
            stats = transport.end_iteration()
            torch.cuda.synchronize()
            dist.barrier()
            if i >= 2:
                meter = board.stop()
            # Verify exact latent bytes at both distributed consumers. A real
            # downstream DiT F/B is outside the transfer-only meter.
            digest = None
            block = None
            if mine:
                import hashlib

                assert bool(torch.isfinite(latent).all())
                digest = hashlib.sha256(
                    latent.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                ).hexdigest()
                if role == "DIT":
                    features = api.latent_tokens(latent, t, rank, projection)
                    block = step(model, rank, t["gpus"], features)
                    assert bool(torch.isfinite(features.grad).all())
            dist.barrier()
            assert stats["pool_stats"]["in_use"] == 0
            if i >= 2:
                result.append(
                    dict(
                        meter,
                        role=role,
                        latency_ns=latency,
                        sha256=digest,
                        stats=stats,
                        consumer=block,
                        blocks=len(set(pools()) - set(before)),
                    )
                )
        # Outside all meters, finish every directory snapshot before any owner unlinks.
        dist.barrier()
    finally:
        transport.close()
    dist.barrier()
    after = gather(sorted(set(pools()) - set(before)))
    assert not any(after)
    if not rank:
        write("shm-after.json", after)
    return result


def barrier_trial(item, rank, device, board, clock):
    from run import loaded

    target = item["target"] if rank else 0
    clock.submit(target, "barrier-control")
    writes = clock.drain()
    observed = loaded(board.handle, device)
    assert target in observed if target else max(observed) > 1500
    dist.barrier()
    board.start()
    if rank == 0:
        end = ns() + item["ns"]
        while ns() < end:
            loaded(board.handle, device)
    dist.barrier()
    rec = board.stop()
    clock.submit(0, "barrier-restore")
    resets = clock.drain()
    return dict(rec, target=target, loaded=observed, commands=writes + resets)


def probe(plan, rank, device, gather, group, board, clock, log):
    from mesh58 import Mesh, create

    validate(plan)
    assert filehash("identity.json") == plan["identity"]
    assert dist.get_backend() == "gloo" and dist.get_world_size() == 16
    assert not clock.requested and board.index == 0
    model = adapters(plan, rank, device, gather, group)
    local, channels = create(rank, group, 4)
    pipe = Mesh(rank, local, channels)
    rows = []
    for j, item in enumerate(plan["rows"]):
        touch()
        torch.cuda.reset_peak_memory_stats()
        op = item["op"]
        if op == "layer":
            lanes = [layer_trial(item, model, rank, device, board)]
        elif op == "allreduce":
            lanes = dp_trial(item, pipe, rank, device, board)
        elif op == "handoff":
            lanes = latent_trial(item, model, plan, rank, device, board, gather)
        else:
            assert op == "barrier"
            lanes = [barrier_trial(item, rank, device, board, clock)]
        records = gather(
            dict(rank=rank, lanes=lanes, peak=torch.cuda.max_memory_allocated())
        )
        event = summarize(item, records, j)
        log(event)
        rows.append(dict(trial=item, event=event, records=records))
    return rows


def summarize(item, records, j):
    assert [x["rank"] for x in records] == list(range(16))
    flat = [lane for x in records for lane in x["lanes"]]
    q = max([v["queue_ns"] for x in flat for v in x.get("commands", [])] + [0])
    return dict(
        cell="operator-control",
        arm=item["op"],
        iter=j + 1,
        T_iter_ms=sum(
            max(x["ns"] for x in batch)
            for batch in zip(*(r["lanes"] for r in records), strict=True)
        )
        / 1e6,
        E_iter_j=sum(r["mj"] for r in flat) / 1e3,
        cw_wait_ms=q / 1e6,
        anomaly_flag=q > 5000000,
        peak_gib=max(p["peak"] for p in records) / 2**30,
        **telemetry(flat),
    )

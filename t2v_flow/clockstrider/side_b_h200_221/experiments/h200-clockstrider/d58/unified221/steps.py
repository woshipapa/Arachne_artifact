"""Symmetric D46/R102 and full-gradient R72 bodies for both comparisons."""

from time import monotonic_ns as ns
import torch
import torch.distributed as dist
from unified221 import edge
from fabric import counters
from handoff58 import pools
from io58 import touch


def video(engine, source, tasks, program, clock, epoch):
    net, r = engine.net, engine.runtime
    phases = []
    events = []
    net.clear()
    assert engine.mine == program.local
    upcoming = [tasks[i] for i in engine.mine]
    r.schedule_prefetch(upcoming)
    for pos, i in enumerate(engine.mine):
        t = tasks[i]
        assert upcoming.pop(0) == t
        r.schedule_prefetch(upcoming)
        op = t["args"]["task_type"]
        start = ns()
        fence = "fence-" + str(i)
        remote_input = op == "DIT" and any(
            tasks[j]["name"] == t["args"]["data_source_task"] and j not in engine.mine
            for j in t["parents"]
        )
        if engine.edges.rx.get(i) or remote_input:
            program.park(clock, fence, epoch, before=i)
        engine.edges.wait(i)
        seed = 202700 + source["index"] * 16 + t["slot"]
        visits = sum(net.visits)
        temporal = net.temporal
        if op == "DIT":
            parent = t["args"]["data_source_task"]
            latent = r.get_dependency_data(parent, t)["latents"]
            assert tuple(latent.shape) == net.ref.encoder_shape(r.tasks[parent])
            assert bool(torch.isfinite(latent).all())
        clock.arrive(fence)
        pg = net.groups[tuple(t["gpus"])]
        before = counters(pg) if op == "DIT" else None
        body = ns()
        target = program.targets[i]
        j = engine.mine[pos + 1] if pos + 1 < len(engine.mine) else None
        boundary = None
        if op == "DIT" and j is None and edge.enabled(net.plan):
            boundary = edge.Boundary(
                program, clock, i, torch.cuda.Event(enable_timing=False)
            )
        fresh = clock.submit(target, str(i))
        if op == "VAE":
            shard = net.encode(t, seed)
        else:
            length = net.dit(t, latent, seed, boundary=boundary)
            del latent
        torch.cuda.current_stream(engine.dev).synchronize()
        z = ns()
        if boundary is None:
            program.after(clock, i, j)
        else:
            release_marker = boundary.finish()
        if op == "VAE":
            latent = net.reconstruct(t, shard)
            torch.cuda.current_stream(engine.dev).synchronize()
            r.publish_task(t["name"], dict(latents=latent))
            size = latent.numel() * latent.element_size()
            del latent, shard
        wire = None
        if before is not None:
            after = counters(pg)
            wire = {k: after[k] - v for k, v in before.items()}
        engine.edges.release(i)
        grad = net.micro_log[-1] if op == "DIT" else None
        phases.append(
            dict(
                i=i,
                start=body,
                begin=start,
                end=z,
                release=ns(),
                target=target,
                submitted=bool(fresh),
                bridge_action=program.actions.get(i),
                depth_visits=sum(net.visits) - visits,
                wire=wire,
                temporal=net.temporal - temporal,
                latent_bytes=size if op == "VAE" else None,
                local_tokens=length if op == "DIT" else None,
                gradient=grad,
                a2a_ms=grad["a2a_ms"] if grad else 0.0,
            )
        )
        if boundary is not None:
            phases[-1]["release_edge"] = release_marker
        events.extend([("handoff", body), ("active", z)])
        touch()
    engine.edges.drain()
    net.mod.zero_grad(set_to_none=True)
    metrics = r.end_iteration()
    metrics["psm_count"] = len(set(pools()) - engine.before)
    events.append(("handoff", ns()))
    assert net.comm.ring_ms == 0
    program.park(clock, "tail", epoch)
    return dict(
        phases=phases,
        events=events,
        transport=metrics,
        a2a_ms=net.comm.a2a_ms,
        ring_ms=net.comm.ring_ms,
    )


def flex(engine, source, tasks, program, clock, epoch):
    i, net = engine.i, engine.net
    assert program.local == [i]
    task = tasks[i]
    start = ns()
    target = program.targets[i]
    fresh = clock.submit(target, str(i))
    net.timer.enabled = True
    net.timer.mark("active_ms")
    net.opt.zero_grad(set_to_none=True)
    before = sum(net.visits)
    losses = []
    lengths = []
    for slot in task["slots"]:
        n = source["lengths"][slot]
        losses.append(
            net.execute(n, engine.pg, engine.w, 202700 + source["index"] * 32 + slot)
        )
        lengths.append(n)
    total = torch.stack(losses).sum()
    torch.cuda.current_stream(engine.dev).synchronize()
    ready = ns()
    program.after(clock, i, None)
    program.park(clock, "dp", epoch, flex=True)
    dist.barrier()
    release = ns()
    clock.arrive("dp")
    before_marks = len(net.timer.markers)
    link = engine.reduce()
    buckets = net.timer.markers[before_marks:].count("dp_ar_wait_ms")
    leader = engine.rank in engine.leaders
    expected = net.nbucket if leader and len(engine.leaders) > 1 else 0
    assert buckets == expected + int(engine.mesh is not None)
    net.opt.step()
    net.timer.mark("done")
    torch.cuda.current_stream(engine.dev).synchronize()
    end = ns()
    visits = sum(net.visits) - before
    assert visits == net.depth * 2 * len(lengths)
    a2a = net.timer.markers.count("a2a_wait_ms")
    assert a2a == int(engine.w > 1) * 9 * net.depth * len(lengths)
    engine.loss = total
    phases = [
        dict(
            i=i,
            start=start,
            end=ready,
            depth_visits=visits,
            slots=task["slots"],
            lengths=lengths,
            target=target,
            submitted=bool(fresh),
            sp=engine.w,
            dp_leader=leader,
        )
    ]
    return dict(
        phases=phases,
        intersite=link,
        dp_buckets=expected,
        a2a_calls=a2a,
        events=[
            ("handoff", start),
            ("active", ready),
            ("sync", release),
            ("active", end),
        ],
        dp_bytes=2 * net.nparam if leader and (expected or engine.world == 16) else 0,
    )

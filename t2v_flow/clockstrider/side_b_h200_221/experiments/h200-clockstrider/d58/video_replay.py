"""Execute the original GA dependency order and R102 latent handoff on every arm."""

from collections import defaultdict
from time import monotonic_ns as ns
import torch
import torch.distributed as dist
from handoff58 import runtime, pools
from video58 import Video, admit
from io58 import touch
from fabric import counters
import clock_segments


def fence_routes(tasks):
    """Compile all non-data edges in the existing topological order.

    Keep the old rank-reuse rule for intersecting groups. VAE colocation can
    separate both ends of an explicit control dependency. Then no rank can
    stand in for the whole parent, so every predecessor sends a completion
    byte to every successor. A sender releases only after its own task and
    publication. R102 remains responsible for all latent data dependencies.
    """
    messages = []
    for i, task in enumerate(tasks):
        dst = set(task["gpus"])
        assert dst and len(dst) == len(task["gpus"])
        assert len(set(task["parents"])) == len(task["parents"])
        for p in task["parents"]:
            assert 0 <= p < i
            parent = tasks[p]
            if parent["name"] == task["args"].get("data_source_task"):
                continue
            src = set(parent["gpus"])
            shared = src & dst
            senders = (min(shared),) if shared else sorted(src)
            tag = 4000 + i * 32 + p
            for receiver in dst - src:
                for sender in senders:
                    messages.append((p, i, sender, receiver, tag))
    return messages


class Edges:
    """Post receives before execution and retire sends at the existing drain."""

    def __init__(self, tasks, rank):
        self.rx = defaultdict(list)
        self.dest = defaultdict(list)
        self.tx = []
        self.one = torch.ones(1, dtype=torch.uint8, device="cpu")
        for p, i, sender, receiver, tag in fence_routes(tasks):
            if rank == receiver:
                buf = torch.empty_like(self.one)
                self.rx[i].append((buf, dist.irecv(buf, src=sender, tag=tag)))
            if rank == sender:
                self.dest[p].append((receiver, tag))

    def wait(self, i):
        for v, req in self.rx[i]:
            req.wait()
            assert v.item() == 1

    def release(self, i):
        for dst, tag in self.dest[i]:
            self.tx.append(dist.isend(self.one, dst=dst, tag=tag))

    def drain(self):
        for v in self.tx:
            v.wait()


class Arachne:
    def __init__(self, plan, rank, device, groups, gather):
        self.by_target = clock_segments.enabled(plan)
        self.per_rank = clock_segments.latest(plan)
        self.net = Video(plan, rank, device, groups)
        self.rank = rank
        self.dev = device
        admit(self.net, plan["largest"], gather, rank)
        self.before = set(pools())
        self.runtime = runtime(device, groups, plan["parameters"]["transport"])
        try:
            self.prime_pool(plan, gather)
            self.terminal = None
            if "terminal" in plan.get("chronology", {}):
                from terminal.dispatch import create, VERSION

                assert (
                    self.per_rank and plan["chronology"]["terminal"]["mode"] == VERSION
                )
                self.terminal = create(self.net)
        except BaseException:
            self.runtime.close()
            raise

    def prime_pool(self, plan, gather):
        # Exact per-rank upper bound over the immutable five-arm routing union.
        # A DP4 VAE has one consumer, with at most one unpublished, stored or
        # prefetched payload at any one rank on that route.
        import math
        from register import write
        from arachne_runtime_broker_r102 import _routing

        count = size = 0
        for row in plan["records"]:
            for path in ("base", "l1"):
                ts = row[path]["tasks"]
                producers, brokers, edges, _ = _routing(ts, self.runtime.hosts, True)
                byname = {t["name"]: t for t in ts}
                need = 0
                for e in edges.values():
                    if e.overlap:
                        continue
                    if self.rank in {producers[e.source], brokers[e.source], e.leader}:
                        shape = self.net.ref.encoder_shape(byname[e.source])
                        size = max(size, 2 * math.prod(shape))
                        need += 1
                count = max(count, need)
        pool = self.runtime.pool
        blocks = [pool.alloc(size) for _ in range(count)]
        assert all(pool.get_shm_descriptor(b) is not None for b in blocks)
        for block in blocks:
            pool.release(block)
        stats = pool.stats()
        assert (
            stats["registered"] == stats["allocations"] == count
            and stats["fallbacks"] == 0
        )
        self.pool_capacity = count
        rows = gather(dict(rank=self.rank, capacity=count, max_bytes=size, stats=stats))
        if self.rank == 0:
            write("pool-admission.json", rows)

    def prepare(self, tasks):
        self.mine = [i for i, t in enumerate(tasks) if self.rank in t["gpus"]]
        self.runtime.begin_iteration(tasks)
        self.edges = Edges(tasks, self.rank)
        self.net.comm.reset()

    def step(self, source, tasks, targets, clock):
        net, r = self.net, self.runtime
        phases, events = [], []
        net.mod.zero_grad(set_to_none=True)
        upcoming = [tasks[i] for i in self.mine]
        r.schedule_prefetch(upcoming)
        if self.per_rank:
            links = clock_segments.local_links(tasks, targets, self.rank)
        else:
            links = (
                clock_segments.continuations(tasks, targets) if self.by_target else {}
            )
        chain = set(links.values())
        for i in self.mine:
            t = tasks[i]
            assert upcoming.pop(0) == t
            r.schedule_prefetch(upcoming)
            start = ns()
            self.edges.wait(i)
            op = t["args"]["task_type"]
            seed = 202700 + source["index"] * 16 + t["slot"]
            visits = sum(net.visits)
            temporal = net.temporal
            clock.submit(targets[i], str(i))
            if op == "DIT":
                parent = t["args"]["data_source_task"]
                latent = r.get_dependency_data(parent, t)["latents"]
                assert tuple(latent.shape) == net.ref.encoder_shape(r.tasks[parent])
                # Geometry and finite output checks apply to all five arms.
                assert bool(torch.isfinite(latent).all())
            pg = net.groups[tuple(t["gpus"])]
            before = counters(pg) if op == "DIT" else None
            body = ns()
            if op == "VAE":
                shard = net.encode(t, seed)
            else:
                if self.terminal is not None and not upcoming:
                    self.terminal.begin(clock, targets[i])
                length = net.dit(t, latent, seed)
                del latent
            torch.cuda.current_stream(self.dev).synchronize()
            z = ns()
            terminal = None
            if self.terminal is not None and op == "DIT" and not upcoming:
                assert i not in chain
                terminal = self.terminal.finish()
            elif i not in chain:
                clock.submit(0, "release")
            if op == "VAE":
                latent = net.reconstruct(t, shard)
                torch.cuda.current_stream(self.dev).synchronize()
                r.publish_task(t["name"], dict(latents=latent))
                size = latent.numel() * latent.element_size()
                del latent, shard
            wire = None
            if before is not None:
                after = counters(pg)
                wire = {k: after[k] - v for k, v in before.items()}
            self.edges.release(i)
            phases.append(
                dict(
                    i=i,
                    start=body,
                    begin=start,
                    end=z,
                    release=ns(),
                    target=targets[i],
                    depth_visits=sum(net.visits) - visits,
                    wire=wire,
                    temporal=net.temporal - temporal,
                    latent_bytes=size if op == "VAE" else None,
                    local_tokens=length if op == "DIT" else None,
                )
            )
            if terminal is not None:
                phases[-1]["terminal"] = terminal
            if self.by_target:
                phases[-1]["held_from"] = links.get(i)
            events.extend([("handoff", body), ("active", z)])
            touch()
        self.edges.drain()
        net.mod.zero_grad(set_to_none=True)
        metrics = r.end_iteration()
        metrics["psm_count"] = len(set(pools()) - self.before)
        events.append(("handoff", ns()))
        assert net.comm.ring_ms == 0
        return dict(
            phases=phases,
            events=events,
            transport=metrics,
            a2a_ms=net.comm.a2a_ms,
            ring_ms=net.comm.ring_ms,
        )

    def finish(self, raw):
        stats = raw["transport"]["pool_stats"]
        assert stats["in_use"] == 0 and stats["fallbacks"] == stats["evictions"] == 0
        assert stats["allocations"] == stats["registered"] == self.pool_capacity

    def close(self):
        try:
            if self.terminal is not None:
                self.terminal.close()
        finally:
            self.runtime.close()

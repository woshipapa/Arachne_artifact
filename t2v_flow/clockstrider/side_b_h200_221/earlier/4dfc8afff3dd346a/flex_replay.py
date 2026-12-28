"""PyTorch R72 full-depth decoder replay. D49 readiness and release cuts in ns."""

from time import monotonic_ns as ns
import torch
import torch.distributed as dist
from flex58 import Decoder
from fabric import cyclic, cross
from io58 import touch
from register import LANG, write
import flexsp_real_common_v2 as v2


def groups_for(tasks, world):
    members = [tuple(t["gpus"]) for t in tasks]
    assert all(not cross(g) for g in members)
    assert [i for g in members for i in g] == list(range(world))
    leaders = [
        tuple(g[0] for g in members if g[0] // 8 == site) for site in range(world // 8)
    ]
    assert all(v and v[0] == 8 * i for i, v in enumerate(leaders))
    return members + leaders + ([(0, 8)] if world == 16 else [])


def phase(task):
    return tuple(task["gpus"])


class Flex:
    def __init__(self, plan, rank, device, groups, gather):
        self.world = plan["world"]
        self.rank, self.dev, self.groups = rank, device, groups
        assert (
            plan["geometry"] == list(LANG[plan["model"]]) and plan["acts"] == "resident"
        )
        self.net = Decoder(plan["model"], device)
        self.widths = set()
        for item in plan["records"]:
            for role in ["base", "l1"]:
                tasks = item[role]["tasks"]
                groups_for(tasks, self.world)
                self.widths.update(len(t["gpus"]) for t in tasks)
        self.prime(plan, gather)

    def prime(self, plan, gather):
        # Inclusive probes use one full-depth longest document per rank at SP1.
        net = self.net
        s = max(s for r in plan["records"] for s in r["source"]["lengths"])
        torch.cuda.reset_peak_memory_stats()
        net.opt.zero_grad(set_to_none=True)
        try:
            loss = net.execute(s, None, 1, 171)
            net.opt.step()
            torch.cuda.synchronize()
            err = None
            assert bool(torch.isfinite(loss))
        except torch.cuda.OutOfMemoryError as exc:
            err = str(exc)
        info = gather(
            dict(
                peak=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
                error=err,
            )
        )
        if self.rank == 0:
            write("max-shape.json", dict(records=info, sp=1, length=s))
        assert not any(v["error"] for v in info), info
        net.opt.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        touch()

    def prepare(self, tasks):
        hits = [i for i, t in enumerate(tasks) if self.rank in t["gpus"]]
        assert len(hits) == 1
        self.i = hits[0]
        t = tasks[self.i]
        ranks = phase(t)
        self.pg = self.groups.get(ranks)
        self.w = len(ranks)
        self.leaders = tuple(
            v["gpus"][0] for v in tasks if v["gpus"][0] // 8 == self.rank // 8
        )
        self.dp = self.groups.get(self.leaders) if self.rank in self.leaders else None
        self.net.timer.prepare(
            16 + len(t["slots"]) * (22 * self.net.depth + 4) + self.net.nbucket * 4
        )
        assert not self.net.timer.enabled

    @torch.no_grad()
    def reduce(self):
        net = self.net
        if self.rank not in self.leaders:
            return
        assert all(p.grad is not None for p in net.layers.parameters())
        v2.sync_dp_grad_payload(net.layers, self.dp, net.timer)
        if self.world == 16:
            # Cross-site exchange after a node SUM, then distribute the global
            # SUM. Each direction carries exactly one BF16 model payload.
            leader = self.leaders[0]
            for p in net.layers.parameters():
                net.timer.mark("dp_ar_wait_ms")
                grad = p.grad
                if self.rank == leader:
                    peer = 8 - leader
                    assert grad.is_contiguous() and grad.dtype == torch.bfloat16
                    grad.add_(cyclic(grad, peer, peer, self.groups[0, 8]))
                if self.dp is not None:
                    dist.broadcast(grad, leader, group=self.dp)
                net.timer.mark("active_ms")

    def step(self, source, tasks, targets, clock):
        i, net = self.i, self.net
        t = tasks[i]
        t0 = ns()
        clock.submit(targets[i], str(i))
        net.timer.enabled = True
        net.timer.mark("active_ms")
        net.opt.zero_grad(set_to_none=True)
        before = sum(net.visits)
        losses = []
        lengths = []
        for slot in t["slots"]:
            length = source["lengths"][slot]
            losses.append(
                net.execute(
                    length, self.pg, self.w, 202700 + source["index"] * 32 + slot
                )
            )
            lengths.append(length)
        total = torch.stack(losses).sum()
        torch.cuda.current_stream(self.dev).synchronize()
        ready = ns()
        clock.submit(0, "gradient")
        # Standard common gradient boundary in D49. No controller waits.
        dist.barrier()
        release = ns()
        self.reduce()
        net.opt.step()
        net.timer.mark("done")
        torch.cuda.current_stream(self.dev).synchronize()
        z = ns()
        visits = sum(net.visits) - before
        assert visits == net.depth * 2 * len(lengths)
        self.loss = total
        phases = [
            dict(
                i=i,
                start=t0,
                end=ready,
                depth_visits=visits,
                slots=t["slots"],
                lengths=lengths,
                target=targets[i],
                sp=self.w,
                dp_leader=self.rank in self.leaders,
            )
        ]
        return dict(
            phases=phases,
            events=[
                ("handoff", t0),
                ("active", ready),
                ("sync", release),
                ("active", z),
            ],
            dp_bytes=2 * net.nparam
            if self.rank in self.leaders and (self.dp is not None or self.world == 16)
            else 0,
        )

    def finish(self, raw):
        raw.update(cuda_intervals_ms=self.net.timer.finish(), loss=self.loss.item())
        assert 0 <= raw["loss"] < float("inf"), raw["loss"]

    def close(self):
        pass

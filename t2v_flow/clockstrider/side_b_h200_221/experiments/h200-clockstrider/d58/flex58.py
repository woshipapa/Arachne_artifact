"""Hopper R72 full decoder stack. Every point executes all layers and their gradients."""

import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint
import flexsp_real_common_v2 as v2
from pilot import point, record
from register import LANG, CLOCKS, FITLEN, HELDLEN, BASELEN


class Timer:
    def __init__(self):
        self.markers = []
        self.events = []
        self.enabled = False

    def prepare(self, n):
        while len(self.events) < n:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            self.events.append(ev)
        self.markers.clear()

    def mark(self, kind):
        if self.enabled:
            self.events[len(self.markers)].record()
            self.markers.append(kind)

    def finish(self):
        self.enabled = False
        totals = {}
        for i, name in enumerate(self.markers[:-1]):
            dt = self.events[i].elapsed_time(self.events[i + 1])
            totals[name] = totals.get(name, 0) + dt
        return totals


class Decoder:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.depth, self.d, inter, self.heads, kv = LANG[model]
        self.timer = Timer()
        torch.manual_seed(2027)
        with torch.device(device):
            self.layers = (
                torch.nn.ModuleList(
                    [
                        v2.TrueUlyssesGQABlock(
                            self.d, inter, self.heads, kv, self.timer
                        )
                        for _ in range(self.depth)
                    ]
                )
                .to(torch.bfloat16)
                .train()
            )
        self.opt = torch.optim.SGD(self.layers.parameters(), lr=1e-6, foreach=True)
        self.nparam = sum(p.numel() for p in self.layers.parameters())
        self.nbucket = sum(1 for _ in self.layers.parameters())
        self.visits = [0] * self.depth
        for j, b in enumerate(self.layers):

            def count(layer, inp, j=j):
                self.visits[j] += 1

            b.register_forward_pre_hook(count)

    def execute(self, length, pg, w, seed, prime=False):
        assert length % w == 0 and self.heads % w == 0 and pg is not None
        assert dist.get_world_size(pg) == w
        loc = dist.get_rank(pg) if w > 1 else 0
        # A single global input per document, independent of its assigned placement.
        gen = torch.Generator(device=self.device).manual_seed(seed)
        x = torch.randn(
            (1, length, self.d), device=self.device, dtype=torch.bfloat16, generator=gen
        )
        z = (x.chunk(w, 1)[loc].contiguous() * 0.02).requires_grad_(True)
        del x
        start = list(self.visits)
        for b in self.layers[:1] if prime else self.layers:
            z = checkpoint(b, z, pg, w, use_reentrant=False)
        loss = z.float().square().mean() / w
        loss.backward()
        assert [v - s for v, s in zip(self.visits, start)] == (
            [2] + [0] * (self.depth - 1) if prime else [2] * self.depth
        )
        return loss.detach()


def pilot(plan, rank, device, gather, group, board, clock, log):
    n = plan["world"]
    m = plan["model"]
    assert plan["geometry"] == list(LANG[m])
    assert (
        plan["boost"] == BASELEN
        and plan["fit"] == FITLEN
        and plan["held"] == HELDLEN + [65536]
        and plan["sp1_group"]
    )
    assert plan["clocks"] == list(CLOCKS)
    net = Decoder(m, device)
    groups = {}
    for w in plan["widths"]:
        assert n % w == 0 and net.heads % w == 0
        for offset in range(0, n, w):
            ranks = list(range(offset, offset + w))
            pg = group(ranks)
            if rank in ranks:
                groups[w] = pg
    rows = []
    # Replicate each point on all disjoint gangs. Maintain node identity.
    for split, lengths in [("fit", FITLEN), ("held", plan["held"])]:
        for wi, w in enumerate(plan["widths"]):
            for t, hz in enumerate(CLOCKS if wi % 2 == 0 else CLOCKS[::-1]):
                for size in sorted(lengths, reverse=t % 2 == 0):

                    def step():
                        net.opt.zero_grad(set_to_none=True)
                        net.execute(size, groups[w], w, 221000 + size)

                    case = dict(
                        model=m, sp=w, length=size, split=split, parameters=net.nparam
                    )
                    row = point(
                        step, rank, gather, board, clock, case, hz, list(range(n))
                    )
                    row["groups"] = []
                    for i in range(0, n, w):
                        subset = row["ranks"][i : i + w]
                        row["groups"].append(
                            dict(
                                start=i,
                                ms=max(v["ns"] for v in subset) / 1e6 / row["count"],
                                j=sum(v["mj"] for v in subset) / 1000 / row["count"],
                            )
                        )
                    rows.append(row)
                    record(log, row, len(rows))
    return rows

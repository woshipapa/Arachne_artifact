"""Synchronous CPU gradient accumulation and real Ulysses traffic accounting."""

from time import monotonic_ns


class HostGrads:
    """Each parameter gradient crosses the bus once per backward, then is cleared.

    First use overwrites storage. Later uses add synchronously. The epoch is
    local to a single input/arm, so stale storage never contributes. Unused
    parameters (e.g. a disconnected text output) are recorded, never invented.
    """

    def __init__(self, module):
        import torch

        self.params = [
            (name, p) for name, p in module.named_parameters() if p.requires_grad
        ]
        if not self.params or len({p.dtype for _, p in self.params}) != 1:
            raise ValueError(
                "expected a nonempty, homogeneous set of trainable weights"
            )
        sizes = [p.numel() for _, p in self.params]
        kw = dict(
            dtype=self.params[0][1].dtype,
            device="cpu",
            pin_memory=self.params[0][1].is_cuda,
        )
        self.store = torch.empty(sum(sizes), **kw)
        self.host = self.store.split(sizes)
        self.temp = torch.empty(max(sizes), **kw)
        self.expected = None
        self.byte_rule = None
        self.start()

    def start(self):
        self.seen = set()
        self.steps = 0

    def flush(self, boundary=None):
        import torch

        t0 = monotonic_ns()
        copied = added = 0
        rule = self.byte_rule
        threshold = 1 if rule is None else (rule["total"] + 2) // 3
        used = set()
        with torch.no_grad():
            for i, (name, p) in enumerate(self.params):
                g = p.grad
                if g is None:
                    continue
                assert (
                    g.dtype == p.dtype and g.shape == p.shape and g.device == p.device
                )
                used.add(i)
                dest = self.host[i].view_as(g)
                n = g.numel() * g.element_size()
                if i in self.seen:
                    scratch = self.temp[: g.numel()].view_as(g)
                    scratch.copy_(g, non_blocking=False)
                    dest.add_(scratch)
                    added += n
                else:
                    dest.copy_(g, non_blocking=False)
                if boundary is not None and copied < threshold <= copied + n:
                    boundary.after_copy(copied + n)
                    if rule is not None:
                        # Write the witness after the original event query/dispatch.
                        proof = dict(
                            total=rule["total"],
                            params=rule["params"],
                            first_bytes=rule["first_bytes"],
                            ordinal=len(used),
                            previous_bytes=copied,
                            trigger_bytes=n,
                        )
                        if proof != rule:
                            raise RuntimeError("gradient crossing changed")
                        boundary.record["byte_edge"] = proof
                copied += n
                p.grad = None
        if not used:
            raise RuntimeError("no live parameter gradients")
        if self.expected is None:
            self.expected = used
        if self.expected != used:
            raise RuntimeError("gradient participation changed")
        if rule is not None and (
            copied != rule["total"]
            or len(used) != rule["params"]
            or (boundary is not None and "byte_edge" not in boundary.record)
        ):
            raise RuntimeError("gradient byte budget changed")
        self.seen.update(used)
        self.steps += 1
        return dict(
            micro=self.steps,
            payload_bytes=copied,
            added_bytes=added,
            params=len(used),
            unused=len(self.params) - len(used),
            blocking_ns=monotonic_ns() - t0,
        )

    def admission(self):
        """Read the actual first CPU copy outside all timed windows."""
        import torch

        assert self.steps and self.expected
        parts = [self.host[i] for i in sorted(self.seen)]
        probe = torch.stack([v.abs().max().float() for v in parts])
        assert bool(torch.isfinite(probe).all()) and float(probe.max()) > 0
        return dict(
            bytes=sum(x.numel() * x.element_size() for x in parts),
            peak_abs=float(probe.max()),
            unused=[
                name for i, (name, _) in enumerate(self.params) if i not in self.seen
            ],
        )


class Traffic:
    """A rank-local thin wrapper around the exact D46 distributed calls."""

    def __init__(self, operations):
        self.operations = operations
        self.calls = self.payload = 0

    def __getattr__(self, name):
        return getattr(self.operations, name)

    def all_to_all_single(self, out, x, *, group):
        self.operations.all_to_all_single(out, x, group=group)
        self.calls += 1
        self.payload += x.numel() * x.element_size()

    def snapshot(self):
        return self.calls, self.payload

    def delta(self, before, width, depth):
        calls = self.calls - before[0]
        size = self.payload - before[1]
        # Two collectives for each forward, rematerialization and backward.
        assert calls == (0 if width == 1 else 6 * depth), (calls, width, depth)
        assert (size > 0) == (width > 1)
        return dict(a2a_calls=calls, a2a_payload_bytes=size)


def counted_builder(models, world):
    import inspect
    import torch.distributed as dist
    from fabric import StagedOps

    ops = Traffic(dist if world == 8 else StagedOps)
    body = inspect.getsource(models.build)
    old = "import torch.distributed as dist"
    assert body.count(old) == 1
    env = dict(vars(models), _ops=ops)
    exec(compile(body.replace(old, "dist = _ops"), "<D46-counted>", "exec"), env)
    return env["build"], ops

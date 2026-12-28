"""Explicit inter-site Gloo/TCP staging with local NCCL groups. No routing rewrite."""

from datetime import timedelta
from time import monotonic_ns
import torch
import torch.distributed as dist


def cross(ranks):
    return len({r // 8 for r in ranks}) > 1


def new_group(ranks):
    return dist.new_group(
        list(ranks),
        backend="gloo" if cross(ranks) else "nccl",
        timeout=timedelta(seconds=210),
    )


def staged(group):
    return group is not None and dist.get_backend(group) == "gloo"


_pipes = {}
_last_transfer = 0


def completed_transfer():
    global _last_transfer
    now = monotonic_ns()
    if now - _last_transfer > 10**10:
        from io58 import touch

        touch()
        _last_transfer = now


def bind_gang(group, pipe):
    assert staged(group) and group not in _pipes
    _pipes[group] = pipe


def counters(group):
    if group not in _pipes:
        return None
    c = _pipes[group]
    return dict(calls=c.calls, tx=c.tx, rx=c.rx)


def bind_pair(group, pipe):
    assert staged(group) and dist.get_world_size(group) == 2 and group not in _pipes
    _pipes[group] = pipe


def exchange(out, x, *, group):
    if group in _pipes:
        return _pipes[group].exchange(out, x)
    if not staged(group):
        return dist.all_to_all_single(out, x, group=group)
    cpu = x.contiguous().view(torch.uint8).cpu()
    result = torch.empty_like(cpu)
    dist.all_to_all_single(result, cpu, group=group)
    out.view(torch.uint8).copy_(result)
    completed_transfer()


def cyclic(kv, send, recv, group):
    if group in _pipes:
        assert _pipes[group].peer == send == recv
        return _pipes[group].swap(kv)
    # Same BF16 payloads and order as R104. TCP includes staging in both directions.
    src = kv.view(torch.uint8).cpu()
    dst = torch.empty_like(src)
    rx = dist.irecv(dst, src=recv, group=group)
    tx = dist.isend(src, dst=send, group=group)
    rx.wait()
    tx.wait()
    return dst.view(kv.dtype).to(kv.device)


class StagedOps:
    """Replace two operations only in the closure of the ATC47 builder."""

    all_to_all_single = staticmethod(exchange)
    P2POp = dist.P2POp
    isend = staticmethod(dist.isend)
    irecv = staticmethod(dist.irecv)
    get_world_size = staticmethod(dist.get_world_size)

    @staticmethod
    def batch_isend_irecv(ops):
        tx, rx = ops
        if not staged(tx.group):
            return dist.batch_isend_irecv(ops)
        assert tx.group is rx.group and tx.op is dist.isend and rx.op is dist.irecv
        rx.tensor.copy_(cyclic(tx.tensor, tx.peer, rx.peer, tx.group))
        return ()


def builder(models, world):
    if world == 8:
        return models.build
    import inspect

    src = inspect.getsource(models.build)
    old = "import torch.distributed as dist"
    assert src.count(old) == 1
    env = dict(vars(models), _adapted_ops=StagedOps)
    exec(compile(src.replace(old, "dist = _adapted_ops"), "<ATC47-Gloo>", "exec"), env)
    return env["build"]


def validate_staging():
    # A torch build must expose global peers to the subgroup batch API.
    import inspect

    assert "peer" in inspect.signature(dist.P2POp).parameters

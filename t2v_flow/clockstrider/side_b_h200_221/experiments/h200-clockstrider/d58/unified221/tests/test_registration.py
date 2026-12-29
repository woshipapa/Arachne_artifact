from collections import Counter
import math

import pytest
import torch

from plan58 import base_dir
from register import FRAMES, VIDEO, read
from unified221 import registry
from unified221.gradient import HostGrads, Traffic


def test_cpu_accumulator():
    module = torch.nn.Linear(8, 16, dtype=torch.bfloat16)
    grad = HostGrads(module)
    initial = grad.store.data_ptr()
    for step in range(1, 3):
        for p in module.parameters():
            p.grad = torch.full_like(p, step)
        receipt = grad.flush()
        assert receipt["payload_bytes"] == 288
        assert receipt["added_bytes"] == 288 * (step - 1)
        assert torch.all(grad.store == (1 if step == 1 else 3))
        assert all(p.grad is None for p in module.parameters())
    assert grad.admission()["peak_abs"] == 3
    grad.start()
    assert initial == grad.store.data_ptr()
    for p in module.parameters():
        p.grad = torch.full_like(p, 7)
    assert grad.flush()["micro"] == 1
    assert torch.all(grad.store == 7)
    with pytest.raises(RuntimeError):
        grad.flush()


def test_missing_grad():
    module = torch.nn.Linear(2, 2)
    acc = HostGrads(module)
    module.weight.grad = torch.ones_like(module.weight)
    assert acc.flush()["unused"] == 1
    module.bias.grad = torch.ones_like(module.bias)
    with pytest.raises(RuntimeError):
        acc.flush()


def test_real_counts():
    class Copy:
        @staticmethod
        def all_to_all_single(out, x, *, group):
            assert group == 9
            out.copy_(x)

    ops = Traffic(Copy)
    prev = ops.snapshot()
    x = torch.ones(8)
    out = torch.empty_like(x)
    assert not ops.delta(prev, 1, 42)["a2a_calls"]
    for _ in range(6):
        ops.all_to_all_single(out, x, group=9)
    assert torch.equal(x, out)
    assert ops.delta(prev, 2, 1) == dict(a2a_calls=6, a2a_payload_bytes=192)
    with pytest.raises(AssertionError):
        ops.delta(prev, 2, 2)

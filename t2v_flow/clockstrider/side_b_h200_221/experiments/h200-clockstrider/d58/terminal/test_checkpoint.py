"""Check event ordering on actual CPU non-reentrant checkpoint recomputation."""

from unittest import TestCase
import torch
from torch.utils.checkpoint import checkpoint
from .dispatch import Terminal, remaining


class Boundaries(TestCase):
    def test_one_marker_on_recompute_per_stack_without_mutating_gradient(self):
        for depth in (30, 42, 60):
            with self.subTest(depth=depth):
                visits = []
                marks = []

                class Tiny(torch.nn.Module):
                    def __init__(self, i):
                        super().__init__()
                        self.layer = i

                    def forward(self, x):
                        visits.append(self.layer)
                        return x + torch.tanh(x) * 0.01

                class Zero:
                    requested = 0

                    def submit(self, *args):
                        raise AssertionError("Boost emitted a command")

                class CPUEvent:
                    def record(self):
                        marks.append(len(visits))

                    def query(self):
                        return True

                blocks = [Tiny(i) for i in range(depth)]
                source = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6) / 50

                def train():
                    leaf = source.clone().requires_grad_()
                    x = leaf
                    for layer in blocks:
                        x = checkpoint(layer, x, use_reentrant=False)
                    x.float().square().mean().backward()
                    return leaf.grad

                expected = train()
                self.assertEqual(
                    visits, list(range(depth)) + list(reversed(range(depth)))
                )
                visits.clear()
                observer = Terminal(blocks, CPUEvent)
                try:
                    observer.begin(Zero(), 0)
                    actual = train()
                    evidence = observer.finish()
                finally:
                    observer.close()
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(
                    visits, list(range(depth)) + list(reversed(range(depth)))
                )
                self.assertEqual(marks, [2 * depth - remaining(depth)])
                self.assertEqual(evidence["visits"], 2)

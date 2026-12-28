"""Local H200 definitions for the missing R72 base class. Forward is pinned v2."""

from torch import nn
from io58 import Board as _NvmlSampler  # noqa F401
from register import LANG as LLM_SPECS  # noqa F401


class TrueUlyssesGQABlock(nn.Module):
    def __init__(self, d, inter, nh, nkv):
        super().__init__()
        assert d == 128 * nh and nh % nkv == 0
        self.d, self.nh, self.hd, self.nkv = d, nh, 128, nkv
        self.n1 = nn.RMSNorm(d, eps=1e-6)
        self.n2 = nn.RMSNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, d + 256 * nkv, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gu = nn.Linear(d, inter * 2, bias=False)
        self.dn = nn.Linear(inter, d, bias=False)


def assert_t29_conservation(before, after):
    assert sorted(before) == sorted(after)
    assert sum(before) == sum(after) and sum(v * v for v in before) == sum(
        v * v for v in after
    )

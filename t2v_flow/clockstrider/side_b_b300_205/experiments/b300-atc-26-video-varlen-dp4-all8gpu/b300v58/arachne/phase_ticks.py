"""Diagnostic only. Measure effective device cycles per nanosecond of GPU time.

One thread in a separate stream brackets its sample timestamps against
CLOCK_MONOTONIC. The raw 64-bit pairs are preserved exactly. This file must
never be imported by a model runner or its cost model. No clock API calls.
"""

import base64
import ctypes as c
import struct
from time import monotonic_ns
import zlib

NS = 1_000_000
POINTS = 1551
PTX = b"""
.version 7.5
.target sm_80
.address_size 64
.visible .entry sample_ticks(
    .param .u64 output,
    .param .u32 points,
    .param .u64 period
)
{
    .reg .pred %p, %q;
    .reg .u64 %out, %delay, %due, %stamp, %cycles;
    .reg .u32 %left;
    ld.param.u64 %out, [output];
    ld.param.u32 %left, [points];
    ld.param.u64 %delay, [period];
    mov.u64 %due, %globaltimer;
AGAIN:
    mov.u64 %stamp, %globaltimer;
    setp.lt.u64 %p, %stamp, %due;
    @%p bra AGAIN;
    mov.u64 %cycles, %clock64;
    st.volatile.global.u64 [%out], %stamp;
    st.volatile.global.u64 [%out+8], %cycles;
    add.u64 %out, %out, 16;
    add.u64 %due, %stamp, %delay;
    sub.u32 %left, %left, 1;
    setp.ne.u32 %q, %left, 0;
    @%q bra AGAIN;
    ret;
}
"""


def check(rc):
    if rc:
        raise RuntimeError(f"device timing probe returned {rc}")


def encode(values):
    prior = (0, 0)
    raw = bytearray()
    for now in values:
        raw.extend(struct.pack("<qq", now[0] - prior[0], now[1] - prior[1]))
        prior = now
    return base64.b64encode(zlib.compress(raw, 3)).decode("ascii")


def decode(s):
    raw = zlib.decompress(base64.b64decode(s, validate=True))
    if len(raw) != POINTS * 16:
        raise ValueError("truncated device trace")
    time = cycles = 0
    result = []
    for delta, n in struct.iter_unpack("<qq", raw):
        time += delta
        cycles += n
        result.append((time, cycles))
    return result


class Trace:
    def __init__(self, torch, dev):
        self.storage = torch.empty((POINTS, 2), dtype=torch.int64, device=dev)
        self.stream = torch.cuda.Stream(device=dev)
        self.driver = c.CDLL("libcuda.so.1")
        self.module = c.c_void_p()
        self.fn = c.c_void_p()
        check(self.driver.cuModuleLoadData(c.byref(self.module), c.c_char_p(PTX)))
        check(
            self.driver.cuModuleGetFunction(
                c.byref(self.fn), self.module, c.c_char_p(b"sample_ticks")
            )
        )
        self.bracket()

    def launch(self, count):
        if count not in (1, POINTS):
            raise ValueError("unregistered sample count")
        args = (c.c_uint64(self.storage.data_ptr()), c.c_uint32(count), c.c_uint64(NS))
        params = (c.c_void_p * 3)(*(c.addressof(v) for v in args))
        check(
            self.driver.cuLaunchKernel(
                self.fn,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                c.c_void_p(self.stream.cuda_stream),
                params,
                None,
            )
        )

    def bracket(self):
        candidates = []
        for _ in range(5):
            a = monotonic_ns()
            self.launch(1)
            self.stream.synchronize()
            b = monotonic_ns()
            candidates.append((a, int(self.storage[0, 0].item()), b))
        return min(candidates, key=lambda q: q[2] - q[0])

    def start(self):
        self.first = self.bracket()
        self.launch(POINTS)

    def finish(self):
        self.stream.synchronize()
        data = self.storage.cpu().tolist()
        return dict(
            before=self.first,
            after=self.bracket(),
            ns=NS,
            n=POINTS,
            dt_dc_zlib_b64=encode(data),
        )

    def close(self):
        self.stream.synchronize()
        check(self.driver.cuModuleUnload(self.module))

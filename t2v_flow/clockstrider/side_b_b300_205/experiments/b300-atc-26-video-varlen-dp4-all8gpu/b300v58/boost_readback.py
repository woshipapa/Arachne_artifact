"""Passive inter-arm release check, outside feedback. No kernel or new collective."""

import time


def witness(read_mhz):
    # Greater than the highest registered cap by > 3 clock bins. The
    # transition probe uses the same threshold for loaded reset observations.
    begin = time.monotonic_ns()
    samples = []
    while True:
        mhz = int(read_mhz())
        now = time.monotonic_ns()
        samples.append([now, mhz])
        if len(samples) >= 2 and min(samples[-2][1], mhz) >= 1905:
            break
        if now - begin > 1_500_000_000:
            break
        time.sleep(0.002)
    return dict(start=begin, samples=samples)


def verify(record, after, before):
    samples = record["samples"]
    times = [record["start"], *(p[0] for p in samples)]
    if not (
        len(samples) >= 2
        and after <= times[0] <= times[-1] <= before
        and all(t < u for t, u in zip(times, times[1:]))
        and all(type(mhz) is int and mhz > 0 for t, mhz in samples)
        and min(mhz for t, mhz in samples[-2:]) >= 1905
    ):
        raise ValueError("no verified post-arm Boost")
    return (times[-1] - times[0]) / 1e6

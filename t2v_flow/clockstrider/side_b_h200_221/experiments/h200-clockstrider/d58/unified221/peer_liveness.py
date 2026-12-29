"""Optional, symmetric TCP liveness protection on already connected workers.

Identify both ends in the same job, without emitting addresses or port
numbers. No scheduler, timer thread, system settings or application payload.
A disappearing or late connection must fail the independent coverage audit.
"""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
from ipaddress import ip_address
import os
from pathlib import Path
import socket
import stat
from time import monotonic_ns
import traceback

from register import write

NAME = "connected-worker-pairs-v1"
OPTIONS = (
    (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30),
    (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 30),
    (socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 120),
    (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1),
)


def contract():
    return dict(
        version=NAME,
        idle_s=30,
        interval_s=30,
        probes=120,
        cross_site_only=True,
        in_window_collectives=0,
    )


def enabled(plan):
    option = plan["chronology"].get("peer_liveness")
    if option is None:
        return False
    assert option == contract() and plan["world"] == 16
    assert plan["kind"] in ("video", "flex")
    return True


def endpoint(address):
    ip = ip_address(address[0])
    return str(getattr(ip, "ipv4_mapped", None) or ip), address[1]


def fingerprint(a, b):
    return sha256(repr((endpoint(a), endpoint(b))).encode()).hexdigest()


def sockets(stack):
    """Borrow TCP handles only for the duration of setup or final verification."""
    found = {}
    for key in os.listdir("/proc/self/fd"):
        fd = int(key)
        try:
            if not stat.S_ISSOCK(os.fstat(fd).st_mode):
                continue
            copy = os.dup(fd)
        except OSError:
            continue
        try:
            sock = socket.socket(fileno=copy)
        except OSError:
            os.close(copy)
            continue
        stack.enter_context(sock)
        if (
            sock.family not in (socket.AF_INET, socket.AF_INET6)
            or sock.type != socket.SOCK_STREAM
        ):
            continue
        if sock.getsockopt(socket.SOL_SOCKET, socket.SO_PROTOCOL) != socket.IPPROTO_TCP:
            continue
        try:
            a, b = sock.getsockname(), sock.getpeername()
        except OSError:
            continue
        token = fingerprint(a, b)
        found.setdefault(token, (fingerprint(b, a), sock))
    return found


def select(rank, ends, records):
    """Only accept reciprocal established connections between the given ranks."""
    assert len(records) == 16 and tuple(ends) == records[rank]
    owners = {}
    for i, records_i in enumerate(records):
        for k in records_i:
            assert k not in owners
            owners[k] = i
    return {
        k: owners[reverse]
        for k, (reverse, _) in ends.items()
        if reverse in owners and owners[reverse] // 8 != rank // 8
    }


def readback(sock):
    return tuple(sock.getsockopt(level, k) for level, k, _ in OPTIONS)


def protect(sock, start):
    before = readback(sock)
    if start:
        for level, k, value in OPTIONS:
            sock.setsockopt(level, k, value)
    now = readback(sock)
    if now != tuple(v for _, _, v in OPTIONS):
        raise RuntimeError("TCP liveness not confirmed on an active channel")
    return before


def verify(matrix, minimum):
    assert len(matrix) == 16
    for i, a in enumerate(matrix):
        for j, b in enumerate(matrix):
            n = a["counts"][j]
            assert type(n) is int and n == b["counts"][i]
            assert n >= minimum if i // 8 != j // 8 else n == 0
        assert sum(a["counts"]) == a["verified"] and len(a["counts"]) == 16
    return sum(x["verified"] for x in matrix) // 2


def audit(rank, gather, minimum, previous=None):
    """Run outside all acquisition windows, after group creation and before close."""
    with ExitStack() as stack:
        ends = sockets(stack)
        records = gather(tuple(ends))
        routes = select(rank, ends, records)
        if previous is not None and previous != routes:
            raise RuntimeError("cross-site channel set changed during acquisition")
        before = Counter(protect(ends[k][1], previous is None) for k in routes)
    counts = Counter(routes.values())
    item = dict(
        counts=[counts[i] for i in range(16)],
        verified=len(routes),
        initial=[dict(options=list(k), n=v) for k, v in sorted(before.items())],
    )
    matrix = gather(item)
    pairs = verify(matrix, minimum)
    if rank == 0:
        phase = "before" if previous is None else "after"
        write(
            "peer-" + phase + ".json",
            dict(options=contract(), pairs=pairs, matrix=matrix),
        )
    return routes


def failure(rank, index, position, arm, exc):
    """Capture the error before any blocking process-group cleanup can hide it."""
    causes = []
    while exc is not None and len(causes) < 8:
        causes.append(
            dict(
                name=type(exc).__name__,
                message=str(exc)[:2000],
                frames=[
                    (Path(f.filename).name, f.lineno, f.name)
                    for f in traceback.extract_tb(exc.__traceback__)
                ],
            )
        )
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    write(
        "failure-rank-" + str(rank) + ".json",
        dict(
            rank=rank,
            index=index,
            position=position,
            arm=arm,
            ns=monotonic_ns(),
            causes=causes,
        ),
    )


def confirm(start, finish, minimum):
    """Check both directions and the options observed before teardown."""
    assert start["options"] == finish["options"] == contract()
    for record in (start, finish):
        assert verify(record["matrix"], minimum) == record["pairs"]
    assert start["pairs"] == finish["pairs"]
    for a, b in zip(start["matrix"], finish["matrix"], strict=True):
        assert a["counts"] == b["counts"]
        assert sum(r["n"] for r in a["initial"]) == a["verified"]
        assert b["initial"] == [
            dict(n=a["verified"], options=[v for _, _, v in OPTIONS])
        ]

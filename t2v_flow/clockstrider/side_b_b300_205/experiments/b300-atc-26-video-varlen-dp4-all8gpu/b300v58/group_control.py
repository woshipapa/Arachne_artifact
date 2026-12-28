"""Combine identical authenticated requests for a single video phase.

The GPU threads submit asynchronously. No worker process may request a
different rank's clock. The sole supervisor controller issues a full vector
only after every actual gang member has submitted its own matching request.
"""

from contextlib import contextmanager
from pathlib import Path
from time import monotonic
import json
import os
import socket
import struct
import threading
from control import require, line


def roster(plans):
    registered = {}
    for p in plans[10:]:
        for arm in ("L2", "L1+L2", "Closed"):
            g = p["native" if arm == "L2" else "joint"]
            for i, (task, f) in enumerate(zip(g["tasks"], g["clocks"], strict=True)):
                if f and g["eligible"][i]:
                    ranks = tuple(task["gpus"])
                    require(
                        ranks
                        and ranks == tuple(sorted(set(ranks)))
                        and 0 <= ranks[0] <= ranks[-1] < 8,
                        "bad roster",
                    )
                    registered[p["iter"], arm, i] = (ranks, f)
    return registered


class Votes:
    def __init__(self, plans, ctl):
        self.teams = roster(plans)
        self.ctl = ctl
        self.pending = {}
        self.active = {}
        self.retired = set()
        self.waiting = set()

    def check_age(self):
        require(
            all(monotonic() - q[0] < 25 for q in self.pending.values()),
            "incomplete peer votes",
        )

    def submit(self, rank, query):
        step, arm, index, mhz = query
        token = (step, arm, index)
        require(
            type(step) is int
            and type(index) is int
            and type(mhz) is int
            and token in self.teams,
            "invalid phase",
        )
        ranks, planned = self.teams[token]
        require(
            type(rank) is int
            and rank in ranks
            and rank not in self.waiting
            and token not in self.retired,
            "rank vote",
        )
        require(
            mhz in self.ctl.allowed
            and (
                (
                    mhz > 0
                    and token not in self.active
                    and (mhz == planned or arm == "Closed" and mhz < planned)
                )
                or (mhz == 0 and token in self.active)
            ),
            "invalid phase frequency",
        )
        before = self.active.get(token, 0)
        require(all(self.ctl.state[r] == before for r in ranks), "overlapping phases")
        at, f, seen = self.pending.setdefault(token, (monotonic(), mhz, set()))
        require(f == mhz and rank not in seen, "inconsistent peer votes")
        seen.add(rank)
        self.waiting.add(rank)
        if len(seen) < len(ranks):
            return None
        require(seen == set(ranks), "gang coverage")
        ans = self.ctl.voted_group(ranks, mhz)
        require(ans["changed"] == list(ranks), "unexpected group delta")
        if mhz:
            self.active[token] = mhz
        else:
            del self.active[token]
            self.retired.add(token)
        del self.pending[token]
        self.waiting.difference_update(seen)
        ans["phase_id"] = list(token)
        return ans

    def finish(self):
        require(not (self.active or self.pending or self.waiting), "unfinished vote")
        require(self.ctl.state == [0] * 8, "retained target")


@contextmanager
def group_service(path, pids, ctl, out, plan_path):
    votes = Votes(json.loads(Path(plan_path).read_bytes())["plans"], ctl)
    stop = threading.Event()
    errors = []
    with (
        socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server,
        (out / "clock.jsonl").open("x") as log,
    ):
        server.bind(str(path))
        server.listen(16)
        server.settimeout(0.2)

        def loop():
            clients = {}
            try:
                while not stop.is_set():
                    votes.check_age()
                    try:
                        client, _ = server.accept()
                    except socket.timeout:
                        continue
                    accepted = False
                    try:
                        client.settimeout(5)
                        pid, uid, _ = struct.unpack(
                            "3i",
                            client.getsockopt(
                                socket.SOL_SOCKET, socket.SO_PEERCRED, 12
                            ),
                        )
                        require(
                            uid == os.getuid() and os.getsid(pid) == os.getsid(0),
                            "foreign client",
                        )
                        with client.makefile("rb") as fp:
                            rank, mode, val = json.loads(fp.readline(512))
                        require(
                            type(rank) is int
                            and mode == "group"
                            and pids.get(rank) == pid
                            and rank not in clients,
                            "rank mismatch",
                        )
                        clients[rank] = client
                        accepted = True
                        ans = votes.submit(rank, val)
                        if ans is not None:
                            line(log, ans)
                            reply = json.dumps(ans).encode() + b"\n"
                            for r in ans["changed"]:
                                with clients.pop(r) as dst:
                                    dst.sendall(reply)
                    finally:
                        if not accepted:
                            client.close()
                votes.finish()
            except BaseException as e:
                errors.append(e)
            finally:
                for c in clients.values():
                    c.close()

        t = threading.Thread(target=loop, daemon=True)
        t.start()
        try:
            yield errors
        finally:
            stop.set()
            t.join(timeout=32)
            require(not t.is_alive(), "group service still active")
            if errors:
                raise errors[0]

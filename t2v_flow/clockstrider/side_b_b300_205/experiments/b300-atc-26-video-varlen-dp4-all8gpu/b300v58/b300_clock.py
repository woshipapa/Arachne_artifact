"""Local client for the sole owner of the enrolled eight-card clock lease."""

import json
import os
import socket


class Clocks:
    def __init__(self):
        self.rank = int(os.environ["LOCAL_RANK"])
        self.mode = None
        self.closed = False

    def _call(self, mode, value):
        if self.closed or self.mode not in (None, mode):
            raise RuntimeError("clock client closed or scope changed")
        self.mode = mode
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(30)
            s.connect(os.environ["CS114_SOCKET"])
            s.sendall(json.dumps([self.rank, mode, value]).encode() + b"\n")
            reply = json.loads(s.makefile("rb").readline(8192))
            if not reply.get("ok"):
                raise RuntimeError("clock request rejected")
            return reply

    def apply(self, targets):
        if self.rank != 0:
            raise ValueError("only rank zero may send a vector")
        return self._call("all", list(targets))

    def apply_rank(self, rank, mhz):
        if rank != self.rank:
            raise ValueError("cannot select another device")
        return self._call("local", mhz)

    def vote(self, iteration, arm, index, mhz):
        return self._call("group", [iteration, arm, index, mhz])

    def close(self):
        if not self.closed and self.mode in ("local", "all"):
            if self.mode == "local":
                self.apply_rank(self.rank, 0)
            else:
                self.apply([0] * 8)
        self.closed = True

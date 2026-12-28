"""Arachne dependency transport. Only the rank's main thread runs collectives.

Each iteration has a deterministic communication graph. A broker posts exactly
one tagged listener per remote edge, including requests that can arrive before
publication. A GET owns one reference until its send or local upload completes.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import timedelta
import json
import math
from multiprocessing.shared_memory import SharedMemory
import os
import socket
import sys
import threading
import time

import torch
import torch.distributed as dist


@dataclass
class _Block:
    data: torch.Tensor
    shm: SharedMemory | None = None
    registered: bool = False
    view: torch.Tensor | None = None
    event: object = None

    @property
    def busy(self):
        return self.view is not None

    def sync(self):
        if self.event is not None:
            self.event.synchronize()
            self.event = None

    def close(self, owner):
        self.sync()
        if self.registered:
            torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(self.data.data_ptr()))
        self.data = None
        if self.shm is not None:
            self.shm.close()
            if owner:
                self.shm.unlink()


class PinnedHostMemPool:
    """Best fit, page-aligned. A released view is invalid, including after eviction."""

    def __init__(
        self,
        max_bytes=16 << 30,
        *,
        enable_shm=True,
        pin=False,
        enabled=True,
        peer_limit=16,
        reserve_bytes=64 << 20,
    ):
        self.max_bytes = max_bytes if enabled else 0
        self.enable_shm, self.pin = enable_shm, pin
        if peer_limit < 1:
            raise ValueError("peer limit must be positive")
        self.peer_limit, self.reserve = peer_limit, reserve_bytes
        self.lock = threading.RLock()
        self.blocks, self.peers = OrderedDict(), OrderedDict()
        self.counters = Counter(allocations=0, reuses=0, evictions=0, fallbacks=0)

    def _map(self, shm, size):
        base = torch.frombuffer(shm.buf, dtype=torch.uint8, count=size)
        if self.pin:
            # cudaHostRegisterPortable, on both the owner and each peer mapping.
            torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(base.data_ptr(), size, 1))
        return _Block(base, shm, self.pin)

    def _create(self, size):
        if self.enable_shm:
            shm = None
            try:
                if os.path.isdir("/dev/shm"):
                    fs = os.statvfs("/dev/shm")
                    if fs.f_bavail * fs.f_frsize < size + self.reserve:
                        raise OSError("insufficient shm headroom")
                shm = SharedMemory(create=True, size=size)
                # Avoid SIGBUS if another rank consumes the space after statvfs.
                if sys.platform.startswith("linux"):
                    os.posix_fallocate(shm._fd, 0, size)
                return self._map(shm, size)
            except (OSError, RuntimeError, AttributeError):
                if shm is not None:
                    shm.close()
                    shm.unlink()
                self.counters["fallbacks"] += 1
        try:
            return _Block(torch.empty(size, dtype=torch.uint8, pin_memory=self.pin))
        except RuntimeError:
            if not self.pin:
                raise
            self.counters["fallbacks"] += 1
            return _Block(torch.empty(size, dtype=torch.uint8))

    def _trim(self, needed):
        total = sum(b.data.numel() for b in self.blocks.values())
        for ptr, b in list(self.blocks.items()):
            if total + needed <= self.max_bytes:
                break
            if not b.busy:
                total -= b.data.numel()
                self.blocks.pop(ptr).close(True)
                self.counters["evictions"] += 1

    def alloc(self, nbytes):
        if nbytes <= 0:
            raise ValueError("pool allocations must be positive")
        size = (nbytes + 4095) // 4096 * 4096
        with self.lock:
            b = min(
                (x for x in self.blocks.values() if not x.busy and x.data.numel() >= size),
                key=lambda x: x.data.numel(),
                default=None,
            )
            if b is None:
                self._trim(size)
                b = self._create(size)
                self.blocks[b.data.data_ptr()] = b
                self.counters["allocations"] += 1
            else:
                b.sync()
                self.counters["reuses"] += 1
            b.view = b.data[:nbytes]
            return b.view

    def get_shm_descriptor(self, buf):
        with self.lock:
            b = self.blocks.get(buf.data_ptr())
            if b and b.view is buf and b.shm:
                return (b.shm.name, b.data.numel(), buf.numel())

    def release(self, buf, cuda_event=None):
        with self.lock:
            b = self.blocks.get(buf.data_ptr())
            if not b or b.view is not buf:
                raise ValueError("unknown or already released buffer")
            b.view, b.event = None, cuda_event
            self.blocks.move_to_end(buf.data_ptr())
            self._trim(0)
            return True

    def attach_peer_shm(self, shm_name, capacity):
        with self.lock:
            if shm_name not in self.peers:
                while len(self.peers) >= self.peer_limit:
                    self.peers.popitem(last=False)[1].close(False)
                opts = {"track": False} if sys.version_info >= (3, 13) else {}
                shm = SharedMemory(name=shm_name, **opts)
                try:
                    self.peers[shm_name] = self._map(shm, capacity)
                except Exception:
                    shm.close()
                    raise
            self.peers.move_to_end(shm_name)
            return self.peers[shm_name].data

    def guard_peer(self, name, event):
        with self.lock:
            self.peers[name].event = event

    def stats(self):
        with self.lock:
            return dict(
                self.counters,
                in_use=sum(b.busy for b in self.blocks.values()),
                reserved_bytes=sum(b.data.numel() for b in self.blocks.values()),
                peer_shm_cached=len(self.peers),
                registered=sum(b.registered for b in self.blocks.values()),
            )

    def close_all(self):
        with self.lock:
            for table in (self.peers, self.blocks):
                while table:
                    table.popitem()[1].close(table is self.blocks)


class TensorPacker:
    """JSON paths, shapes and dtypes with a single dense, unpadded byte payload."""

    types = {str(t).split(".")[-1]: t for t in (torch.bfloat16, torch.float16, torch.float32)}

    @classmethod
    def pack(cls, package):
        meta, parts = [], []

        def visit(obj, path):
            if isinstance(obj, dict) and obj:
                for key, value in obj.items():
                    if not isinstance(key, str):
                        raise TypeError("tensor keys must be strings")
                    visit(value, [*path, key])
            elif path and isinstance(obj, torch.Tensor) and obj.dtype in cls.types.values():
                meta.append([path, list(obj.shape), str(obj.dtype).split(".")[-1]])
                parts.append(obj.detach().contiguous().reshape(-1).view(torch.uint8))
            else:
                raise TypeError(f"expected nonempty nested tensor dict at {path}")

        visit(package, [])
        return meta, parts[0] if len(parts) == 1 else torch.cat(parts)

    @classmethod
    def nbytes(cls, meta):
        return sum(math.prod(shape) * cls.types[kind].itemsize for _, shape, kind in meta)

    @classmethod
    def unpack(cls, meta, flat):
        if flat.dtype != torch.uint8 or flat.ndim != 1 or flat.numel() != cls.nbytes(meta):
            raise ValueError("invalid packed buffer")
        out, pos = {}, 0
        for path, shape, kind in meta:
            parent = out
            for k in path[:-1]:
                parent = parent.setdefault(k, {})
            dtype = cls.types[kind]
            end = pos + math.prod(shape) * dtype.itemsize
            # A float may start at a two-byte offset after an odd BF16 tensor.
            parent[path[-1]] = flat[pos:end].clone().view(dtype).reshape(shape)
            pos = end
        return out


def _header(value, leader, group, device):
    header = [value]
    if dist.get_world_size(group) > 1:
        dist.broadcast_object_list(header, src=leader, group=group, device=device)
    if header[0].get("error"):
        raise RuntimeError(header[0]["error"])
    return header[0]


def _event(device, timing=False):
    if device.type == "cuda":
        event = torch.cuda.Event(enable_timing=timing)
        event.record(torch.cuda.current_stream(device))
        return event


def parallel_h2d_broadcast_packed_buffer(
    metadata,
    packed_cpu_buffer,
    *,
    consumer_leader,
    consumer_group,
    target_device,
    host_mem_pool,
    same_node=True,
    enable_parallel_h2d=True,
    min_parallel_bytes=4 << 20,
    error=None,
):
    """Return metadata, owned device bytes, DMA completion fence and parallel mode."""
    device = torch.device(target_device)
    leader = dist.get_rank() == consumer_leader
    k = dist.get_world_size(consumer_group)
    desc = None
    if (
        leader
        and not error
        and same_node
        and enable_parallel_h2d
        and k > 1
        and packed_cpu_buffer.numel() >= min_parallel_bytes
    ):
        desc = host_mem_pool.get_shm_descriptor(packed_cpu_buffer)
    header = _header(dict(meta=metadata, desc=desc, error=error), consumer_leader, consumer_group, device)
    meta, desc = header["meta"], header["desc"]
    n = TensorPacker.nbytes(meta)
    if desc:
        name, capacity, _ = desc
        src = packed_cpu_buffer
        if not leader:
            try:
                src = host_mem_pool.attach_peer_shm(name, capacity)
            except (OSError, RuntimeError, ValueError, AttributeError):
                src = None
        # Different IPC namespaces or registration failure require a common fallback.
        ok = torch.tensor([int(src is not None)], device=device, dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=consumer_group)
        if ok.item():
            chunk = (n + k - 1) // k
            start = dist.get_rank(consumer_group) * chunk
            size = max(0, min(chunk, n - start))
            local = torch.zeros(chunk, dtype=torch.uint8, device=device)
            if size:
                local[:size].copy_(src[start : start + size], non_blocking=True)
            out = torch.empty(k * chunk, dtype=torch.uint8, device=device)
            dist.all_gather_into_tensor(out, local, group=consumer_group)
            done = _event(device)
            if not leader:
                host_mem_pool.guard_peer(name, done)
            return meta, out[:n], done, True
    out = torch.empty(n, dtype=torch.uint8, device=device)
    if leader:
        out.copy_(packed_cpu_buffer, non_blocking=True)
    done = _event(device)
    if k > 1:
        dist.broadcast(out, src=consumer_leader, group=consumer_group)
    return meta, out, done, False


@dataclass(frozen=True)
class _Edge:
    name: str
    source: str
    leader: int
    overlap: bool
    subset: bool
    tag: int


def _routing(tasks, hosts, multi):
    producers = {t["name"]: min(t["gpus"]) for t in tasks if t["args"]["task_type"] == "VAE"}
    ranks = {t["name"]: set(t["gpus"]) for t in tasks}
    edges, getters = {}, {s: [] for s in producers}
    for i, t in enumerate(tasks):
        if t["args"]["task_type"].upper() != "DIT":
            continue
        name, source = t["name"], t["args"]["data_source_task"]
        common = ranks[source] & ranks[name]
        leader = min(common or ranks[name])
        edges[name] = _Edge(name, source, leader, bool(common), common == ranks[name], 1000 + 8 * i)
        if not common:
            getters[source].append(leader)
    loads, brokers = Counter(), {}
    for source, publisher in sorted(producers.items()):
        node = hosts[publisher]
        nodes = [hosts[g] for g in getters[source]]

        def score(rank, node=node, nodes=nodes):
            host = hosts[rank]
            return (
                int(host != node) + sum(host != x for x in nodes),
                int(host == node and host not in nodes),
                loads[rank],
                rank,
            )

        candidates = {hosts.index(x) for x in [node, *nodes]} if multi else {0}
        broker = min(candidates, key=score)
        brokers[source] = broker
        if nodes:
            loads[broker] += 1
    return producers, brokers, edges, {s: len(v) for s, v in getters.items()}


class MultiBrokerRuntime:
    """A reusable service group with bounded waits and iteration-scoped futures."""

    def __init__(
        self,
        device="cpu",
        *,
        hosts=None,
        groups=None,
        multi_broker=True,
        parallel_h2d=True,
        prefetch=True,
        lookahead=2,
        max_inflight=1,
        min_parallel_bytes=4 << 20,
        timeout=120.0,
        pool_bytes=16 << 30,
        pool_enabled=True,
        prefetch_timeout=None,
    ):
        self.device = torch.device(device)
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        if (
            timeout <= 0
            or max_inflight < 1
            or lookahead < 0
            or (hosts is not None and len(hosts) != self.world)
        ):
            raise ValueError("invalid service timeout, prefetch limits or topology")
        self.timeout = timeout
        self.prefetch_timeout = prefetch_timeout or timeout
        # Leave time for a negative reply after the broker's application timeout.
        self.cpu_service_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=timeout + 10))
        if hosts is None:
            hosts = [None] * self.world
            dist.all_gather_object(hosts, socket.gethostname(), group=self.cpu_service_group)
        self.hosts, self.groups = list(hosts), groups if groups is not None else {}
        self.owned = []
        self.multi, self.parallel, self.prefetch = multi_broker, parallel_h2d, prefetch
        self.lookahead, self.limit, self.minimum = lookahead, max_inflight, min_parallel_bytes
        self.pool = PinnedHostMemPool(
            pool_bytes, enable_shm=parallel_h2d, pin=self.device.type == "cuda", enabled=pool_enabled
        )
        self.publish_stream = torch.cuda.Stream(device=self.device) if self.device.type == "cuda" else None
        self.lock = threading.RLock()
        self.publisher = ThreadPoolExecutor(1, "publisher", initializer=self._bind_device)
        self.prefetcher = ThreadPoolExecutor(max_inflight, "prefetch", initializer=self._bind_device)
        self.listeners = ThreadPoolExecutor(2, "broker-listener")
        self.jobs = []
        self.active = False

    def _bind_device(self):
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

    def _add(self, key, value=1):
        with self.lock:
            self.metrics[key] += value

    def begin_iteration(self, tasks):
        if self.active:
            raise RuntimeError("previous iteration still active")
        self.metrics = dict.fromkeys(
            (
                "local_cache_hits",
                "local_broker_hits",
                "remote_get_count",
                "remote_publish_count",
                "prefetch_hits",
                "parallel_h2d_count",
                "bytes_transferred",
                "publish_ms",
                "get_wait_ms",
                "h2d_ms",
                "cache_broadcast_ms",
            ),
            0,
        )
        self.tasks = {t["name"]: t for t in tasks}
        self.producers, self.brokers, self.edges, self.expected_getters = _routing(
            tasks, self.hosts, self.multi
        )
        self.tags = {t["name"]: 1000 + 8 * i for i, t in enumerate(tasks)}
        self.remaining = self.expected_getters.copy()
        self.store = {s: Future() for s, b in self.brokers.items() if b == self.rank and self.remaining[s]}
        self.cached, self.prefetched, self.timings, self.events = {}, {}, [], {}
        self.consumed, self.published = set(), set()
        self.cache_users = Counter(
            e.source
            for e in self.edges.values()
            if e.overlap and (e.leader == self.rank or (e.subset and self.rank in self.tasks[e.name]["gpus"]))
        )
        for key in sorted({tuple(t["gpus"]) for t in tasks if t["name"] in self.edges}):
            if len(key) > 1 and key not in self.groups:
                pg = dist.new_group(list(key), timeout=timedelta(seconds=self.timeout))
                self.groups[key] = pg
                if self.rank in key:
                    self.owned.append(pg)
        pubs = {self.tags[s]: (s, self.producers[s]) for s in self.store if self.producers[s] != self.rank}
        gets = {
            e.tag: (e.source, e.leader)
            for e in self.edges.values()
            if not e.overlap and e.source in self.store and e.leader != self.rank
        }
        self.active = True
        # No GET waiting for data can starve another GET or the PUBLISH receiver.
        self.handlers = ThreadPoolExecutor(
            max(1, len(gets) + len(pubs)), "broker-handler", initializer=self._bind_device
        )
        for opcode, pending in ((101, pubs), (102, gets)):
            if pending:
                self.jobs.append(self.listeners.submit(self._listen, opcode, pending))

    def _send(self, tensor, dst, tag):
        dist.send(tensor, dst=dst, group=self.cpu_service_group, tag=tag)

    def _recv(self, tensor, src, tag):
        return dist.recv(tensor, src=src, group=self.cpu_service_group, tag=tag)

    def _send_frame(self, dst, tag, meta=None, buf=None, error=None):
        raw = json.dumps(meta if error is None else str(error)[:4096]).encode()
        self._send(torch.tensor([len(raw) if error is None else -len(raw)]), dst, tag)
        self._send(torch.frombuffer(bytearray(raw), dtype=torch.uint8), dst, tag + 1)
        if error is None:
            self._send(buf, dst, tag + 2)
            self._add("bytes_transferred", buf.numel())

    def _recv_frame(self, src, tag):
        size = torch.empty(1, dtype=torch.long)
        self._recv(size, src, tag)
        n = size.item()
        if not 0 < abs(n) <= 1 << 20:
            raise ValueError("invalid broker frame length")
        raw = torch.empty(abs(n), dtype=torch.uint8)
        self._recv(raw, src, tag + 1)
        meta = json.loads(bytes(raw.tolist()))
        if n < 0:
            raise RuntimeError(f"broker error from rank {src}: {meta}")
        buf = self.pool.alloc(TensorPacker.nbytes(meta))
        try:
            self._recv(buf, src, tag + 2)
            return meta, buf
        except Exception:
            self.pool.release(buf)
            raise

    def _listen(self, opcode, pending):
        while pending:
            control = torch.empty(1, dtype=torch.long)
            sender = self._recv(control, None, opcode)
            tag = control.item()
            source, expected = pending.pop(tag)
            if sender != expected:
                raise RuntimeError(f"unexpected sender {sender} for {source}")
            handler = self._accept if opcode == 101 else self._serve
            job = self.handlers.submit(handler, source, sender, tag)
            with self.lock:
                self.jobs.append(job)

    def _accept(self, source, sender, tag):
        try:
            frame = self._recv_frame(sender, tag)
        except Exception as exc:
            self.store[source].set_exception(exc)
        else:
            self.store[source].set_result(frame)

    def _lookup(self, source):
        try:
            return self.store[source].result(timeout=self.timeout)
        except TimeoutError as exc:
            raise RuntimeError(f"publication timeout for {source}") from exc

    def _release_ref(self, source, event=None):
        with self.lock:
            self.remaining[source] -= 1
            if event is not None:
                self.events[source] = event
            if self.remaining[source] == 0:
                _, buf = self.store.pop(source).result()
                self.pool.release(buf, self.events.pop(source, None))

    def _serve(self, source, dst, tag):
        try:
            meta, buf = self._lookup(source)
        except Exception as exc:
            self._send_frame(dst, tag, error=f"{source}: {exc}")
            return
        try:
            self._send_frame(dst, tag, meta, buf)
        finally:
            self._release_ref(source)

    def _publish(self, source, package, ready):
        start = time.perf_counter()
        broker, tag = self.brokers[source], self.tags[source]
        buf = None
        try:
            try:
                with torch.cuda.stream(self.publish_stream) if ready is not None else nullcontext():
                    if ready is not None:
                        self.publish_stream.wait_event(ready)
                    meta, flat = TensorPacker.pack(package)
                    buf = self.pool.alloc(flat.numel())
                    buf.copy_(flat, non_blocking=True)
                    if ready is not None:
                        self.publish_stream.synchronize()
            except Exception as exc:
                if broker == self.rank:
                    self.store[source].set_exception(exc)
                else:
                    self._send(torch.tensor([tag]), broker, 101)
                    self._send_frame(broker, tag, error=f"{source}: {exc}")
                raise
            if broker == self.rank:
                self.store[source].set_result((meta, buf))
                buf = None
            else:
                self._send(torch.tensor([tag]), broker, 101)
                self._send_frame(broker, tag, meta, buf)
                self._add("remote_publish_count")
        finally:
            if buf is not None:
                self.pool.release(buf)
            self._add("publish_ms", (time.perf_counter() - start) * 1000)

    def publish_task(self, task_name, package):
        if task_name in self.published or self.rank not in self.tasks[task_name]["gpus"]:
            raise ValueError(f"invalid publication {task_name}")
        self.published.add(task_name)
        if self.cache_users[task_name]:
            self.cached[task_name] = package
        # No staging allocation or publication for a zero-getter source.
        if self.producers[task_name] == self.rank and self.expected_getters[task_name]:
            self.jobs.append(self.publisher.submit(self._publish, task_name, package, _event(self.device)))

    def _remote(self, edge):
        broker = self.brokers[edge.source]
        self._send(torch.tensor([edge.tag]), broker, 102)
        self._add("remote_get_count")
        return self._recv_frame(broker, edge.tag)

    def schedule_prefetch(self, upcoming):
        if not self.prefetch:
            return
        for task in upcoming[: self.lookahead]:
            if len(self.prefetched) >= self.limit:
                break
            e = self.edges.get(task["name"])
            if (
                e
                and not e.overlap
                and e.leader == self.rank
                and self.brokers[e.source] != self.rank
                and e.name not in self.prefetched
                and e.name not in self.consumed
            ):
                self.prefetched[e.name] = self.prefetcher.submit(self._remote, e)

    def _cache_hit(self, edge, ranks, group):
        package = self.cached.get(edge.source)
        if edge.subset or edge.leader == self.rank:
            self.cache_users[edge.source] -= 1
            if not self.cache_users[edge.source]:
                self.cached.pop(edge.source, None)
            self._add("local_cache_hits")
        if edge.subset:
            if package is None:
                raise RuntimeError(f"missing cached {edge.source}")
            return package
        meta = flat = error = None
        if edge.leader == self.rank:
            try:
                meta, flat = TensorPacker.pack(package)
            except Exception as exc:
                error = str(exc)
        meta = _header(dict(meta=meta, error=error), edge.leader, group, self.device)["meta"]
        if flat is None:
            flat = torch.empty(TensorPacker.nbytes(meta), dtype=torch.uint8, device=self.device)
        dist.broadcast(flat, src=edge.leader, group=group)
        return TensorPacker.unpack(meta, flat)

    def get_dependency_data(self, source_task_name, task):
        edge = self.edges[task["name"]]
        if edge.source != source_task_name or edge.name in self.consumed:
            raise ValueError("wrong or duplicate dependency")
        self.consumed.add(edge.name)
        ranks = tuple(task["gpus"])
        group = self.groups[ranks] if len(ranks) > 1 else None
        if edge.overlap:
            start = time.perf_counter()
            result = self._cache_hit(edge, ranks, group)
            self._add("cache_broadcast_ms", (time.perf_counter() - start) * 1000)
            return result
        local = self.brokers[edge.source] == self.rank
        meta = buf = error = None
        if edge.leader == self.rank:
            start = time.perf_counter()
            try:
                if local:
                    meta, buf = self._lookup(edge.source)
                    self._add("local_broker_hits")
                elif edge.name in self.prefetched:
                    meta, buf = self.prefetched[edge.name].result(timeout=self.prefetch_timeout)
                    self.prefetched.pop(edge.name)
                    self._add("prefetch_hits")
                else:
                    meta, buf = self._remote(edge)
            except Exception as exc:
                error = f"GET {edge.source}: {exc!r}"
            self._add("get_wait_ms", (time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        begin = _event(self.device, True)
        done = None
        try:
            if len(ranks) == 1:
                if error:
                    raise RuntimeError(error)
                out = buf.to(self.device, non_blocking=True, copy=True)
                done = _event(self.device)
            else:
                meta, out, done, parallel = parallel_h2d_broadcast_packed_buffer(
                    meta,
                    buf,
                    consumer_leader=edge.leader,
                    consumer_group=group,
                    target_device=self.device,
                    host_mem_pool=self.pool,
                    same_node=len({self.hosts[r] for r in ranks}) == 1,
                    enable_parallel_h2d=self.parallel,
                    min_parallel_bytes=self.minimum,
                    error=error,
                )
                if parallel:
                    self._add("parallel_h2d_count")
            if begin is not None:
                self.timings.append((begin, _event(self.device, True)))
            else:
                self._add("h2d_ms", (time.perf_counter() - start) * 1000)
            return TensorPacker.unpack(meta, out)
        finally:
            if buf is not None:
                if local:
                    self._release_ref(edge.source, done)
                else:
                    self.pool.release(buf, done)

    def end_iteration(self):
        # Listeners may append handlers while the initial batch is draining.
        deadline = time.monotonic() + self.timeout
        seen = 0
        while seen < len(self.jobs):
            jobs = self.jobs[seen:]
            seen += len(jobs)
            if wait(jobs, timeout=max(0, deadline - time.monotonic())).not_done:
                raise TimeoutError("broker service did not drain")
        self.handlers.shutdown()
        failures = [j.exception() for j in self.jobs if j.exception()]
        self.jobs.clear()
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
            self.metrics["h2d_ms"] = sum(a.elapsed_time(b) for a, b in self.timings)
        for future in self.prefetched.values():
            if not future.done():
                wait([future], timeout=self.timeout)
            if not future.done():
                raise TimeoutError("unconsumed prefetch did not drain")
            if not future.exception():
                self.pool.release(future.result()[1])
        for source, future in self.store.items():
            if future.done() and not future.exception():
                self.pool.release(future.result()[1], self.events.get(source))
        leftovers = list(self.store) + list(self.cached) + list(self.prefetched)
        self.cached.clear()
        self.prefetched.clear()
        self.store.clear()
        self.active = False
        self.metrics["pool_stats"] = self.pool.stats()
        if failures:
            raise RuntimeError(f"broker worker failed: {failures[0]}") from failures[0]
        if leftovers or self.metrics["pool_stats"]["in_use"]:
            raise RuntimeError(f"unconsumed broker data: {leftovers}")
        return self.metrics

    def close(self):
        try:
            if self.active:
                self.end_iteration()
        finally:
            for worker in (self.publisher, self.prefetcher, self.listeners, getattr(self, "handlers", None)):
                if worker:
                    worker.shutdown()
            self.pool.close_all()
            for pg in reversed(self.owned):
                dist.destroy_process_group(pg)
            dist.destroy_process_group(self.cpu_service_group)

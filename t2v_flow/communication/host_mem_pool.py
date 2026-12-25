"""Recycled page-locked host memory pool and intra-node parallel H2D transport.

This module eliminates two host-staging bottlenecks on the disjoint VAE->DiT
transfer path:
1. Pageable host allocations on D2H/Gloo/H2D: buffers are allocated once in
   size-aligned buckets, backed by POSIX shared memory when ``/dev/shm`` has
   headroom and page-locked via ``cudaHostRegister`` (or ``pin_memory=True`` on
   private fallback buffers), then recycled across iterations with optional
   CUDA-event completion guards so asynchronous DMA transfers never race with
   buffer reuse.
2. Single-PCIe-lane H2D upload on intra-node consumer groups: when all ranks in
   ``consumer_group`` reside on the same physical node and the leader's buffer
   lives in a pooled POSIX shared-memory segment, every rank in the consumer
   group attaches to that segment in place (zero extra host memcpy), uploads
   only its ``1/K`` byte slice over its own PCIe link in parallel, and
   reconstructs the full packed buffer via a single intra-node
   ``dist.all_gather_into_tensor`` collective over NVLink.
"""

from __future__ import annotations

import atexit
from collections import OrderedDict
from dataclasses import dataclass
from multiprocessing import shared_memory
import os
import threading
from typing import Any, Dict, List, Optional, Tuple
import uuid

import torch
import torch.distributed as dist


_DEFAULT_ALIGN_BYTES = 256 * 1024  # 256 KiB bucket alignment
_SHM_HEADROOM_BYTES = 64 * 1024 * 1024  # Keep at least 64 MiB free in /dev/shm
_MAX_PEER_SHM_CACHE = 64


def _storage_data_ptr(tensor: torch.Tensor) -> int:
    if hasattr(tensor, "untyped_storage"):
        return int(tensor.untyped_storage().data_ptr())
    return int(tensor.storage().data_ptr())


def _shm_has_capacity(required_bytes: int) -> bool:
    if os.name != "posix":
        return False
    shm_dir = "/dev/shm"
    if not os.path.isdir(shm_dir):
        return true_on_macos_posix_shm()
    try:
        st = os.statvfs(shm_dir)
        avail = int(st.f_bavail) * int(st.f_frsize)
        return avail > (required_bytes + _SHM_HEADROOM_BYTES)
    except OSError:
        return False


def true_on_macos_posix_shm() -> bool:
    # macOS supports POSIX shm_open without a /dev/shm mount directory.
    return os.uname().sysname.lower() == "darwin"


def _try_cuda_host_register(ptr: int, nbytes: int) -> bool:
    if nbytes <= 0 or not torch.cuda.is_available():
        return False
    try:
        cudart = torch.cuda.cudart()
        if cudart is None or not hasattr(cudart, "cudaHostRegister"):
            return False
        # cudaHostRegisterPortable (0x01) makes the pinned mapping visible to
        # all CUDA contexts within the process.
        err = cudart.cudaHostRegister(int(ptr), int(nbytes), 1)
        return err == 0
    except Exception:
        return False


def _try_cuda_host_unregister(ptr: int) -> None:
    if ptr == 0 or not torch.cuda.is_available():
        return
    try:
        cudart = torch.cuda.cudart()
        if cudart is not None and hasattr(cudart, "cudaHostUnregister"):
            cudart.cudaHostUnregister(int(ptr))
    except Exception:
        pass


@dataclass
class _OwnedBufferEntry:
    base_tensor: torch.Tensor
    capacity: int
    pinned: bool
    cuda_registered: bool
    shm: Optional[shared_memory.SharedMemory] = None
    shm_name: Optional[str] = None
    pending_event: Optional[Any] = None


@dataclass
class _PeerShmAttachment:
    shm: shared_memory.SharedMemory
    tensor: torch.Tensor
    capacity: int
    cuda_registered: bool


class PinnedHostMemPool:
    """Thread-safe size-bucketed pool of page-locked (and optionally POSIX
    shared-memory-backed) ``torch.uint8`` CPU buffers."""

    def __init__(
        self,
        enabled: bool = True,
        enable_shm: bool = True,
        max_pinned_bytes: int = 16 * (1 << 30),
        align_bytes: int = _DEFAULT_ALIGN_BYTES,
    ) -> None:
        self.enabled = bool(enabled)
        self.enable_shm = bool(enable_shm)
        self.max_pinned_bytes = max(int(max_pinned_bytes), 64 * (1 << 20))
        self.align_bytes = max(int(align_bytes), 4096)

        self._lock = threading.Lock()
        self._owned: Dict[int, _OwnedBufferEntry] = {}
        self._in_use: set[int] = set()
        self._free: Dict[int, List[_OwnedBufferEntry]] = {}
        self._peer_shm_cache: "OrderedDict[str, _PeerShmAttachment]" = OrderedDict()
        self._seq = 0
        self._closed = False

        self.allocated_bytes = 0
        self.free_bytes = 0
        self.alloc_hits = 0
        self.alloc_misses = 0

        atexit.register(self.close_all)

    def _align_capacity(self, nbytes: int) -> int:
        if nbytes <= 0:
            return 0
        rem = nbytes % self.align_bytes
        return nbytes if rem == 0 else (nbytes + self.align_bytes - rem)

    def _destroy_entry_locked(self, entry: _OwnedBufferEntry) -> None:
        ptr = _storage_data_ptr(entry.base_tensor)
        self._owned.pop(ptr, None)
        self._in_use.discard(ptr)
        self.allocated_bytes = max(0, self.allocated_bytes - entry.capacity)

        if entry.pending_event is not None:
            try:
                entry.pending_event.synchronize()
            except Exception:
                pass
            entry.pending_event = None

        if entry.cuda_registered:
            _try_cuda_host_unregister(ptr)
            entry.cuda_registered = False

        # Drop tensor view over shm.buf before closing the SharedMemory handle.
        entry.base_tensor = torch.empty(0, dtype=torch.uint8)
        if entry.shm is not None:
            try:
                entry.shm.close()
            except Exception:
                pass
            try:
                entry.shm.unlink()
            except Exception:
                pass
            entry.shm = None

    def _evict_free_until_fits_locked(self, needed_bytes: int) -> None:
        if self.allocated_bytes + needed_bytes <= self.max_pinned_bytes:
            return
        # Evict largest unused buckets first to reclaim host memory quickly.
        for cap in sorted(list(self._free.keys()), reverse=True):
            bucket = self._free.get(cap)
            while bucket and (self.allocated_bytes + needed_bytes > self.max_pinned_bytes):
                victim = bucket.pop()
                self.free_bytes = max(0, self.free_bytes - victim.capacity)
                self._destroy_entry_locked(victim)
            if not bucket:
                self._free.pop(cap, None)
            if self.allocated_bytes + needed_bytes <= self.max_pinned_bytes:
                break

    def _create_entry_locked(self, capacity: int) -> _OwnedBufferEntry:
        self._evict_free_until_fits_locked(capacity)

        if self.enable_shm and _shm_has_capacity(capacity):
            self._seq += 1
            shm_name = f"arachne_{os.getpid()}_{self._seq}_{uuid.uuid4().hex[:6]}"
            shm_obj = None
            try:
                shm_obj = shared_memory.SharedMemory(
                    name=shm_name, create=True, size=capacity
                )
                base_tensor = torch.frombuffer(shm_obj.buf, dtype=torch.uint8, count=capacity)
                ptr = _storage_data_ptr(base_tensor)
                cuda_reg = _try_cuda_host_register(ptr, capacity) if self.enabled else False
                entry = _OwnedBufferEntry(
                    base_tensor=base_tensor,
                    capacity=capacity,
                    pinned=cuda_reg,
                    cuda_registered=cuda_reg,
                    shm=shm_obj,
                    shm_name=shm_name,
                )
                self._owned[ptr] = entry
                self.allocated_bytes += capacity
                return entry
            except Exception:
                if shm_obj is not None:
                    try:
                        shm_obj.close()
                    except Exception:
                        pass
                    try:
                        shm_obj.unlink()
                    except Exception:
                        pass

        # Fallback: private process memory (page-locked when CUDA is available).
        pinned = False
        if self.enabled and torch.cuda.is_available():
            try:
                base_tensor = torch.empty(
                    capacity, dtype=torch.uint8, device="cpu", pin_memory=True
                )
                pinned = True
            except Exception:
                base_tensor = torch.empty(capacity, dtype=torch.uint8, device="cpu")
        else:
            base_tensor = torch.empty(capacity, dtype=torch.uint8, device="cpu")

        ptr = _storage_data_ptr(base_tensor)
        entry = _OwnedBufferEntry(
            base_tensor=base_tensor,
            capacity=capacity,
            pinned=pinned,
            cuda_registered=False,
            shm=None,
            shm_name=None,
        )
        self._owned[ptr] = entry
        self.allocated_bytes += capacity
        return entry

    def alloc(self, nbytes: int) -> torch.Tensor:
        """Return a contiguous 1-D ``torch.uint8`` CPU tensor of length ``nbytes``."""
        nbytes = int(nbytes)
        if nbytes <= 0:
            return torch.empty(0, dtype=torch.uint8, device="cpu")

        if not self.enabled and not self.enable_shm:
            return torch.empty(nbytes, dtype=torch.uint8, device="cpu")

        capacity = self._align_capacity(nbytes)
        pending_event = None

        with self._lock:
            if self._closed:
                return torch.empty(nbytes, dtype=torch.uint8, device="cpu")

            entry: Optional[_OwnedBufferEntry] = None
            exact_bucket = self._free.get(capacity)
            if exact_bucket:
                entry = exact_bucket.pop()
                if not exact_bucket:
                    self._free.pop(capacity, None)
            else:
                # Best-fit reuse within 1.25x capacity to handle minor metadata drift.
                max_fit = int(capacity * 1.25)
                for cand_cap in sorted(self._free.keys()):
                    if capacity <= cand_cap <= max_fit and self._free[cand_cap]:
                        entry = self._free[cand_cap].pop()
                        if not self._free[cand_cap]:
                            self._free.pop(cand_cap, None)
                        break

            if entry is not None:
                self.free_bytes = max(0, self.free_bytes - entry.capacity)
                self.alloc_hits += 1
                pending_event = entry.pending_event
                entry.pending_event = None
            else:
                self.alloc_misses += 1
                entry = self._create_entry_locked(capacity)

            ptr = _storage_data_ptr(entry.base_tensor)
            self._in_use.add(ptr)
            view = entry.base_tensor.narrow(0, 0, nbytes)

        # Synchronize outside the pool lock if a prior async DMA was still using
        # this buffer when it was released.
        if pending_event is not None:
            try:
                if not pending_event.query():
                    pending_event.synchronize()
            except Exception:
                pass

        return view

    def get_shm_descriptor(self, buf: torch.Tensor) -> Optional[Tuple[str, int, int]]:
        """If ``buf`` is backed by a pooled POSIX SharedMemory segment at offset 0,
        return ``(shm_name, capacity, nbytes)``; otherwise return ``None``."""
        if buf is None or buf.numel() == 0:
            return None
        ptr = _storage_data_ptr(buf)
        with self._lock:
            entry = self._owned.get(ptr)
            if entry is None or entry.shm_name is None:
                return None
            if int(buf.storage_offset()) != 0:
                return None
            return (entry.shm_name, entry.capacity, int(buf.numel()))

    def release(self, buf: Optional[torch.Tensor], cuda_event: Optional[Any] = None) -> bool:
        """Recycle a pool-owned buffer (or narrow view of it) back to the free list.
        Safe to call on non-pool tensors (no-op returning False) and idempotent
        against duplicate releases."""
        if buf is None or not isinstance(buf, torch.Tensor) or buf.numel() == 0:
            return False
        ptr = _storage_data_ptr(buf)
        with self._lock:
            if self._closed:
                return False
            entry = self._owned.get(ptr)
            if entry is None or ptr not in self._in_use:
                return False
            self._in_use.discard(ptr)
            entry.pending_event = cuda_event
            self._free.setdefault(entry.capacity, []).append(entry)
            self.free_bytes += entry.capacity
            return True

    def attach_peer_shm(self, shm_name: str, capacity: int) -> torch.Tensor:
        """Attach to an intra-node peer's POSIX SharedMemory segment and cache
        the page-locked tensor view so repeated iterations incur zero syscalls."""
        with self._lock:
            cached = self._peer_shm_cache.get(shm_name)
            if cached is not None and cached.capacity >= capacity:
                self._peer_shm_cache.move_to_end(shm_name)
                return cached.tensor

            if cached is not None:
                self._close_peer_attachment_locked(shm_name, cached)

            while len(self._peer_shm_cache) >= _MAX_PEER_SHM_CACHE:
                old_name, old_att = next(iter(self._peer_shm_cache.items()))
                self._close_peer_attachment_locked(old_name, old_att)

            shm_obj = shared_memory.SharedMemory(name=shm_name, create=False)
            mapped_len = min(int(capacity), len(shm_obj.buf))
            tensor = torch.frombuffer(shm_obj.buf, dtype=torch.uint8, count=mapped_len)
            ptr = _storage_data_ptr(tensor)
            cuda_reg = _try_cuda_host_register(ptr, mapped_len) if self.enabled else False
            att = _PeerShmAttachment(
                shm=shm_obj,
                tensor=tensor,
                capacity=mapped_len,
                cuda_registered=cuda_reg,
            )
            self._peer_shm_cache[shm_name] = att
            return tensor

    def _close_peer_attachment_locked(
        self, shm_name: str, att: _PeerShmAttachment
    ) -> None:
        self._peer_shm_cache.pop(shm_name, None)
        ptr = _storage_data_ptr(att.tensor)
        if att.cuda_registered:
            _try_cuda_host_unregister(ptr)
            att.cuda_registered = False
        att.tensor = torch.empty(0, dtype=torch.uint8)
        try:
            att.shm.close()
        except Exception:
            pass

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "allocated_mb": self.allocated_bytes / (1 << 20),
                "free_mb": self.free_bytes / (1 << 20),
                "owned_buffers": len(self._owned),
                "in_use_buffers": len(self._in_use),
                "peer_shm_cached": len(self._peer_shm_cache),
                "alloc_hits": self.alloc_hits,
                "alloc_misses": self.alloc_misses,
            }

    def close_all(self) -> None:
        """Unregister and unlink all owned segments and close peer attachments."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for shm_name, att in list(self._peer_shm_cache.items()):
                self._close_peer_attachment_locked(shm_name, att)
            self._free.clear()
            self.free_bytes = 0
            for entry in list(self._owned.values()):
                self._destroy_entry_locked(entry)


_GLOBAL_POOL_LOCK = threading.Lock()
_GLOBAL_POOL: Optional[PinnedHostMemPool] = None


def get_shared_host_mem_pool() -> PinnedHostMemPool:
    global _GLOBAL_POOL
    if _GLOBAL_POOL is not None:
        return _GLOBAL_POOL
    with _GLOBAL_POOL_LOCK:
        if _GLOBAL_POOL is None:
            enabled = os.environ.get("ENABLE_PINNED_HOST_POOL", "1") == "1"
            enable_shm = os.environ.get("ENABLE_PARALLEL_H2D", "1") == "1"
            max_gb = max(0.5, float(os.environ.get("HOST_MEM_POOL_MAX_GB", "16.0")))
            _GLOBAL_POOL = PinnedHostMemPool(
                enabled=enabled,
                enable_shm=enable_shm,
                max_pinned_bytes=int(max_gb * (1 << 30)),
            )
    return _GLOBAL_POOL


def _are_ranks_same_node(
    ranks: List[int], rank_to_node_idx: Optional[Dict[int, int]]
) -> bool:
    if not ranks:
        return False
    if not rank_to_node_idx:
        return False
    nodes = set()
    for r in ranks:
        node = rank_to_node_idx.get(r)
        if node is None:
            return False
        nodes.add(node)
    return len(nodes) == 1


def parallel_h2d_broadcast_packed_buffer(
    *,
    is_leader: bool,
    consumer_leader: int,
    consumer_group: Any,
    consumer_gpus: List[int],
    metadata: Optional[list],
    packed_cpu_buffer: Optional[torch.Tensor],
    target_device: torch.device,
    host_mem_pool: PinnedHostMemPool,
    rank_to_node_idx: Optional[Dict[int, int]] = None,
    enable_parallel_h2d: bool = True,
    min_parallel_bytes: int = 4 * (1 << 20),
) -> Tuple[list, torch.Tensor, Optional[Any], Optional[torch.Tensor]]:
    """Distribute ``(metadata, packed_cpu_buffer)`` held on ``consumer_leader``
    to ``target_device`` across all ranks in ``consumer_group``.

    Returns ``(final_metadata, packed_device_buffer, dma_done_event, staged_shm_buf)``:
    - ``dma_done_event`` is a ``torch.cuda.Event`` recorded on ``consumer_leader``'s
      current CUDA stream after all local/peer DMA reads from host memory are
      causally complete (or ``None`` on CPU devices).
    - ``staged_shm_buf`` is non-None only if an external non-pooled buffer had
      to be staged into a pooled shared-memory buffer on ``consumer_leader``.
    """
    group_world = dist.get_world_size(consumer_group)
    same_node = _are_ranks_same_node(list(consumer_gpus), rank_to_node_idx)

    shm_desc: Optional[Tuple[str, int, int]] = None
    staged_shm_buf: Optional[torch.Tensor] = None

    if (
        is_leader
        and enable_parallel_h2d
        and group_world > 1
        and same_node
        and packed_cpu_buffer is not None
        and packed_cpu_buffer.numel() >= min_parallel_bytes
    ):
        shm_desc = host_mem_pool.get_shm_descriptor(packed_cpu_buffer)
        if shm_desc is None and host_mem_pool.enable_shm:
            cand = host_mem_pool.alloc(packed_cpu_buffer.numel())
            cand_desc = host_mem_pool.get_shm_descriptor(cand)
            if cand_desc is not None:
                cand.copy_(packed_cpu_buffer)
                staged_shm_buf = cand
                shm_desc = cand_desc
            else:
                host_mem_pool.release(cand)

    if is_leader:
        total_bytes = int(packed_cpu_buffer.numel()) if packed_cpu_buffer is not None else 0
        header = {
            "metadata": metadata,
            "mode": "parallel_shm" if shm_desc is not None else "broadcast",
            "shm_desc": shm_desc,
            "total_bytes": total_bytes,
        }
        obj_list = [header]
    else:
        obj_list = [None]

    dist.broadcast_object_list(obj_list, src=consumer_leader, group=consumer_group)
    header = obj_list[0]
    final_metadata = header["metadata"]
    mode = header["mode"]
    total_bytes = int(header["total_bytes"])

    if total_bytes <= 0:
        empty_dev = torch.empty(0, dtype=torch.uint8, device=target_device)
        return final_metadata, empty_dev, None, staged_shm_buf

    if mode == "parallel_shm":
        shm_name, shm_cap, nbytes = header["shm_desc"]
        group_rank = dist.get_rank(consumer_group)
        chunk = (nbytes + group_world - 1) // group_world
        start = min(group_rank * chunk, nbytes)
        end = min(start + chunk, nbytes)
        slice_len = end - start

        if is_leader:
            src_host = staged_shm_buf if staged_shm_buf is not None else packed_cpu_buffer
        else:
            try:
                src_host = host_mem_pool.attach_peer_shm(shm_name, shm_cap).narrow(0, 0, nbytes)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to attach intra-node shared memory '{shm_name}' on rank {dist.get_rank()}: {exc}"
                ) from exc

        padded_dev = torch.empty(chunk * group_world, dtype=torch.uint8, device=target_device)
        if target_device.type == "cuda":
            # Upload directly into this rank's slot for NCCL in-place all-gather.
            my_slot = padded_dev.narrow(0, group_rank * chunk, chunk)
            if slice_len > 0:
                my_slot.narrow(0, 0, slice_len).copy_(
                    src_host.narrow(0, start, slice_len), non_blocking=True
                )
            dist.all_gather_into_tensor(padded_dev, my_slot, group=consumer_group)
        else:
            # Non-CUDA backends (e.g. Gloo CPU tests) do not guarantee in-place aliasing.
            my_chunk = torch.zeros(chunk, dtype=torch.uint8, device=target_device)
            if slice_len > 0:
                my_chunk.narrow(0, 0, slice_len).copy_(src_host.narrow(0, start, slice_len))
            dist.all_gather_into_tensor(padded_dev, my_chunk, group=consumer_group)

        done_event = None
        if is_leader and target_device.type == "cuda":
            # By transitivity (H2D_r -> AllGather_r -> AllGather_leader), when
            # this event completes on consumer_leader's stream, all K ranks have
            # finished reading from the shared host buffer.
            done_event = torch.cuda.Event()
            done_event.record(torch.cuda.current_stream(target_device))

        return (
            final_metadata,
            padded_dev.narrow(0, 0, nbytes),
            done_event,
            staged_shm_buf,
        )

    # Standard single-leader H2D + intra-group broadcast fallback.
    done_event = None
    if is_leader:
        if target_device.type == "cuda":
            packed_dev = torch.empty(total_bytes, dtype=torch.uint8, device=target_device)
            packed_dev.copy_(packed_cpu_buffer, non_blocking=True)
            done_event = torch.cuda.Event()
            done_event.record(torch.cuda.current_stream(target_device))
        else:
            packed_dev = packed_cpu_buffer.to(target_device)
    else:
        packed_dev = torch.empty(total_bytes, dtype=torch.uint8, device=target_device)

    if group_world > 1:
        dist.broadcast(packed_dev, src=consumer_leader, group=consumer_group)

    return final_metadata, packed_dev, done_event, staged_shm_buf

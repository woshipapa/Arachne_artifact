"""Unit and multi-process distributed tests for PinnedHostMemPool,
intra-node parallel H2D transport, and Broker lifecycle hardening.

Run directly or via pytest / unittest:
    PYTHONPATH=.:./my_utils python -m unittest \
        t2v_flow.communication.tests.test_host_mem_pool_and_parallel_h2d -v
"""

from __future__ import annotations

from multiprocessing import shared_memory
import os
import shutil
import socket
import sys
import tempfile
import threading
import time
import types
from typing import Dict
import unittest
import yaml

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "my_utils")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from t2v_flow.communication.host_mem_pool import (  # noqa: E402
    PinnedHostMemPool,
    parallel_h2d_broadcast_packed_buffer,
)
from t2v_flow.executor.tensor_utils import TensorUtils  # noqa: E402


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _build_sample_package(seed_offset: int = 0) -> Dict[str, Dict[str, torch.Tensor]]:
    g = torch.Generator(device="cpu")
    g.manual_seed(1234 + seed_offset)
    # Odd shapes ensure total packed byte count is NOT divisible by world_size.
    return {
        "batch_dict": {
            "prompt_embeds": torch.randn((2, 17, 64), generator=g, dtype=torch.float16),
            "clip_text_embed": torch.randn((2, 33), generator=g, dtype=torch.bfloat16),
            "attn_mask": torch.ones((3, 5), dtype=torch.float16),
            "frame_indices": torch.arange(
                seed_offset, seed_offset + 19, dtype=torch.int64
            ),
        },
        "encoded_bundle": {
            "latents": torch.randn((1, 4, 7, 13, 11), generator=g, dtype=torch.float32),
        },
    }


def _assert_packages_equal(
    pkg_a: Dict[str, Dict[str, torch.Tensor]],
    pkg_b: Dict[str, Dict[str, torch.Tensor]],
) -> None:
    assert set(pkg_a.keys()) == set(pkg_b.keys()), (
        f"Outer keys mismatch: {set(pkg_a.keys())} vs {set(pkg_b.keys())}"
    )
    for outer_k in pkg_a:
        assert set(pkg_a[outer_k].keys()) == set(pkg_b[outer_k].keys()), (
            f"Inner keys mismatch under '{outer_k}'"
        )
        for inner_k in pkg_a[outer_k]:
            ta = pkg_a[outer_k][inner_k]
            tb = pkg_b[outer_k][inner_k]
            assert ta.dtype == tb.dtype, f"Dtype mismatch for {outer_k}.{inner_k}"
            assert ta.shape == tb.shape, f"Shape mismatch for {outer_k}.{inner_k}"
            assert torch.equal(ta.cpu(), tb.cpu()), (
                f"Value mismatch for {outer_k}.{inner_k}"
            )


class _FakeCudaEvent:
    def __init__(self) -> None:
        self.completed = False
        self.sync_calls = 0

    def query(self) -> bool:
        return self.completed

    def synchronize(self) -> None:
        self.sync_calls += 1
        self.completed = True


def _parallel_h2d_worker(rank: int, world_size: int, port: int) -> None:
    for p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "my_utils")):
        if p not in sys.path:
            sys.path.insert(0, p)

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    pool = PinnedHostMemPool(
        enabled=True,
        enable_shm=True,
        max_pinned_bytes=256 * (1 << 20),
        align_bytes=4096,
    )
    try:
        ref_pkg = _build_sample_package(seed_offset=10)
        ref_meta = TensorUtils._extract_metadata(ref_pkg)
        ref_packed = TensorUtils._pack_tensors_to_buffer(ref_pkg, ref_meta, "cpu")
        assert ref_packed.numel() % world_size != 0

        # 1) Full 4-rank intra-node group using default world group (group=None),
        #    exercising pooled POSIX SharedMemory + all_gather_into_tensor.
        same_node_map = {r: 0 for r in range(world_size)}
        leader_buf = None
        if rank == 0:
            leader_buf = pool.alloc(ref_packed.numel())
            leader_buf.copy_(ref_packed)
            assert pool.get_shm_descriptor(leader_buf) is not None

        final_meta, out_buf, done_ev, staged_buf = parallel_h2d_broadcast_packed_buffer(
            is_leader=(rank == 0),
            consumer_leader=0,
            consumer_group=None,
            consumer_gpus=list(range(world_size)),
            metadata=ref_meta if rank == 0 else None,
            packed_cpu_buffer=leader_buf,
            target_device=torch.device("cpu"),
            host_mem_pool=pool,
            rank_to_node_idx=same_node_map,
            enable_parallel_h2d=True,
            min_parallel_bytes=1024,
        )
        assert done_ev is None
        assert staged_buf is None
        unpacked = TensorUtils._unpack_buffer_to_package(out_buf, final_meta)
        _assert_packages_equal(ref_pkg, unpacked)
        if rank != 0:
            assert pool.stats()["peer_shm_cached"] == 1
        dist.barrier()
        if rank == 0:
            assert pool.release(leader_buf)
            assert pool.stats()["in_use_buffers"] == 0

        # 2) External non-pooled buffer staged automatically into SharedMemory.
        ext_pkg = _build_sample_package(seed_offset=20)
        ext_meta = TensorUtils._extract_metadata(ext_pkg)
        ext_packed = (
            TensorUtils._pack_tensors_to_buffer(ext_pkg, ext_meta, "cpu")
            if rank == 0
            else None
        )
        final_meta2, out_buf2, _, staged_buf2 = parallel_h2d_broadcast_packed_buffer(
            is_leader=(rank == 0),
            consumer_leader=0,
            consumer_group=None,
            consumer_gpus=list(range(world_size)),
            metadata=ext_meta if rank == 0 else None,
            packed_cpu_buffer=ext_packed,
            target_device=torch.device("cpu"),
            host_mem_pool=pool,
            rank_to_node_idx=same_node_map,
            enable_parallel_h2d=True,
            min_parallel_bytes=1024,
        )
        _assert_packages_equal(
            ext_pkg, TensorUtils._unpack_buffer_to_package(out_buf2, final_meta2)
        )
        dist.barrier()
        if rank == 0:
            assert staged_buf2 is not None
            assert pool.release(staged_buf2)
            assert pool.stats()["in_use_buffers"] == 0

        # 3) Non-power-of-two 3-rank subgroup [1, 2, 3] (sp=3).
        sub_ranks = [1, 2, 3]
        sub_pg = dist.new_group(ranks=sub_ranks, backend="gloo")
        sub_pkg = _build_sample_package(seed_offset=30)
        sub_meta = TensorUtils._extract_metadata(sub_pkg)
        sub_packed = TensorUtils._pack_tensors_to_buffer(sub_pkg, sub_meta, "cpu")
        if rank in sub_ranks:
            sub_leader_buf = None
            if rank == 1:
                sub_leader_buf = pool.alloc(sub_packed.numel())
                sub_leader_buf.copy_(sub_packed)
            fm3, ob3, _, sb3 = parallel_h2d_broadcast_packed_buffer(
                is_leader=(rank == 1),
                consumer_leader=1,
                consumer_group=sub_pg,
                consumer_gpus=sub_ranks,
                metadata=sub_meta if rank == 1 else None,
                packed_cpu_buffer=sub_leader_buf,
                target_device=torch.device("cpu"),
                host_mem_pool=pool,
                rank_to_node_idx=same_node_map,
                enable_parallel_h2d=True,
                min_parallel_bytes=1024,
            )
            assert sb3 is None
            _assert_packages_equal(
                sub_pkg, TensorUtils._unpack_buffer_to_package(ob3, fm3)
            )
            dist.barrier(group=sub_pg)
            if rank == 1:
                assert pool.release(sub_leader_buf)
                assert pool.stats()["in_use_buffers"] == 0
        dist.barrier()

        # 4) Cross-node topology fallback (ranks [0,1] on node 0, [2,3] on node 1)
        #    must fall back cleanly to single-leader broadcast without new ShM attaches.
        cross_node_map = {0: 0, 1: 0, 2: 1, 3: 1}
        cached_before = pool.stats()["peer_shm_cached"]
        cross_pkg = _build_sample_package(seed_offset=40)
        cross_meta = TensorUtils._extract_metadata(cross_pkg)
        cross_packed = TensorUtils._pack_tensors_to_buffer(cross_pkg, cross_meta, "cpu")
        cross_leader_buf = None
        if rank == 0:
            cross_leader_buf = pool.alloc(cross_packed.numel())
            cross_leader_buf.copy_(cross_packed)
        fm4, ob4, _, sb4 = parallel_h2d_broadcast_packed_buffer(
            is_leader=(rank == 0),
            consumer_leader=0,
            consumer_group=None,
            consumer_gpus=list(range(world_size)),
            metadata=cross_meta if rank == 0 else None,
            packed_cpu_buffer=cross_leader_buf,
            target_device=torch.device("cpu"),
            host_mem_pool=pool,
            rank_to_node_idx=cross_node_map,
            enable_parallel_h2d=True,
            min_parallel_bytes=1024,
        )
        assert sb4 is None
        assert pool.stats()["peer_shm_cached"] == cached_before
        _assert_packages_equal(
            cross_pkg, TensorUtils._unpack_buffer_to_package(ob4, fm4)
        )
        dist.barrier()
        if rank == 0:
            assert pool.release(cross_leader_buf)
            assert pool.stats()["in_use_buffers"] == 0
    finally:
        pool.close_all()
        dist.destroy_process_group()


def _ensure_cpu_test_stubs() -> None:
    try:
        import yunchang  # noqa: F401
    except ModuleNotFoundError:
        yc = types.ModuleType("yunchang")
        yc_comm = types.ModuleType("yunchang.comm")
        yc_a2a = types.ModuleType("yunchang.comm.all_to_all")
        yc_a2a.SeqAllToAll4D = object
        yc_comm.all_to_all = yc_a2a
        yc.comm = yc_comm
        sys.modules["yunchang"] = yc
        sys.modules["yunchang.comm"] = yc_comm
        sys.modules["yunchang.comm.all_to_all"] = yc_a2a

    try:
        import megatron.training  # noqa: F401
    except Exception:
        mt = types.ModuleType("megatron.training")
        mt.get_args = lambda: types.SimpleNamespace(distributed_timeout_minutes=2)
        mt.get_timers = lambda: None
        sys.modules["megatron.training"] = mt


def _handler_broker_e2e_worker(
    rank: int, world_size: int, port: int, tmp_dir: str
) -> None:
    for p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "my_utils")):
        if p not in sys.path:
            sys.path.insert(0, p)

    _ensure_cpu_test_stubs()

    os.environ["ENABLE_MULTI_BROKER"] = "0"
    os.environ["ENABLE_REMOTE_GET_PREFETCH"] = "1"
    os.environ["REMOTE_GET_PREFETCH_LOOKAHEAD"] = "3"
    os.environ["REMOTE_GET_PREFETCH_MAX_INFLIGHT"] = "2"
    os.environ["ENABLE_PINNED_HOST_POOL"] = "1"
    os.environ["ENABLE_PARALLEL_H2D"] = "1"
    os.environ["PARALLEL_H2D_MIN_MB"] = "0.001"
    os.environ["MODEL_TYPE"] = "hunyuan"

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )

    from megatron.core import mpu
    from t2v_flow.executor.DynamicForwardStepHandler import DynamicForwardStepHandler

    log_dir = os.path.join(tmp_dir, "handler_logs")
    plan_iter0 = os.path.join(tmp_dir, "schedule_0.yaml")
    plan_iter1 = os.path.join(tmp_dir, "schedule_1.yaml")

    handler = DynamicForwardStepHandler(log_dir=log_dir)
    handler.prepare_after_dist_initialized(log_dir=log_dir)
    try:
        # ------------------------------------------------------------------
        # Iteration 0:
        # - vae_a on [1] -> consumed by TWO disjoint DiT tasks (1-to-2):
        #     * dit_a_local on [0] (Broker as Consumer local store path)
        #     * dit_a_remote on [2, 3] (remote GET + parallel_shm H2D)
        # - vae_b on [3] -> consumed by dit_b on [1, 2] (prefetched remote GET
        #   with isolated reply_tag + parallel_shm H2D)
        # ------------------------------------------------------------------
        handler.update_and_setup_for_iteration(plan_iter0, curr_iter=0)
        pkg_a0 = _build_sample_package(seed_offset=100)
        pkg_b0 = _build_sample_package(seed_offset=200)

        for idx, task in enumerate(handler.my_tasks_for_this_iteration):
            handler.set_active_task_by_index(idx)
            cg = mpu._CUSTOM_GROUPS[frozenset(task.gpus)]
            with mpu.use_custom_group(cg):
                if task.task_type == "VAE":
                    payload = pkg_a0 if task.name == "vae_a" else pkg_b0
                    if rank == min(task.gpus):
                        handler.publish_queue.put((task.name, payload))
                elif task.task_type == "DiT":
                    got = handler._get_dependency_data(
                        consumer_task=task, consumer_group=cg
                    )
                    expected = (
                        pkg_a0 if task.data_source_task == "vae_a" else pkg_b0
                    )
                    _assert_packages_equal(expected, got)

        handler.publish_queue.join()
        if rank in handler.broker_ranks:
            handler.broker_publish_task_queue.join()
            handler.broker_get_task_queue.join()
            with handler.broker_lock:
                while handler._active_get_handlers > 0:
                    handler._all_get_handlers_done.wait(timeout=2.0)
        dist.barrier()

        # Verify reference-counted reclamation freed all pooled buffers after
        # both 1-to-2 consumers of vae_a and consumer of vae_b completed.
        if rank == 0:
            with handler.broker_lock:
                assert len(handler.central_data_store) == 0, (
                    f"Broker store not empty after iter 0: {list(handler.central_data_store.keys())}"
                )
        assert handler.host_mem_pool.stats()["in_use_buffers"] == 0, (
            f"Rank {rank} leaked in-use pool buffers after iter 0: {handler.host_mem_pool.stats()}"
        )

        # ------------------------------------------------------------------
        # Iteration 1:
        # Reuses task name 'vae_a' with NEW payload on [2] -> consumed by
        # dit_a_next on [0, 1], verifying clean iteration-boundary reset with
        # zero stale data or clear-vs-enqueue race.
        # ------------------------------------------------------------------
        handler.update_and_setup_for_iteration(plan_iter1, curr_iter=1)
        pkg_a1 = _build_sample_package(seed_offset=300)

        for idx, task in enumerate(handler.my_tasks_for_this_iteration):
            handler.set_active_task_by_index(idx)
            cg = mpu._CUSTOM_GROUPS[frozenset(task.gpus)]
            with mpu.use_custom_group(cg):
                if task.task_type == "VAE":
                    if rank == min(task.gpus):
                        handler.publish_queue.put((task.name, pkg_a1))
                elif task.task_type == "DiT":
                    got = handler._get_dependency_data(
                        consumer_task=task, consumer_group=cg
                    )
                    _assert_packages_equal(pkg_a1, got)

        handler.publish_queue.join()
        if rank in handler.broker_ranks:
            handler.broker_publish_task_queue.join()
            handler.broker_get_task_queue.join()
            with handler.broker_lock:
                while handler._active_get_handlers > 0:
                    handler._all_get_handlers_done.wait(timeout=2.0)
        dist.barrier()
        assert handler.host_mem_pool.stats()["in_use_buffers"] == 0
        if rank == 0:
            assert handler.host_mem_pool.stats()["alloc_hits"] >= 1
        if rank == 1:
            assert handler.host_mem_pool.stats()["peer_shm_cached"] >= 1
    finally:
        # Cleanly stop worker threads and release SharedMemory segments.
        handler.publish_queue.put(None)
        if handler._remote_get_prefetch_thread is not None:
            handler._remote_get_prefetch_queue.put(None)
        if rank in handler.broker_ranks:
            handler.broker_publish_task_queue.put(None)
            handler.broker_get_task_queue.put(None)
        handler.host_mem_pool.close_all()
        dist.destroy_process_group()


class TestHostMemPoolAndParallelH2D(unittest.TestCase):
    def test_pool_bucket_reuse_eviction_and_thread_safety(self) -> None:
        pool = PinnedHostMemPool(
            enabled=True,
            enable_shm=True,
            max_pinned_bytes=64 * (1 << 20),  # 64 MiB cap
            align_bytes=64 * 1024,            # 64 KiB alignment
        )
        shm_names_seen = []
        try:
            # 1) Exact and best-fit (<=1.25x) bucket reuse + SharedMemory attach.
            buf1 = pool.alloc(100 * 1024)  # aligns to 128 KiB
            self.assertEqual(buf1.numel(), 100 * 1024)
            desc = pool.get_shm_descriptor(buf1)
            self.assertIsNotNone(desc)
            shm_name, shm_cap, nbytes = desc
            shm_names_seen.append(shm_name)
            self.assertEqual(shm_cap, 128 * 1024)
            self.assertEqual(nbytes, 100 * 1024)

            buf1.copy_(torch.arange(100 * 1024, dtype=torch.int64).remainder(251).to(torch.uint8))
            peer_view = pool.attach_peer_shm(shm_name, shm_cap).narrow(0, 0, nbytes)
            self.assertTrue(torch.equal(buf1, peer_view))
            # Second attach hits LRU cache without re-opening shm.
            _ = pool.attach_peer_shm(shm_name, shm_cap)
            self.assertEqual(pool.stats()["peer_shm_cached"], 1)

            # 2) Deferred CUDA-event synchronization on buffer reuse & double-release idempotency.
            fake_ev = _FakeCudaEvent()
            self.assertTrue(pool.release(buf1, cuda_event=fake_ev))
            self.assertFalse(pool.release(buf1))
            self.assertFalse(pool.release(torch.empty(32, dtype=torch.uint8)))
            self.assertEqual(fake_ev.sync_calls, 0)

            # Best-fit reuse: 110 KiB aligns to 128 KiB -> exact bucket hit;
            # must synchronize fake_ev before handing the buffer back.
            buf1_reused = pool.alloc(110 * 1024)
            self.assertEqual(fake_ev.sync_calls, 1)
            self.assertEqual(pool.stats()["alloc_hits"], 1)
            self.assertTrue(pool.release(buf1_reused))

            # 1.25x best-fit reuse: allocate 320 KiB, release, then request 256 KiB
            # (320 <= 256 * 1.25 == 320 -> reuses 320 KiB bucket without new alloc).
            buf_320 = pool.alloc(320 * 1024)
            misses_before = pool.stats()["alloc_misses"]
            self.assertTrue(pool.release(buf_320))
            buf_256 = pool.alloc(256 * 1024)
            self.assertEqual(pool.stats()["alloc_misses"], misses_before)
            self.assertTrue(pool.release(buf_256))

            # 3) Cap eviction: 40 MiB released + 36 MiB requested under 64 MiB cap
            #    must evict the 40 MiB free entry so total allocated stays <= 64 MiB.
            big_a = pool.alloc(40 * (1 << 20))
            desc_a = pool.get_shm_descriptor(big_a)
            if desc_a is not None:
                shm_names_seen.append(desc_a[0])
            self.assertTrue(pool.release(big_a))
            big_b = pool.alloc(36 * (1 << 20))
            desc_b = pool.get_shm_descriptor(big_b)
            if desc_b is not None:
                shm_names_seen.append(desc_b[0])
            self.assertLessEqual(pool.allocated_bytes, pool.max_pinned_bytes)
            self.assertTrue(pool.release(big_b))

            # 4) Multi-threaded concurrent alloc / write / verify / release stress.
            errors = []

            def _thread_worker(tid: int) -> None:
                try:
                    for step in range(40):
                        sz = ((tid + 1) * 13 + step * 7) * 1024
                        b = pool.alloc(sz)
                        pattern = ((tid * 31 + step) % 251) + 1
                        b.fill_(pattern)
                        time.sleep(0.0005)
                        if int(b[0].item()) != pattern or int(b[-1].item()) != pattern:
                            errors.append(f"Thread {tid} step {step}: data race")
                        pool.release(b)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"Thread {tid}: {exc}")

            threads = [
                threading.Thread(target=_thread_worker, args=(i,)) for i in range(8)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            self.assertEqual(pool.stats()["in_use_buffers"], 0)
        finally:
            pool.close_all()

        # 5) Verify POSIX SharedMemory segments were unlinked on close_all().
        for name in set(shm_names_seen):
            with self.assertRaises(FileNotFoundError):
                s = shared_memory.SharedMemory(name=name, create=False)
                s.close()

    def test_parallel_h2d_intra_node_and_fallback_4proc(self) -> None:
        world_size = 4
        port = _find_free_port()
        mp.spawn(
            _parallel_h2d_worker,
            args=(world_size, port),
            nprocs=world_size,
            join=True,
        )

    def test_handler_broker_refcount_prefetch_and_iter_boundary_4proc(self) -> None:
        world_size = 4
        port = _find_free_port()
        tmp_dir = tempfile.mkdtemp(prefix="arachne_comm_test_")
        try:
            plan0 = {
                "tasks": [
                    {
                        "name": "vae_a",
                        "gpus": [1],
                        "dependencies": [],
                        "args": {"task_type": "VAE"},
                    },
                    {
                        "name": "vae_b",
                        "gpus": [3],
                        "dependencies": [],
                        "args": {"task_type": "VAE"},
                    },
                    {
                        "name": "dit_a_local",
                        "gpus": [0],
                        "dependencies": ["vae_a"],
                        "args": {"task_type": "DiT", "data_source_task": "vae_a"},
                    },
                    {
                        "name": "dit_a_remote",
                        "gpus": [2, 3],
                        "dependencies": ["vae_a"],
                        "args": {"task_type": "DiT", "data_source_task": "vae_a"},
                    },
                    {
                        "name": "dit_b",
                        "gpus": [1, 2],
                        "dependencies": ["vae_b"],
                        "args": {"task_type": "DiT", "data_source_task": "vae_b"},
                    },
                ]
            }
            plan1 = {
                "tasks": [
                    {
                        "name": "vae_a",
                        "gpus": [2],
                        "dependencies": [],
                        "args": {"task_type": "VAE"},
                    },
                    {
                        "name": "dit_a_next",
                        "gpus": [0, 1],
                        "dependencies": ["vae_a"],
                        "args": {"task_type": "DiT", "data_source_task": "vae_a"},
                    },
                    {
                        "name": "vae_idle_fill",
                        "gpus": [3],
                        "dependencies": [],
                        "args": {"task_type": "VAE"},
                    },
                ]
            }
            with open(os.path.join(tmp_dir, "schedule_0.yaml"), "w") as f0:
                yaml.safe_dump(plan0, f0)
            with open(os.path.join(tmp_dir, "schedule_1.yaml"), "w") as f1:
                yaml.safe_dump(plan1, f1)

            mp.spawn(
                _handler_broker_e2e_worker,
                args=(world_size, port, tmp_dir),
                nprocs=world_size,
                join=True,
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

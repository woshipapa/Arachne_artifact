# t2v_flow/communication

Shared communication utilities used by the execution runtime.

## Files
- inter_task_cache.py: Defines a global in-process cache for inter-task tensors and metadata.
- host_mem_pool.py: Thread-safe recycled page-locked host buffer pool (backed by POSIX shared memory when available) and intra-node multi-GPU parallel PCIe H2D upload + NVLink all-gather helper.
- __init__.py: Exports DATA_CACHE, PinnedHostMemPool, get_shared_host_mem_pool, and parallel_h2d_broadcast_packed_buffer.

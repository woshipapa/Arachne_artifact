# R102 Arachne dependency transport

**Scope** — Exploratory CPU verification, 2026-12-27. This is a PyTorch port of the Arachne data path on D46 replay. Native, L1, L2, L1+L2 and the separate R68 closed-loop schedule share `_replay`, one rank-checked transport policy and the same model and gradient code. The upstream handler itself does not run here.

## Correspondence

Upstream paths are relative to `t2v_flow/`. Handler ranges refer to `executor/DynamicForwardStepHandler.py`. Symbols live in `scripts/common/arachne_runtime_broker_r102.py` or `scripts/atc47/exec_arachne_upstream_flow_r102.py` under `papers/atc_clockstrider/`.

| Upstream | R102 | Behavior and differences |
|---|---|---|
| `communication/host_mem_pool.py` 40–431 | `PinnedHostMemPool`, `_Block` | Page-aligned best fit, free-buffer eviction, POSIX mappings, portable registration on owner and peer, bounded peer cache and DMA event guards. Tight shared memory or registration failure falls back to private pinned memory, then CPU memory. Only owners unlink. |
| `executor/tensor_utils.py` 16–128 | `TensorPacker` | JSON key paths, shapes and types plus contiguous uint8 payloads. BF16, FP16 and FP32 include noncontiguous inputs and unaligned mixed-dtype offsets. |
| `communication/host_mem_pool.py` 434–586 | `parallel_h2d_broadcast_packed_buffer` | Same-node eligible consumers upload padded 1/K chunks and reconstruct with `all_gather_into_tensor`. Peers agree on attachment success before selecting that collective. Small, cross-node or unavailable mappings use leader upload and broadcast. NCCL chooses the physical link. |
| Handler 226–418 | `_routing`, `begin_iteration` | Minimum rank per host. Minimize cross-node transfers, favor a consumer node, then balance load and break ties by rank. Derive routes from identical checked DAGs. Count disjoint consumer tasks individually, including mixed overlap and disjoint fan-out. |
| Handler 545–1081 | `_listen`, `_accept`, `_serve`, `_send_frame`, `_recv_frame`, `_publish`, `_release_ref` | Dedicated Gloo service group, independent PUBLISH and GET listeners, edge-specific tags, signed error lengths and concurrent handlers. The publisher waits on a producer event in `publish_stream` before D2H. Last reader releases the buffer. Zero getters skip allocation. |
| Handler 1082–1345 | `schedule_prefetch`, `_remote`, `get_dependency_data` | Default lookahead 2, one outstanding future. Synchronous GET on a miss. An in-flight GET has a bounded wait and no duplicate request. A leader propagates failures to its entire consumer group. |
| Handler 1416–1617 | `_groups`, `end_iteration`, `close` | The complete cell is available in advance. Sorted union and prewarmed NCCL groups replace future-YAML lookahead and LRU/LFU pruning. This retains the full group set for the cell. Drain listeners, handlers, publishers and prefetch work before recycling state or destroying groups. Keep collectives on the main thread. |
| Handler 1705–2050 | `_Dependencies`, `publish_task`, `_cache_hit`, `_check_latents`, `latent_tokens`, `_dit` | Producer subsets read locally. Partial overlaps broadcast from the lowest shared rank. Disjoint consumers use a broker. Only scheduling dependencies retain v4 completion tokens. |

## Model and measurement boundaries

The frozen D46 encoder still takes synthetic BF16 input. Each producer encodes its original temporal shard. R102 concatenates the actual 48-channel outputs in rank order, including shard padding. `encoder_shape` accounts for the conditional temporal convolution and three spatial strides. Each consumer checks shape, dtype, device and finiteness. Trilinear resampling and a fixed seed-2027 projection adapt these features to the full D46 token grid and hidden width. Only the final sequence shard needs tail padding. The pinned blocks run checkpointed forward/backward with D46 micro-gradient flushing or ATC48 CPU offload. Text conditioning remains synthetic. There is no trained patch adapter, DistributedOptimizer, Transformer Engine, Diffusers or DeepSpeed.

`_validate` pins R37, calls D46 preflight and checks the SP menu and all task widths. Ring fallback requires explicit opt-in. The 10 warmups and 50 measured iterations retain the exact attention-work check, Boost-only Native/L1, admission gates, progress logger and per-device H100 daemon unlock. R53 verifies post-reset CSVs for 8×H100 and 16×5090. A separately provisioned 16×H100 torchrun needs `--execute --world-size 16 --device-family h100`, node-local daemons and D46-compatible plans. The 16-rank contract still excludes Wan 1.3B. H100 rejects 2100 MHz and excludes it from feedback. No 16×H100 R53 site is configured.

`iterations[].ranks[].transport` separates cache and broker hits, GET and prefetch counts, parallel uploads, Gloo payload bytes sent, publisher time, leader wait, H2D/distribution, cache broadcast, producer gather and pool counters. Pool counters are cumulative snapshots. Overlapped durations cannot be summed to estimate wall time. Phase compute excludes the data handoff. Iteration time and energy include transport and drain. The three `--disable-*` switches apply to every arm. `_options` also reads upstream `ENABLE_*`, `REMOTE_GET_PREFETCH_*`, `BROKER_GET_WAIT_TIMEOUT`, `HOST_MEM_POOL_MAX_GB` and `PARALLEL_H2D_MIN_MB` settings.

## Exploratory CPU check

Question — Can the real Gloo protocol reconstruct and retire payloads, surface remote errors and preserve offline replay contracts? Run from the repository root with the local PyTorch 2.13 environment.

```sh
s=papers/atc_clockstrider/scripts
set -- "$s/common/arachne_runtime_broker_r102.py" "$s/atc47/exec_arachne_upstream_flow_r102.py" "$s/common/test_arachne_runtime_broker_r102.py"
ruff check --no-cache "$@" && python -m py_compile "$@" && python -m pytest -q -p no:cacheprovider "$3"
```

Ruff and compilation passed. All 12 tests passed, including spawned worlds of 2 and 4, simulated nodes, a missing publication, remote packing failure, shard assembly, a small gradient check, 16-worker CPU fixtures and isolated real Wan Stage 1 checks. The CPU collective exercises the chunk protocol. CUDA registration, PCIe, NCCL, hardware clocks, full model execution and site launch remain unverified. No hardware performance inference follows.

Local evidence in `/tmp/r102.dzaZLtqp/verify.log` has SHA-256 `9d14befcd45b6b8cf315e25fe21e1a27d9220ab126bc7e051980c3bb2998c0fd`. Source SHA-256 prefixes in command order are `0019fc191f62`, `97a7d29e1edc`, `0bb6ed25ba8b`.

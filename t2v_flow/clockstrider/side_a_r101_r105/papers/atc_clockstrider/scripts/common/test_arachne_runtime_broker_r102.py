"""Local CPU-only tests. No site launcher or accelerator initialization."""

from datetime import timedelta
import json
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
import subprocess
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = Path(__file__).resolve().parent
ATC = HERE.parent / "atc47"
sys.path[:0] = [str(HERE), str(ATC)]
from arachne_runtime_broker_r102 import MultiBrokerRuntime, PinnedHostMemPool, TensorPacker  # noqa: E402


def test_pool_best_fit_eviction_and_dma_guard():
    class Event:
        waited = False

        def synchronize(self):
            self.waited = True

    pool = PinnedHostMemPool(12288)
    peer = PinnedHostMemPool()
    try:
        large, small = pool.alloc(5000), pool.alloc(12)
        small.fill_(37)
        name, size, n = pool.get_shm_descriptor(small)
        assert torch.equal(peer.attach_peer_shm(name, size)[:n], small)
        event = Event()
        pool.release(large)
        pool.release(small, event)
        stale = small
        small = pool.alloc(4000)
        assert small.data_ptr() == stale.data_ptr() and event.waited
        with pytest.raises(ValueError):
            pool.release(stale)
        pool.release(small)
        new = pool.alloc(12000)
        assert pool.stats()["evictions"] == 2
        with pytest.raises(FileNotFoundError):
            SharedMemory(name=name)
        pool.release(new)
        with pytest.raises(ValueError):
            pool.release(new)
    finally:
        pool.close_all()
        peer.close_all()
    assert pool.stats()["reserved_bytes"] == peer.stats()["peer_shm_cached"] == 0


def test_shm_pressure(monkeypatch):
    import arachne_runtime_broker_r102 as runtime

    def full(**kwargs):
        raise OSError("out of shared memory")

    monkeypatch.setattr(runtime, "SharedMemory", full)
    pool = PinnedHostMemPool()
    buf = pool.alloc(100)
    assert pool.get_shm_descriptor(buf) is None and pool.stats()["fallbacks"] == 1
    pool.release(buf)
    pool.close_all()


def test_tensor_packer():
    package = {
        "latents": torch.arange(15).view(3, 5).T.bfloat16(),
        "ctx": {"scalar": torch.tensor(-0.0), "more": {"tokens": torch.randn(4).half()}},
    }
    meta, data = TensorPacker.pack(package)
    assert data.is_contiguous() and data.dtype == torch.uint8
    out = TensorPacker.unpack(json.loads(json.dumps(meta)), data)
    assert torch.equal(out["latents"], package["latents"])
    assert out["ctx"]["scalar"].shape == () and out["ctx"]["scalar"].signbit()
    assert torch.equal(out["ctx"]["more"]["tokens"], package["ctx"]["more"]["tokens"])
    assert torch.equal(TensorPacker.pack(out)[1], data)
    with pytest.raises(ValueError):
        TensorPacker.unpack(meta, data[:-1])


def _task(name, ranks, source=None):
    return dict(
        name=name, gpus=ranks, args=dict(task_type="DIT" if source else "VAE", data_source_task=source)
    )


def _payload(i):
    return {
        "latents": (torch.arange(35).reshape(1, 1, 5, 7) + i).bfloat16(),
        "nested": {"x": torch.tensor([3.25 + i])},
    }


def _check(out, i):
    expected = _payload(i)
    assert torch.equal(out["latents"], expected["latents"])
    assert torch.equal(out["nested"]["x"], expected["nested"]["x"])


def _exercise(rank, world, runtime):
    # A producer with both a cached user and multiple disjoint consumers.
    dest = 2 if world == 4 else 0
    other = world - 1 if world == 4 else 0
    tasks = [
        _task("vae", [1]),
        _task("hit", [1], "vae"),
        _task("get", [dest], "vae"),
        _task("again", [other], "vae"),
        _task("unused", [1]),
    ]
    if world == 4:
        tasks += [
            _task("parallel", [2, 3], "vae"),
            _task("partial", [0, 1], "vae"),
            _task("cross", [0, 3], "vae"),
        ]
    for i in range(2):
        runtime.begin_iteration(tasks)
        assert runtime.brokers["vae"] == dest
        assert runtime.expected_getters["unused"] == 0
        if rank == 1:
            runtime.publish_task("vae", _payload(i))
            runtime.publish_task("unused", _payload(i))
        if world == 4 and rank == 3:
            runtime.schedule_prefetch([tasks[3]])
        for task in tasks:
            if task["args"]["task_type"] == "DIT" and rank in task["gpus"]:
                _check(runtime.get_dependency_data("vae", task), i)
        stats = runtime.end_iteration()
        assert stats["pool_stats"]["in_use"] == 0
        if rank == 1:
            assert stats["local_cache_hits"] == (2 if world == 4 else 1)
            assert stats["remote_publish_count"] == 1 and stats["bytes_transferred"] == 74
        if rank == dest:
            assert stats["local_broker_hits"] == 2 and runtime.remaining["vae"] == 0
        if world == 4:
            assert stats["parallel_h2d_count"] == int(rank in (2, 3))
            assert stats["prefetch_hits"] == int(rank == 3)
            assert stats["remote_get_count"] == int(rank in (0, 3))
        dist.barrier()


def _subset(rank, runtime):
    tasks = [_task("all", [0, 1]), _task("both", [0, 1], "all")]
    runtime.begin_iteration(tasks)
    if rank in (0, 1):
        package = _payload(8)
        runtime.publish_task("all", package)
        assert runtime.get_dependency_data("all", tasks[1]) is package
    stats = runtime.end_iteration()
    assert stats["local_cache_hits"] == int(rank in (0, 1))
    assert stats["bytes_transferred"] == stats["pool_stats"]["in_use"] == 0
    dist.barrier()


def _ablation(rank, runtime):
    tasks = [_task("src", [1]), _task("dst", [2, 3], "src")]
    runtime.begin_iteration(tasks)
    assert runtime.brokers["src"] == 0
    if rank == 1:
        runtime.publish_task("src", _payload(7))
    if rank in (2, 3):
        runtime.schedule_prefetch(tasks)
        _check(runtime.get_dependency_data("src", tasks[1]), 7)
    stats = runtime.end_iteration()
    assert stats["remote_get_count"] == int(rank == 2)
    assert stats["prefetch_hits"] == stats["parallel_h2d_count"] == 0
    assert stats["pool_stats"]["in_use"] == 0
    dist.barrier()


def _error(rank, runtime):
    tasks = [_task("bad", [1]), _task("consumer", [2, 3], "bad")]
    runtime.begin_iteration(tasks)
    if rank == 1:
        runtime.publish_task("bad", {"latents": torch.ones(2, dtype=torch.int64)})
    if rank in (2, 3):
        with pytest.raises(RuntimeError, match="broker error.*expected nonempty"):
            runtime.get_dependency_data("bad", tasks[1])
    if rank in (0, 1):
        with pytest.raises(RuntimeError, match="unconsumed|worker failed"):
            runtime.end_iteration()
    else:
        runtime.end_iteration()
    assert runtime.pool.stats()["in_use"] == 0
    dist.barrier()


def _missing_publication(rank, runtime):
    tasks = [_task("missing", [0]), _task("waiting", [1], "missing")]
    runtime.begin_iteration(tasks)
    if rank == 1:
        with pytest.raises(RuntimeError, match="broker error.*publication timeout"):
            runtime.get_dependency_data("missing", tasks[1])
    dist.barrier()
    if rank == 0:
        with pytest.raises(RuntimeError, match="unconsumed"):
            runtime.end_iteration()
    else:
        runtime.end_iteration()
    assert runtime.pool.stats()["in_use"] == 0


def _sharded_flow(rank, runtime):
    import exec_arachne_upstream_flow_r102 as flow

    src = _task("1_17_128_64_r0_VAE", [0, 1])
    dst = _task("1_17_128_64_r0_DIT", [2, 3], src["name"])
    order_only = _task("1_17_128_64_r1_VAE", [0])
    order_only["dependencies"] = [dst["name"]]
    dag = flow.d.v4._Dag([src, dst, order_only], 4)
    runtime.begin_iteration(dag.ordered)
    phases = [(t, None) for t in dag.ordered if rank in t["gpus"]]
    deps = flow._Dependencies(dag, phases, runtime, runtime.groups, torch, dist, dist.group.WORLD)
    for task, _ in phases:
        deps.before(task)
        if task is dst:
            assert deps.latents.shape == (1, 48, 4, 1, 2)
            assert torch.all(deps.latents[:, :, :2] == 1) and torch.all(deps.latents[:, :, 2:] == 2)
        else:
            deps.shard = torch.full((1, 48, 2, 1, 2), rank + 1, dtype=torch.bfloat16)
        deps.complete(task)
    deps.drain()
    assert runtime.end_iteration()["pool_stats"]["in_use"] == 0
    dist.barrier()


def _worker(rank, world, url):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", rank=rank, world_size=world, init_method=url, timeout=timedelta(seconds=30)
    )
    hosts = [i // 2 for i in range(world)]
    try:
        runtime = MultiBrokerRuntime(hosts=hosts, min_parallel_bytes=1, timeout=12)
        try:
            _exercise(rank, world, runtime)
            _subset(rank, runtime)
            if world == 4:
                _sharded_flow(rank, runtime)
            else:
                runtime.timeout = 0.5
                _missing_publication(rank, runtime)
        finally:
            runtime.close()
        if world == 4:
            runtime = MultiBrokerRuntime(
                hosts=hosts,
                multi_broker=False,
                parallel_h2d=False,
                prefetch=False,
                min_parallel_bytes=1,
                timeout=12,
            )
            try:
                _ablation(rank, runtime)
                _error(rank, runtime)
            finally:
                runtime.close()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_spawn(world, tmp_path):
    mp.spawn(_worker, args=(world, (tmp_path / "store").as_uri()), nprocs=world)


def test_latents_drive_gradient_and_validate():
    import exec_arachne_upstream_flow_r102 as flow

    task = _task("1_17_128_64_r0_DIT", [0, 1, 2], "source")
    src = _task("1_17_128_64_r0_VAE", [0])
    device = torch.device("cpu")
    latents = torch.ones(flow.encoder_shape(src), dtype=torch.bfloat16)
    flow._check_latents(latents, src, device)
    for bad in (latents.float(), latents[:, :2], latents * float("nan")):
        with pytest.raises(ValueError):
            flow._check_latents(bad, src, device)

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x, ctx):
            return x * self.scale

    block = Block()
    projection = torch.ones(4, 48, dtype=torch.bfloat16)
    grads = []
    for x in (latents, latents * 2):
        tokens = flow.latent_tokens(x, task, 2, projection)
        assert tokens.shape == (1, 54, 4) and tokens[0, -2:].count_nonzero() == 0
        block.zero_grad(set_to_none=True)
        flow._dit("cogvideox_5b", [block], tokens, {}, False)
        assert tokens.grad is not None and block.scale.grad.item() > 0
        grads.append(block.scale.grad.item())
    assert grads[1] == 4 * grads[0]


def test_routing_breaks_ties_by_load():
    from arachne_runtime_broker_r102 import _routing

    tasks = []
    for src in ("a", "b"):
        tasks.extend([_task(src, [1]), _task(src + "1", [2], src), _task(src + "2", [4], src)])
    _, routes, _, expected = _routing(tasks, [0, 0, 1, 1, 2, 2], True)
    assert routes == {"a": 2, "b": 4} and expected == {"a": 2, "b": 2}


def test_purity():
    import exec_arachne_upstream_flow_r102 as flow

    for sp in (1, 2, 3, 6):
        flow.assert_pure_ulysses(48, sp)
    with pytest.raises(ValueError, match="Ulysses"):
        flow.assert_pure_ulysses(48, 5)
    flow.assert_pure_ulysses(48, 5, allow_ring_fallback=True)


@pytest.mark.parametrize("family", ["5090", "h100"])
def test_two_node_contract(family, tmp_path, capsys, monkeypatch):
    from test_exec_arachne_3model_monotonic_r75 import bundle
    import exec_arachne_upstream_flow_r102 as flow

    path = tmp_path / "plans.json"
    path.write_text(json.dumps(bundle(world=16)))
    flags = ["--world-size", "16", "--plans", str(path), "--closed-loop-l2", "--device-family", family]
    monkeypatch.setenv("ENABLE_MULTI_BROKER", "0")
    monkeypatch.setenv("PARALLEL_H2D_MIN_MB", "1.5")
    assert flow.main([*flags, "--check"]) == 0
    proof = json.loads(capsys.readouterr().out)
    assert proof["device_family"] == family and proof["FLOP_r"] == "1.0000"
    assert not proof["transport"]["multi_broker"]
    assert proof["transport"]["min_parallel_bytes"] == 1572864
    with pytest.raises(ValueError, match="10 warmups"):
        flow.main([*flags, "--warmup-iters", "1"])
    with pytest.raises(ValueError, match="bundle digest mismatch"):
        flow.main([*flags, "--check", "--sha256", "0" * 64])


@pytest.mark.parametrize("mode", ["--check", "--dry-run"])
def test_real_bundle(mode, tmp_path):
    bundle = (
        HERE.parents[2]
        / "icml27_clockstrider/notes/r76_arachne_turnkey/h100_9of9_per_cell_s2/h100_8g__wan21_1_3b__Stage1_360p.json"
    )
    stage = tmp_path / "stage"
    flags = (
        [
            "--closed-loop-l2",
            "--disable-prefetch",
            "--disable-multi-broker",
            "--disable-parallel-h2d",
            "--save-on-cpu",
        ]
        if mode == "--dry-run"
        else []
    )
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            str(ATC / "exec_arachne_upstream_flow_r102.py"),
            mode,
            "--world-size",
            "8",
            "--plans",
            str(bundle),
            "--stage-dir",
            str(stage),
            *flags,
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    proof = json.loads(result.stdout)
    assert proof["check"] == "PASS" and proof["FLOP_r"] == "1.0000"
    assert proof["transport_calls"] == 0 and not proof["gpu_executed"]
    arms = {"CS_L1L2_ClosedLoop"} if flags else {"Native", "L1", "L2", "L1+L2"}
    assert proof["counts"] == {arm: {"warmup": 10, "measure": 50} for arm in arms}
    argv = json.loads((stage / "argv.json").read_text())
    assert set(flags) <= set(argv) and "--execute" in argv and "--run" not in argv
    assert (stage / "papers/atc_clockstrider/scripts/common/arachne_runtime_broker_r102.py").exists()
    import hashlib

    for line in (stage / "SHA256SUMS").read_text().splitlines():
        digest, path = line.split("  ")
        assert hashlib.sha256((stage / path).read_bytes()).hexdigest() == digest
    argv[argv.index("--execute")] = "--check"
    isolated = subprocess.run(
        [sys.executable, "-I", "-S", "-B", *argv],
        cwd=stage,
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert json.loads(isolated.stdout) == dict(proof, staged=False)
    (stage / "transport.json").write_text("{}")
    rejected = subprocess.run(
        [sys.executable, "-I", "-B", *argv], cwd=stage, capture_output=True, text=True, timeout=60
    )
    assert rejected.returncode and "transport policy drift" in rejected.stderr

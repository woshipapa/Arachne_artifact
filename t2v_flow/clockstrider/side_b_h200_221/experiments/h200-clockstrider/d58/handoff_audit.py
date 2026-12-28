"""Independent R102 route audit for the paired four-source video DAG.

Each VAE has exactly one consumer. With the registered multibroker tie break,
a disjoint edge always picks rank zero of the GET leader's node. A GET between
two processes need not cross the physical link.
"""

from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import math
import sys
from package58 import EXP
from plan58 import root, check_list, committed, seal
from register import ARMS, read, write


FIELDS = (
    "remote_get_count",
    "remote_publish_count",
    "local_broker_hits",
    "local_cache_hits",
    "parallel_h2d_count",
    "prefetch_hits",
    "bytes_transferred",
)


def encoded_bytes(t):
    b, f, h, w = t["shape"]
    assert t["args"]["task_type"] == "VAE"
    s = len(t["gpus"])
    frames = math.ceil(math.ceil(f / 4) / s)
    encoded = (frames + 1) // 2 if frames >= 3 else frames
    return 2 * b * 48 * s * encoded * math.ceil((h // 8) / 8) * math.ceil((w // 8) / 8)


def expectations(tasks, world):
    rank = [Counter() for _ in range(world)]
    producers = {t["name"]: t for t in tasks if t["args"]["task_type"] == "VAE"}
    seen = set()
    remote = {}
    totals = Counter()
    for j, t in enumerate(tasks):
        if t["args"]["task_type"] != "DIT":
            continue
        dep = t["args"]["data_source_task"]
        assert dep not in seen
        seen.add(dep)
        p = producers[dep]
        assert p["slot"] == t["slot"] and p["shape"] == t["shape"]
        g = set(t["gpus"])
        common = g & set(p["gpus"])
        amount = encoded_bytes(p)
        totals["edges"] += 1
        totals["payload"] += amount
        if common:
            totals["cache_edges"] += 1
            for r in g if g == common else [min(common)]:
                rank[r]["local_cache_hits"] += 1
            continue
        totals["broker_edges"] += 1
        src, leader = min(p["gpus"]), min(g)
        broker = (leader // 8) * 8
        if src != broker:
            rank[src]["remote_publish_count"] += 1
            rank[src]["bytes_transferred"] += amount
            if src // 8 != broker // 8:
                totals["intersite_publish_bytes"] += amount
                totals["intersite_publish_count"] += 1
        if broker == leader:
            rank[leader]["local_broker_hits"] += 1
        else:
            rank[leader]["remote_get_count"] += 1
            rank[broker]["bytes_transferred"] += amount
            remote[j] = leader
        if len(g) > 1 and len({r // 8 for r in g}) == 1:
            totals["parallel_edges"] += 1
            for r in g:
                rank[r]["parallel_h2d_count"] += 1
    assert set(producers) == seen
    for r in range(world):
        mine = [i for i, t in enumerate(tasks) if r in t["gpus"]]

        # Schedule at entry and before each call, after popping that call.
        def first(queue):
            return next((j for j in queue[:2] if remote.get(j) == r), None)

        inflight = first(mine)
        while mine:
            current = mine.pop(0)
            if inflight is None:
                inflight = first(mine)
            if current == inflight:
                rank[r]["prefetch_hits"] += 1
                inflight = None
        assert inflight is None
    return rank, totals


def verify_window(raw, tasks, world, admission, capacities):
    expected, stats = expectations(tasks, world)
    assert len(raw) == len(admission) == world
    for i, (r, w, a) in enumerate(zip(raw, expected, admission, strict=True)):
        assert i == r["rank"] == a["rank"]
        m = r["transport"]
        for k in FIELDS:
            assert m[k] == w[k], (i, k, m[k], w[k])
            stats[k] += m[k]
        pool = m["pool_stats"]
        assert pool["in_use"] == pool["fallbacks"] == pool["evictions"] == 0
        assert pool["allocations"] == pool["registered"] == a["capacity"]
        assert pool["reserved_bytes"] == a["stats"]["reserved_bytes"]
        assert m["psm_count"] == capacities[i // 8]
        for p in r["phases"]:
            t = tasks[p["i"]]
            if t["args"]["task_type"] == "VAE":
                assert p["latent_bytes"] == encoded_bytes(t) and i in t["gpus"]
    assert (
        stats["edges"] == 4
        and stats["broker_edges"]
        == stats["remote_get_count"] + stats["local_broker_hits"]
    )
    return stats


def audit(raw, dest):
    check_list(raw)
    proof = read(raw / "receipt.json")
    assert proof["process_pass"]
    plan = read(root() / proof["plan"])
    assert plan["kind"] == "video" and plan["canonical"]
    assert plan["parameters"]["transport"] == dict(
        lookahead=2,
        max_inflight=1,
        multi_broker=True,
        parallel_h2d=True,
        prefetch=True,
        timeout=120,
    )
    folder = raw / sorted(proof["sites"])[0] / EXP
    admission = read(folder / "pool-admission.json")
    capacities = [
        sum(z["capacity"] for z in admission[k : k + 8])
        for k in range(0, plan["world"], 8)
    ]
    checks = {}
    for i, k in enumerate(sorted(proof["sites"])):
        site = raw / k / EXP
        values = [
            json.loads(t)["psm_count"]
            for t in (site / "watch.jsonl").read_text().splitlines()
        ]
        base = len(read(site / "identity-receipt.json")["shm"])
        # Guard reports the set difference relative to the entry snapshot.
        target = capacities[i]
        idx = [j for j, v in enumerate(values) if v == target]
        assert not read(site / "after.json")["leaked"]
        checks[k] = dict(
            baseline=base,
            additional=capacities[i],
            counts=Counter(values),
            sampling_gaps=[]
            if not idx
            else [j for j in range(idx[0], idx[-1] + 1) if values[j] != target],
            excesses=[j for j, v in enumerate(values) if v > target],
            post_leaks=0,
        )
    allrows = []
    totals = defaultdict(Counter)
    prev = [0] * plan["world"]
    with gzip.open(folder / "rank-audit.jsonl.gz", "rt") as reader:
        for j, line in enumerate(reader):
            e = json.loads(line)
            i = e["iter"]
            assert e["warmup"] == (j < 50) and i == j // 5
            rec = plan["records"][i]
            role = "base" if e["arm"] in ("Base", "L2-only") else "l1"
            tasks = rec[role]["tasks"]
            stats = verify_window(e["raw"], tasks, plan["world"], admission, capacities)
            for rr in e["raw"]:
                rank = rr["rank"]
                count = rr["transport"]["pool_stats"]["reuses"]
                assert count >= prev[rank]
                stats["pool_reuses"] += count - prev[rank]
                prev[rank] = count
            if not e["warmup"]:
                totals[e["arm"]].update(stats)
            allrows.append(dict(iter=i, arm=e["arm"], warmup=e["warmup"], stats=stats))
    assert len(allrows) == 300 and all(totals[a]["edges"] == 200 for a in ARMS)
    continuous = not any(s["sampling_gaps"] or s["excesses"] for s in checks.values())
    z = dict(
        name=raw.name,
        manifest=committed(raw / "SHA256SUMS"),
        watch=checks,
        continuous=continuous,
        totals=totals,
    )
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "summary.json", z)
    write(dest / "events.json", allrows)
    with (dest / "README.md").open("x") as f:

        def line(s=""):
            print(s, file=f)

        line(f"# {raw.name} 四路 VAE 到 DiT 交接复核")
        line()
        line(
            "独立按原始任务分片、时序下采样和两步预取规则重建每条边。已核对全部 1,200 条边及参与卡，表内各组只含 50 轮 200 条边。GET 计数含同机不同进程。跨机发布只计发送给另一台机器上 broker 的 BF16 潜变量，未含头部、分片重建、广播和 DiT 交换。"
        )
        line()
        line(
            "|组别|本地缓存边 / broker 边|预取命中 / GET|并行 H2D 边 / 卡|跨机发布数 / 字节|进程间发送字节|池块复用|"
        )
        line("|---|---:|---:|---:|---:|---:|---:|")
        for k in ARMS:
            r = totals[k]
            line(
                f"|{k}|{r['cache_edges']} / {r['broker_edges']}|{r['prefetch_hits']} / {r['remote_get_count']}|{r['parallel_edges']} / {r['parallel_h2d_count']}|{r['intersite_publish_count']} / {r['intersite_publish_bytes']}|{r['bytes_transferred']}|{r['pool_reuses']}|"
            )
        line()
        for k, v in checks.items():
            line(
                f"- 站点 {k} 新增共享块 {v['additional']} 个。各计量终点均等于准入容量。监控首末满容量样本之间出现变化 {len(v['sampling_gaps'])} 次，超容量 {len(v['excesses'])} 次，退出泄漏 0。"
            )
        line()
        line(
            f"[逐输入复核](events.json) · [监控统计](summary.json) · [原始证据](../../raw/{raw.name})"
        )
    seal(dest)
    print(raw.name, checks)


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))

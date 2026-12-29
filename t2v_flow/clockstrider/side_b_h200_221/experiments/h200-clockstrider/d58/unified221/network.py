"""Accept only a measured, pre-registered transport probe from the same two nodes."""

from plan58 import base_dir, check_list, committed
from register import read
from site58 import workers


def link_receipt(folder):
    manifest = base_dir() / "unified-link" / folder.name
    check_list(manifest)
    ref = read(manifest / "link.json")
    proof = base_dir() / "raw" / ref["probe"]
    assert ref["probe_sha"] == committed(proof / "SHA256SUMS")
    from plan58 import root

    assert workers(proof) == workers(folder)
    kind = read(root() / read(folder / "receipt.json")["plan"])["kind"]
    assert (
        ref == reconstruct(proof)[{"video-pilot": "video", "flexpilot": "flex"}[kind]]
    )
    assert ref["medium"] in ("Gloo/TCP", "IB")
    assert ref["MiB_s"] > 0 and ref["wait_w"] > 0 and ref["channels"] in (0, 4, 8, 16)
    enriched = dict(ref, manifest=committed(manifest / "SHA256SUMS"))
    spec = read(root() / read(folder / "receipt.json")["plan"])
    if "direct" in spec:
        from unified221.pair_prices import enrich

        enriched = enrich(spec, folder, enriched)
    return enriched


def probe(plan, rank, device, gather, group, board, clock, log):
    """Single exclusive block. Transport-only timing stays inside the two probes."""
    import time
    import torch
    import torch.distributed as dist
    import lanes58
    import mesh58
    from register import filehash

    assert plan["identity"] == filehash("identity.json")
    assert plan["partner"] == 2 and plan["medium"] == "Gloo/TCP"
    assert dist.get_world_size() == 16 and dist.get_backend() == "gloo"
    assert not clock.drain()
    result = []
    for key, worker in (("video", lanes58.probe), ("flex", mesh58.probe)):
        torch.cuda.synchronize()
        dist.barrier()
        board.start()
        trials = worker(plan[key], rank, device, gather, group, board, clock, log)
        dist.barrier()
        measured = board.stop()
        result.append(dict(kind=key, trials=trials, meters=gather(measured)))
    # A separate quiescent interval, never an application timing or power label.
    torch.cuda.synchronize()
    dist.barrier()
    board.start()
    time.sleep(3.0)
    wait = gather(board.stop())
    result.append(dict(kind="idle", meters=wait))
    assert not clock.drain()
    return result


def rates(spec, trials, key):
    """Recompute the rate from each rank's elapsed times, per direction."""
    from math import fsum, isclose, ceil

    assert len(spec["channels"]) == len(set(spec["channels"]))
    order = (
        [
            (j, k)
            for j in range(len(spec["frames"]))
            for k in (spec["channels"] if j % 2 == 0 else spec["channels"][::-1])
        ]
        if key == "video"
        else [(m, k) for m in spec["mib"] for k in spec["channels"]]
    )
    output = []
    count = spec["repeats"]
    for idx, ((case, k), trial) in enumerate(zip(order, trials, strict=True)):
        assert not trial["anomaly_flag"] and trial["iter"] == idx
        video = key == "video"
        ranks = trial["ranks" if video else "records"]
        assert [r["rank"] for r in ranks] == list(range(16))
        assert all(
            len(r["ns"]) == count
            and all(type(t) is int and t > 0 for t in r["ns"])
            and r["peak"] > 0
            for r in ranks
        )
        if video:
            assert (
                trial["case"] == case and trial["lanes"] == k and trial["arm"] == "Gloo"
            )
            for r in ranks:
                g = r["ranks"]
                assert r["rank"] in g
                f = spec["frames"][case][spec["gangs"].index(g)]
                assert f == r["frames"] and not 12 % len(g)
                n = ceil(ceil(f / 4) * 22 * 41 / len(g)) * (12 // len(g)) * 128
                assert r["n"] == n and r["directed"] == 8 * n * sum(
                    z // 8 != r["rank"] // 8 for z in g
                )
            size = sum(v["directed"] for v in ranks[:8])
            assert size == trial["directed"] == sum(v["directed"] for v in ranks[8:])
            ms = max(fsum(v["ns"]) / count / 1e6 for v in ranks)
        else:
            assert (
                trial["mib"] == case
                and trial["channels"] == k
                and trial["arm"] == "staged-TCP"
            )
            size = case * 2**20
            assert all(r["tx"] == r["rx"] == size * (count + 1) // 8 for r in ranks)
            ms = sum(max(r["ns"][i] for r in ranks) for i in range(count)) / (
                1e6 * count
            )
        speed = size / 2**20 * 1000 / ms
        assert isclose(ms, trial["T_iter_ms"], rel_tol=1e-12)
        assert isclose(speed, trial["MiB_s"], rel_tol=1e-12)
        output.append(
            dict(
                case=case,
                channels=k,
                ms=ms,
                directed=size,
                MiB_s=speed,
                peak=max(v["peak"] for v in ranks),
            )
        )
    return output


def select(rows, key):
    # Minimize end-to-end transfer time for both fixed frame layouts, ties by lanes.
    if key == "video":
        keys = [0, 4, 8, 16]
        assert sorted((r["case"], r["channels"]) for r in rows) == [
            (j, k) for j in range(2) for k in keys
        ]
        k = min(
            keys, key=lambda v: (sum(q["ms"] for q in rows if q["channels"] == v), v)
        )
        used = [q for q in rows if q["channels"] == k]
    else:
        assert key == "flex" and [(r["case"], r["channels"]) for r in rows] == [
            (64, 4),
            (1024, 4),
        ]
        k = 4
        used = [rows[-1]]
    return dict(
        channels=k,
        MiB_s=sum(v["directed"] for v in used)
        / 2**20
        * 1000
        / sum(v["ms"] for v in used),
    )


def reconstruct(proof):
    import gzip
    import json
    from statistics import median
    from register import filehash
    from package58 import EXP
    from unified221.trace import meter
    from plan58 import root

    receipt = read(proof / "receipt.json")
    assert len(workers(proof)) == 16
    path = base_dir() / "pair2/link-plan.json"
    check_list(path.parent)
    assert (
        root() / receipt["plan"] == path and committed(path) == receipt["plan_sha256"]
    )
    spec = read(path)
    assert committed(path.parent / "identity.json") == spec["identity"]
    src = proof / "a" / EXP
    result = read(src / "result.json")
    assert result["plan"] == filehash(path) and result["world"] == 16
    assert result["code"] == read(src / "source.json")
    raw = result["rows"]
    assert [x["kind"] for x in raw] == ["video", "flex", "idle"]
    for rank in range(16):
        with gzip.open(
            proof / ("a" if rank < 8 else "d") / EXP / f"telemetry-{rank:02d}.jsonl.gz"
        ) as stream:
            for i, (record, data) in enumerate(zip(stream, raw, strict=True)):
                assert len(data["meters"]) == 16
                z = data["meters"][rank]
                assert z["rank"] == rank and z["mj"] > 0 and z["n"] > 0
                meter(
                    json.loads(record),
                    dict(z, phases=[], parking=[], writes=[], clock_anomalies=[]),
                    i,
                )
    idle = raw[-1]["meters"]
    assert all(q["ns"] >= 3000000000 for q in idle)
    wait = median(q["mj"] * 1e6 / q["ns"] for q in idle)
    res = {}
    for item in raw[:2]:
        kind = item["kind"]
        rows = rates(spec[kind], item["trials"], kind)
        res[kind] = dict(
            probe=proof.name,
            probe_sha=committed(proof / "SHA256SUMS"),
            medium=spec["medium"],
            wait_w=wait,
            kind=kind,
            trials=rows,
            **select(rows, kind),
        )
    return res


def bind(proof, folders):
    from register import write
    from plan58 import seal, root

    measured = reconstruct(proof)
    parent = base_dir() / "unified-link"
    parent.mkdir(exist_ok=True)
    for folder in folders:
        ref = read(folder / "receipt.json")
        kind = read(root() / ref["plan"])["kind"]
        assert workers(proof) == workers(folder)
        data = measured[{"video-pilot": "video", "flexpilot": "flex"}[kind]]
        target = parent / folder.name
        target.mkdir()
        write(target / "link.json", data)
        seal(target)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    bind(Path(sys.argv[1]), list(map(Path, sys.argv[2:])))

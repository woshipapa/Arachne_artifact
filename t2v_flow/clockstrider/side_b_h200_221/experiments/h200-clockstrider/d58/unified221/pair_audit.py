"""Pair-2 operator evidence. No old-device throughput and no held service samples."""

import gzip
import json
from collections import Counter
from statistics import median
import sys

from package58 import EXP
from plan58 import base_dir, root, committed, seal, check_list
from register import read, write, filehash
from site58 import workers
from unified221.pair_contract import declaration, FOLDER, direction
from unified221.pair_ops import summarize
from unified221.trace import meter, verify
from unified221.flex_intervals import wait_price
from unified221.megatron_uniform_l2_portable_r123 import abba_order


def layers(item, records):
    g = item["gang"]
    copies = item["repeats"]
    raw = [r["lanes"][0] for r in records]
    assert all(len(r["lanes"]) == 1 for r in records)
    assert item["bytes_per_direction"] == direction(g)
    active = [raw[k] for k in g]
    for r in raw:
        on = r["rank"] in g
        assert len(r["readings"]) == (copies if on else 0)
        for x in r["readings"]:
            assert x["micro"] == 1 and not x["added_bytes"] and x["payload_bytes"] > 0
            assert min(x["fwd_ms"], x["bwd_ms"], x["blocking_ns"]) > 0
            assert x["ring_ms"] == 0 and x["a2a_calls"] == 6 * int(len(g) > 1)
            assert (x["a2a_ms"] > 0) == (len(g) > 1)
            assert (x["wire"] is not None) == bool(direction(g))
        if on:
            assert r["n"] > 0 and r["mj"] > 0
    if direction(g):
        for index in range(copies):
            totals = Counter()
            for lane in active:
                wire = lane["readings"][index]["wire"]
                assert wire["tx"] == wire["rx"] > 0 and wire["calls"] == 6
                totals[lane["rank"] // 8] += wire["tx"]
            assert totals[0] == totals[1] == direction(g)

    def mean(k):
        return max(sum(p[k] for p in r["readings"]) / copies for r in active)

    return dict(
        sp=len(g),
        gang=g,
        cross=bool(direction(g)),
        directed=direction(g),
        medium=item["medium"],
        ms=max(r["ns"] for r in active) / copies / 1e6,
        fwd_ms=mean("fwd_ms"),
        bwd_ms=mean("bwd_ms"),
        a2a_ms=mean("a2a_ms"),
        blocking_ms=mean("blocking_ns") / 1e6,
        active_j=sum(r["mj"] for r in active) / copies / 1e3,
        total_j=sum(r["mj"] for r in raw) / copies / 1e3,
    )


def residuals(values):
    """Same width, same tokens, one block, same local compute subtracted exactly once."""
    pairs = []
    for x in values:
        if not x["cross"] or x["sp"] > 8:
            continue
        same = [q for q in values if not q["cross"] and q["sp"] == x["sp"]]
        assert len(same) == 2 and all(q["directed"] == 0 for q in same)
        volume = x["directed"]
        assert volume > 0
        delta = x["ms"] - median(r["ms"] for r in same)
        diff = x["active_j"] - median(r["active_j"] for r in same)
        assert delta > 0, "cross-host component not identified"
        pairs.append(
            dict(
                sp=x["sp"],
                ms_per_byte=delta / volume,
                j_per_byte_rank=max(0.0, diff) / (volume * x["sp"]),
                measured_delta_ms=delta,
                measured_delta_j=diff,
            )
        )
    assert [p["sp"] for p in pairs] == [2, 3, 4, 6, 8]
    return pairs


def grouped_checks(item, records):
    from unified221.pair_contract import CALLS

    assert item["mib"] == 64 and item["calls_per_window"] == CALLS
    assert item["repeats"] == 3 and item["channels"] == 4
    assert [p["rank"] for p in records] == list(range(16))
    size = item["bytes_per_direction"]
    for p in records:
        for j, r in enumerate(p["lanes"]):
            assert len(r["calls"]) == CALLS and r["ns"] == r["b"] - r["a"]
            prev = r["a"]
            local = tcp = 0
            for k, c in enumerate(r["calls"]):
                assert prev <= c["start"] < c["local_end"] < c["end"] <= r["b"]
                assert c["elements"] * 2 == c["bytes_per_direction"] == size
                assert c["verified_sum"] == sum(range(16)) + 16 * (1 + j * CALLS + k)
                assert c["channels"] == 4 and c["buckets"] == 1 and c["leader"]
                assert c["tx"] == c["rx"] == size // 8
                local += c["local_end"] - c["start"]
                tcp += c["end"] - c["local_end"]
                prev = c["end"]
            assert local == r["local_ns"] and tcp == r["tcp_ns"]
            assert r["ns"] >= local + tcp > 0 and min(r["mj"], r["n"]) > 0


def dp(item, records):
    size = item["mib"] * 2**20
    assert size == item["bytes_per_direction"]
    assert all(len(p["lanes"]) == 3 for p in records)
    count = item.get("calls_per_window", 1)
    if "calls_per_window" in item:
        grouped_checks(item, records)
    else:
        for p in records:
            for r in p["lanes"]:
                assert (
                    r["tx"] == r["rx"] == size // 8 and r["bytes_per_direction"] == size
                )
                assert r["channels"] == 4 and r["buckets"] == 1
                assert (
                    r["ns"] >= r["local_ns"] + r["tcp_ns"] > 0
                    and min(r["mj"], r["n"]) > 0
                )
    batches = list(zip(*(p["lanes"] for p in records), strict=True))

    def mean(field):
        return (
            sum(max(lane[field] for lane in batch) for batch in batches)
            / (3 * count)
            / 1e6
        )

    detail = {}
    if count > 1:
        # Only the whole window has energy. Per-call durations are independent
        # local intervals and are not summed to estimate a makespan.
        detail["calls_per_window"] = count
        detail["windows"] = [
            dict(
                ns=max(r["ns"] for r in batch),
                mj=sum(r["mj"] for r in batch),
                directed_bytes=count * size,
                call_max_ns=[
                    max(r["calls"][k]["end"] - r["calls"][k]["start"] for r in batch)
                    for k in range(count)
                ],
            )
            for batch in batches
        ]
    return dict(
        mib=item["mib"],
        **detail,
        ms=mean("ns"),
        local_ms=mean("local_ns"),
        tcp_ms=mean("tcp_ns"),
        total_j=sum(r["mj"] for b in batches for r in b) / (3000 * count),
    )


def handoff(item, records):
    batches = list(zip(*(p["lanes"] for p in records), strict=True))
    assert len(batches) == item["repeats"]
    counts = []
    for row in batches:
        assert all(p["stats"]["pool_stats"]["in_use"] == 0 for p in row)
        for v, d in ((0, (8, 9)), (10, (2, 3))):
            assert row[v]["role"] == "VAE" and len(row[v]["sha256"]) == 64
            for k in d:
                assert row[k]["role"] == "DIT" and row[k]["sha256"] == row[v]["sha256"]
                assert (
                    row[k]["consumer"]["a2a_calls"] == 6
                    and row[k]["consumer"]["ring_ms"] == 0
                )
        c = {
            k: sum(p["stats"][k] for p in row)
            for k in (
                "parallel_h2d_count",
                "remote_publish_count",
                "remote_get_count",
                "prefetch_hits",
                "bytes_transferred",
            )
        }
        assert c["parallel_h2d_count"] >= 4 and c["remote_publish_count"] >= 2
        counts.append(c)
    assert len({tuple(p["blocks"] for p in row) for row in batches}) == 1
    return dict(
        n=len(batches),
        totals={k: sum(c[k] for c in counts) for k in counts[0]},
        ms=median(max(v["ns"] for v in row) for row in batches) / 1e6,
        get_ms=median(
            max(v["latency_ns"] for v in row if v["role"] == "DIT") for row in batches
        )
        / 1e6,
        total_j=sum(p["mj"] for row in batches for p in row) / 1000 / len(batches),
        blocks=[batches[-1][k]["blocks"] for k in (0, 8)],
    )


def audit(folder):
    check_list(folder)
    enroll = workers(folder)
    assert len(enroll) == 16
    receipt = read(folder / "receipt.json")
    path = root() / receipt["plan"]
    assert path.parent.parent == base_dir() / FOLDER
    check_list(path.parent)
    assert committed(path) == receipt["plan_sha256"]
    spec = read(path)
    wire = base_dir() / "raw" / spec["wire_probe"]
    assert workers(wire) == enroll and spec == declaration(
        wire, grouped="batch_protocol" in spec
    )
    src = folder / "a" / EXP
    assert not any(read(src / "shm-after.json"))
    result = read(src / "result.json")
    assert result["plan"] == filehash(path) and result["code"] == read(
        src / "source.json"
    )
    log = [
        json.loads(t) for t in (src / "iter_progress.jsonl").read_text().splitlines()
    ]
    windows = 0
    extra = 0
    wait = []
    table = []
    transfers = []
    covered = []
    for j, (item, entry, history) in enumerate(
        zip(spec["rows"], result["rows"], log, strict=True)
    ):
        assert entry["trial"] == item
        records = entry["records"]
        event = summarize(item, records, j)
        verify(event, history)
        verify(event, entry["event"])
        assert not event["anomaly_flag"], (j, "clock_queue_gt5")
        assert all([lane["rank"] == p["rank"] for p in records for lane in p["lanes"]])
        count = len(records[0]["lanes"])
        assert all(
            [
                lane["i"] == windows + i
                for p in records
                for i, lane in enumerate(p["lanes"])
            ]
        )
        windows += count
        op = item["op"]
        if op == "layer":
            table.append(layers(item, records))
        elif op == "allreduce":
            transfers.append(dp(item, records))
        elif op == "handoff":
            delivery = handoff(item, records)
        else:
            assert op == "barrier" and count == 1
            i = len(wait)
            wait.append(dict(pair=i // 2, arm=abba_order(i // 2)[i % 2], lanes=[]))
            for p in records:
                r = p["lanes"][0]
                target = item["target"] if p["rank"] else 0
                assert r["ns"] >= item["ns"] * 0.9 and r["target"] == target
                assert target in r["loaded"] if target else max(r["loaded"]) > 1500
        covered.append(event)
    for rank in range(16):
        origin = folder / ("a" if rank < 8 else "d") / EXP
        rlist = [q for e in result["rows"] for q in e["records"][rank]["lanes"]]
        assert len(rlist) == windows
        with gzip.open(origin / f"telemetry-{rank:02d}.jsonl.gz") as fp:
            for i, (rec, row) in enumerate(
                zip(map(json.loads, fp), rlist, strict=True)
            ):
                extra += meter(
                    rec,
                    dict(row, phases=[], parking=[], writes=[], clock_anomalies=[]),
                    i,
                )
                if "commands" in row:
                    measurements = [
                        t for t in rec["points"] if rec["a"] <= t[0] <= rec["b"]
                    ]
                    wait[i - windows + len(wait)]["lanes"].append(
                        dict(
                            rec,
                            points=measurements,
                            rank=rank,
                            target=row["target"],
                            writes=row["commands"],
                        )
                    )
    price = wait_price(wait, 16)
    return dict(
        name=folder.name,
        raw_sha=committed(folder / "SHA256SUMS"),
        channels=spec["channels"],
        wire_manifest=spec["wire_manifest"],
        wait=price,
        per_rank=windows,
        samples_above_700w=extra,
        events=covered,
        layers=table,
        pairs=residuals(table),
        allreduce=transfers,
        handoff=delivery,
    )


def store(name):
    folder = base_dir() / "raw" / name
    data = audit(folder)
    target = base_dir() / "pair2-prices" / name
    target.mkdir(parents=True)
    write(target / "prices.json", data)
    seal(target)
    print({k: v for k, v in data.items() if k not in ("events", "layers")})


if __name__ == "__main__":
    store(sys.argv[1])

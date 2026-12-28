"""CPU-only validation shared by the W8 planners. Bind to actual width-specific runs."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median

ENV = dict(
    NCCL_CUMEM_ENABLE="0",
    NCCL_CUMEM_HOST_ENABLE="0",
    NCCL_NVLS_ENABLE="0",
    NCCL_MAX_CTAS="4",
    NCCL_BUFFSIZE="1048576",
)
WIDTHS = {"video": (1, 2, 3, 4, 6, 8), "flex": tuple(range(1, 9))}


def check(x, why):
    if not x:
        raise ValueError(why)


def read_profile(path, mode):
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    proof = doc["receipt"]
    check(
        doc["schema"] == "switch.b300.r108.1"
        and proof["node_rc"] == 0
        and proof["post_reset_mib"] == [0] * 8
        and proof["worker"] == "arachne/switch_probe.py"
        and doc["peers"] == [[True] * 8] * 8
        and doc["video_nccl"] == ENV,
        "switch calibration provenance",
    )
    table, floor = {}, 15
    for w in WIDTHS[mode]:
        group = doc["profile"][mode][str(w)]
        enabled = True
        medians = []
        for direction in ("lock", "reset"):
            rows = [
                r
                for r in doc["records"]
                if r["mode"] == mode
                and r["width"] == w
                and r["load"] == "stream"
                and r["direction"] == direction
            ]
            check(
                len(rows) == 8
                and {(r["order"], r["mhz"]) for r in rows}
                == {
                    (d, f)
                    for d in ("forward", "reverse")
                    for f in (1350, 1500, 1650, 1800)
                },
                "unbalanced transition sample",
            )
            samples = []
            for r in rows:
                t0 = r["submit_ns"]
                ends = r["readback_ns"]
                check(len(ends) == w and r["returned_ns"] > t0, "incomplete RPC")
                if None in ends:
                    check(r["effective_ms"] is None, "missing readback imputed")
                    enabled = False
                    continue
                t = (max(r["returned_ns"], *ends) - t0) / 1e6
                check(t == r["effective_ms"] and math.isfinite(t), "latency mismatch")
                samples.append(t)
            if len(samples) == 8:
                medians.append(median(samples))
                check(medians[-1] == group[direction]["median_ms"], "cost drift")
        if enabled:
            floor = max(floor, math.ceil(max(medians)))
        ms = floor if enabled else None
        check(ms == group["switch_ms"], "transition envelope mismatch")
        table[str(w)] = ms
    topology = doc["topology"][mode]
    check(
        len(topology["resources"]) == 8
        and all(p["a2a_ms"] > 0 for p in topology["resources"]),
        "unmeasured links",
    )
    return dict(
        mode=mode,
        run=proof["run"],
        code_sha=proof["sha"],
        profile_sha256=hashlib.sha256(raw).hexdigest(),
        env=ENV,
        topology=topology,
        rule="nondecreasing ceil max(lock,reset) measured median including stable readback",
        switch_ms=table,
        peers=doc["peers"],
    )


def video_edges(path, ticks):
    return cycle_edges(path, ticks, "video")


def cycle_edges(path, ticks, mode):
    """Keep the readback profile intact. Device cycles price the two edges."""
    ctrl = read_profile(path, mode)
    coarse = json.loads(Path(path).read_bytes())
    ticks = Path(ticks)
    doc = json.loads(ticks.read_bytes())
    check(
        doc["schema"] == "b300.phase-ticks.1"
        and doc["profile_sha256"] == ctrl["profile_sha256"]
        and doc["run"] == ctrl["run"]
        and doc["sha"] == ctrl["code_sha"]
        and doc["meter_sha256"] == coarse["meter_sha256"],
        "unbound device evidence",
    )
    prices = {}
    for measurement, original in zip(doc["records"], coarse["records"], strict=True):
        check(
            all(
                measurement[k] == original[k]
                for k in (
                    "order",
                    "mode",
                    "load",
                    "width",
                    "direction",
                    "mhz",
                    "rpc_ms",
                    "effective_ms",
                    "submit_ns",
                )
            )
            and [q["rank"] for q in measurement["gpus"]] == original["ranks"],
            "unaligned trace",
        )
        if measurement["mode"] != mode or measurement["load"] != "stream":
            continue
        good = original["effective_ms"] is not None and all(
            q["ok"] for q in measurement["gpus"]
        )
        x = (
            max([original["rpc_ms"]] + [q["onset_ms"] for q in measurement["gpus"]])
            if good
            else None
        )
        check(
            measurement["elapsed_ms"] == x
            and (x is None or (x > 0 and math.isfinite(x))),
            "charge mismatch",
        )
        prices.setdefault(
            (str(measurement["width"]), measurement["direction"]), []
        ).append(x)
    locks, resets = {}, {}
    floors = dict(lock=15, reset=15)
    for width in map(str, WIDTHS[mode]):
        record = doc["profile"][mode][width]
        for d, target in [("lock", locks), ("reset", resets)]:
            values = prices[width, d]
            check(len(values) == 8, "missing edge observations")
            if None not in values:
                floors[d] = max(floors[d], math.ceil(median(values)))
            charge = floors[d] if None not in values else None
            check(record[d]["charge_ms"] == charge, "unconfirmed charge")
            target[width] = charge
        enabled = locks[width] is not None and resets[width] is not None
        check(enabled == record["enabled"], "invalid width")
        if not enabled:
            locks[width] = resets[width] = None
    ctrl.update(
        rule="phase-ticks.1. STREAM, max(upper onset, RPC). Separate monotone ceil medians. 15 ms minimum per edge.",
        readback_ms=ctrl["switch_ms"],
        switch_ms=locks,
        reset_ms=resets,
        cycle_sha256=hashlib.sha256(ticks.read_bytes()).hexdigest(),
    )
    return ctrl

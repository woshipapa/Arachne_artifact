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

"""Measure a complete input with D49 local endpoints and all-board energy."""

from collections import Counter
from math import fsum

from d49 import slice_lane
from io58 import telemetry
from register import LANG


def account(rows, world):
    assert len(rows) == world and [x["rank"] for x in rows] == list(range(world))
    wall = max(x["ns"] for x in rows)
    total = Counter()
    for r in rows:
        a, b = r["a"], r["b"]
        assert b - a == r["ns"] > 0
        controls = [
            (max(w["start"], a), min(w["end"], b))
            for w in r["writes"]
            if w["end"] > a and w["start"] < b and w["start"] < w["end"]
        ]
        events = [tuple(x) for x in r["events"]] + [("sync", b)]
        bins = slice_lane(a, b, events, controls)
        bins["tail"] += wall - r["ns"]
        assert sum(bins.values()) == wall
        if "d49_ns" in r:
            assert bins == r["d49_ns"]
        r["d49_ns"] = bins
        total.update(bins)
    assert sum(total.values()) == wall * world
    return dict(
        wall_ns=wall,
        board_mj=sum(r["mj"] for r in rows),
        bubble_gpu_ns=world * wall - total["active"],
        d49_ns=dict(total),
    )


def payload(plan, rows):
    if plan["kind"] == "video":
        bytes_to_host = added = exchanges = 0
        for r in rows:
            steps = 0
            for x in r["phases"]:
                g = x.get("gradient")
                if g is None:
                    continue
                steps += 1
                assert g["micro"] == steps and g["blocking_ns"] > 0
                assert g["payload_bytes"] == plan["provenance"]["gradient"]["bytes"]
                assert g["added_bytes"] == (g["payload_bytes"] if steps > 1 else 0)
                bytes_to_host += g["payload_bytes"]
                added += g["added_bytes"]
                exchanges += g["a2a_calls"]
        assert bytes_to_host > 0
        return dict(
            gradient_d2h_bytes=bytes_to_host,
            cpu_added_bytes=added,
            a2a_calls=exchanges,
            cpu_blocking_rank_ms=sum(
                p["gradient"]["blocking_ns"]
                for r in rows
                for p in r["phases"]
                if p.get("gradient")
            )
            / 1e6,
        )
    depth, dim, ff, heads, kv = LANG[plan["model"]]
    full = 2 * depth * (2 * dim + dim * (2 * dim + 256 * kv + 3 * ff))
    for i in range(0, plan["world"], 8):
        site = rows[i : i + 8]
        leaders = sum(r["phases"][0]["dp_leader"] for r in site)
        assert leaders
        for r in site:
            member = r["phases"][0]["dp_leader"]
            assert r["dp_bytes"] == (
                full if member and (leaders > 1 or len(rows) == 16) else 0
            )
            assert bool(r["dp_buckets"]) == (member and leaders > 1)
        if len(rows) == 16:
            assert (
                sum(x["intersite"]["tx"] for x in site)
                == sum(x["intersite"]["rx"] for x in site)
                == full
            )
            for x in site:
                assert x["intersite"]["leader"] == x["phases"][0]["dp_leader"]
                assert x["intersite"]["bytes_per_direction"] == full
    return dict(
        dp_payload_bytes=full,
        dp_rank_bytes=sum(r["dp_bytes"] for r in rows),
        dp_rank_buckets=sum(r["dp_buckets"] for r in rows),
        cross_site_bytes_per_direction=full if len(rows) == 16 else 0,
    )


def measure(plan, source, tasks, targets, rows, arm):
    from replay58 import work_check

    times, work = work_check(plan, source, tasks, rows)
    exact = account(rows, plan["world"])
    wall = exact["wall_ns"]
    mj = exact["board_mj"]
    hits = Counter()
    faults = set()
    writes = []
    actual = []
    for r in rows:
        hits.update(
            {
                k: v
                for k, v in r.get("transport", {}).items()
                if isinstance(v, (float, int))
            }
        )
        faults.update(r["clock_anomalies"])
        if r["mj"] <= 0 or not r["n"]:
            faults.add("missing_meter")
        writes.extend(r["writes"])
        for x in r["phases"]:
            bridge = x.get("bridge_action")
            if bridge:
                assert not targets[x["i"]] and x["target"]
            else:
                assert targets[x["i"]] == x["target"]
            if x["target"]:
                actual.append(x)
                if not x["observed"] and not bridge:
                    faults.add("missing_phase_readback")
    if arm in ("Base", "L1", "Megatron_Boost") or source["warmup"]:
        assert not any(targets) and not writes and not actual
    sets = [x for x in writes if x["target"]]
    parks = [x for x in sets if x["phase"].startswith("park-")]
    assert len(sets) == len(parks) + sum(p["submitted"] for p in actual)
    assert len(parks) == sum(1 for r in rows for h in r["parking"] if h["park"])
    if plan["kind"] == "video":
        hits["cross_site_dit_bytes_per_direction"] = sum(
            t.get("remote_bytes_per_direction", 0) for t in tasks
        )
    return dict(
        T_iter_ms=wall / 1e6,
        E_iter_j=mj / 1000,
        P_avg_w=mj * 1e6 / wall,
        B_gpu_s=exact["bubble_gpu_ns"] / 1e9,
        phase_ms=times,
        targets_mhz=targets,
        rank_targets_mhz=[[p["target"] for p in r["phases"]] for r in rows],
        clock_writes=len(sets),
        clock_resets=len(writes) - len(sets),
        compute_writes=len(sets) - len(parks),
        observed_sets=sum(w["hits"] > 0 for w in sets),
        observed_phases=sum(p["observed"] > 0 for p in actual),
        inherited_holds=sum(p.get("bridge_action") == "inherited_hold" for p in actual),
        extended_bridges=sum(
            p.get("bridge_action") == "extended_bridge" for p in actual
        ),
        held_phases=sum(not p["submitted"] for p in actual),
        unobserved_bridges=sum(
            bool(p.get("bridge_action")) and not p["observed"] for p in actual
        ),
        lookahead_upshifts=sum(r["upshifts"] for r in rows),
        park_sets=len(parks),
        timer_unlocks=sum(w["phase"] == "park-release-timer" for w in writes),
        cw_wait_ms=max((w["queue_ns"] for w in writes), default=0) / 1e6,
        cw_call_ms=max((w["call_ns"] for w in writes), default=0) / 1e6,
        blocking_wait_ms=0.0,
        anomaly_flag=bool(faults),
        anomalies=sorted(faults),
        peak_gib=max(r["peak"] for r in rows) / 2**30,
        transport=dict(hits),
        a2a_ms_sum=fsum(x["a2a_ms"] for r in rows for x in r["phases"]),
        **work,
        **exact,
        **payload(plan, rows),
        **telemetry(rows),
    )

"""Upper bounds on per-direction transition latency from an already sealed plan.

The bound only rules options out. A positive margin never authorizes a clock
change. No fitting, replacement controller, held-out observation or GPU access.
"""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse
import json
import math
import sys


def available_time(parents, durations):
    """How long could each isolated task last without delaying this Boost DAG?"""
    n = len(parents)
    if len(durations) != n or not n or min(durations) <= 0:
        raise ValueError("invalid baseline")
    begin, end = [], []
    for i, pred in enumerate(parents):
        if any(j < 0 or j >= i for j in pred):
            raise ValueError("non-topological DAG")
        begin.append(max((end[j] for j in pred), default=0.0))
        end.append(begin[-1] + durations[i])
    due = [max(end)] * n
    for i in reversed(range(n)):
        for j in parents[i]:
            due[j] = min(due[j], due[i] - durations[i])
    return [x - y for x, y in zip(due, begin, strict=True)]


def edge_bound(
    index, task, w, f, observed, release, boost, locked, latest, reserve, early=None
):
    """Entry ceiling conditional on the independently priced release."""
    t0, e0 = boost
    t, e = locked
    if (
        min(t0, t, e0, e, w) <= 0
        or reserve < 0
        or (observed is None) != (release is None)
    ):
        raise ValueError("invalid price")
    # Reconstruct costs without the planner. In J/ms, 1.1 is per board
    # peak power and .237 the model's idle board power.
    fixed = 15 * (max(0, w * 1.1 - e / t) + w * (1.1 - 0.237))
    remaining = e0 - e - fixed
    slope = max(0, e0 / t0 - e / t)
    energy = 0.0 if remaining <= 0 else 15 + remaining / slope if slope else min(t0, t)
    path = latest - max(t0, t) - reserve
    bounds = dict(
        duration=min(t0, t) * 0.1,
        net_energy=energy,
        guarded_path=path - (release if release is not None else 15),
    )
    if early is not None:
        peer, settle = early
        # Even with an infinite remaining cap interval the Boost prefix
        # removes at least entry / t0 of the available work fraction.
        fixed = 15 * (
            max(0, w * 1.1 - e0 / t0) + 1.1 * w - min(w * 0.237, e0 / t0, e / t)
        )
        slope = max(0, (e0 - e) / t0)
        energy = max(0, (e0 - e - fixed) / slope) if slope else 0.0
        bounds.update(net_energy=energy, settled_residency=(peer - 2 * settle) / 10)
    upper = min(bounds.values())
    return dict(
        index=index,
        task=task,
        sp=w,
        mhz=f,
        measured_ms=observed,
        release_ms=release,
        boost_ms=t0,
        locked_ms=t,
        gross_saving_j=e0 - e,
        path_budget_ms=latest,
        reserve_ms=reserve,
        switching_increment_at_floor_j=fixed,
        boost_prefix_w_per_board=slope * 1000 / w,
        thresholds=bounds,
        limiting=min(bounds, key=bounds.get),
        upper_ms=upper,
        upper_at_floor_release_ms=min(
            bounds["duration"], energy, path - 15, bounds.get("settled_residency", path)
        ),
        headroom_ms=None if observed is None else upper - observed,
    )


def video(doc, check, cell, arm):
    for p, row in zip(doc["plans"][10:], check["cells"][cell]["rows"], strict=True):
        g = p[arm]
        duration = [prices["0"][0] for prices in g["prices"]]
        cap = available_time(g["parents"], duration)
        for i, task in enumerate(row[arm]):
            if not task["warmed"]:
                continue
            quotes = g["prices"][i]
            low = 1650 if task["op"] == "VAE" else 1350
            for mhz, locked in quotes.items():
                f = int(mhz)
                if low <= f < task["measured_boost_ceiling"]:
                    yield edge_bound(
                        p["iter"],
                        i,
                        task["sp"],
                        f,
                        task["charged_ms"],
                        task["release_ms"],
                        quotes["0"],
                        locked,
                        cap[i],
                        task["guard"] * (duration[i] + locked[0]),
                    )


def text(doc, model, cell, arm):
    sys.path.insert(
        0,
        str(
            Path(__file__).resolve().parents[1]
            / "experiments"
            / "b300-atc-26-video-varlen-dp4-all8gpu"
            / "b300v58"
            / "flex"
        ),
    )
    from profile_fit import predict

    data = doc["models"][model]
    curves = {(d["sp"], d["sm"]): (d["time"], d["energy"]) for d in data["cs_fit"]}
    u = {(w, f): x for w, f, x in data["loo_median"]}
    eff = {
        (r["sp"], r["length"]): r["mhz"]
        for r in doc["calibration"]["effective_boost"][model]
    }
    for pos, p in enumerate(data["cells"][cell][10:], 10):
        group = p["actions"]["Base" if arm == "native" else "CS_L1"]
        for i, g in enumerate(group["groups"]):
            w = g["sp"]
            shape = [p["case"]["lengths"][j] for j in g["slots"]]

            def cost(f):
                return tuple(
                    map(
                        math.fsum,
                        zip(*(predict(curves, w, f, s) for s in shape), strict=True),
                    )
                )

            base = cost(0)
            ceiling = min(
                eff[w, min(doc["cs"], key=lambda a: (abs(a - s), a))] for s in shape
            )
            for f in doc["rungs"]:
                if not 0 < f < ceiling:
                    continue
                locked = cost(f)
                if locked[0] < base[0]:
                    continue
                # A wider mask cannot reduce the validated per-end charge.
                switch = doc["transition"]["switch_ms"][str(w)]
                yield edge_bound(
                    pos,
                    i,
                    w,
                    f,
                    switch,
                    doc["transition"]["reset_ms"][str(w)],
                    base,
                    locked,
                    group["forecast"]["T_ms"],
                    u[w, 0] * base[0] + u[w, f] * locked[0],
                    (
                        group["forecast"]["T_ms"]
                        / (1 + max(u[h["sp"], 0] for h in group["groups"])),
                        max(
                            doc["transition"]["readback_ms"][str(w)],
                            doc["transition"]
                            .get("control_margins", {})
                            .get(str(w), {})
                            .get("entry_ms", 0),
                            doc["transition"]
                            .get("control_margins", {})
                            .get(str(w), {})
                            .get("release_ms", 0),
                            switch or 15,
                            doc["transition"]["reset_ms"][str(w)] or 15,
                        ),
                    )
                    if doc.get("release_policy")
                    else None,
                )


def stats(rows):
    known = [r for r in rows if r["headroom_ms"] is not None]
    return dict(
        offers=len(rows),
        observations_for_pricing=len(known),
        nonnegative_upper_at_floor=sum(
            r.get("upper_at_floor_release_ms", r["upper_ms"]) >= 15 for r in rows
        ),
        nonnegative_upper_at_measured=sum(r["headroom_ms"] >= 0 for r in known),
        limiting=Counter(r["limiting"] for r in rows),
        closest=max(known, key=lambda r: r["headroom_ms"], default=None),
        by_width={
            w: max((r for r in rows if r["sp"] == w), key=lambda r: r["upper_ms"])
            for w in sorted({r["sp"] for r in rows})
        },
    )


def analyze(path):
    raw = (path / "plan.json").read_bytes()
    q = json.loads(raw)
    check = json.loads((path / "preflight.json").read_bytes())
    digest = sha256(raw).hexdigest()
    if check["plan_sha256"] != digest or check["measured"] != 50:
        raise ValueError("preflight drift")
    is_video = "res" in q
    model = q["model"] if is_video else next(iter(q["models"]))
    sets = {}
    for cell in check["cells"]:
        if cell == "balanced":
            sets[cell] = {"control": True}
            continue
        sets[cell] = {}
        for a in ("native", "joint"):
            rows = list(
                video(q, check, cell, a) if is_video else text(q, model, cell, a)
            )
            sets[cell][a] = stats(rows)
    return dict(
        plan_sha256=digest,
        model=model,
        interpretation="[C] Single-gang upper bound. Even without expiry the Boost prefix reduces capped work by at least entry / Boost time. Reserve two full readback intervals and ten entry times before the LOO-discounted peer deadline. The sealed offers include finite expiry and the whole mask cost."
        if q.get("release_policy")
        else "[C] Single warm task. Upper bound on entry with the independent measured release. Entry overlaps active work. Apply 15 ms whole-board premiums over already integrated active and idle energy. Charge the additional Boost prefix, and reserve both full timing edges and training LOO in the DAG. Missing observations never imply admission."
        " The bound applies to a single gang. Concurrent FlexSP changes incur the independently measured total mask cost.",
        cells=sets,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("plan_dir", type=Path)
    print(json.dumps(analyze(p.parse_args().plan_dir), indent=2, allow_nan=False))

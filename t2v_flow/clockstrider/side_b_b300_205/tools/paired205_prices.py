"""[C] Compare two immutable plans from the same sparse measurements."""

import argparse
import hashlib
import json
from pathlib import Path
import re

from audit205_b300 import ROOT, EXP, check
from audit205_cell import write

B = ROOT / "experiments" / EXP / "b300v58"


def read(tag):
    check(re.fullmatch("[a-z][a-z0-9]+", tag), "invalid plan name")
    d = B / "plans" / tag
    pins = {}
    for line in (d / "SHA256SUMS").read_text().splitlines():
        value, name = line.split("  ", 1)
        check(
            name == Path(name).name
            and name not in pins
            and hashlib.sha256((d / name).read_bytes()).hexdigest() == value,
            "package drift",
        )
        pins[name] = value
    q = json.loads((d / "plan.json").read_bytes())
    p = json.loads((d / "preflight.json").read_bytes())
    check(
        p["plan_sha256"] == pins["plan.json"]
        and p["FLOP_r"] == 1
        and p["pure_ulysses"],
        "preflight drift",
    )
    return q, p


def annotations(old, new):
    q, p = read(old)
    t, r = read(new)
    check(p["cells"].keys() == r["cells"].keys(), "cohort drift")
    result = {}
    video = "res" in t
    if video:
        for k in (
            "model",
            "res",
            "reference",
            "sps",
            "native_keys",
            "cs_keys",
            "canonical",
            "loo",
            "calibration_sha256",
            "rungs",
            "geometry",
        ):
            check(q[k] == t[k], k + " drift")
        model = q["model"]
    else:
        (model,) = q["models"]
        for k in (
            "documents_sha256",
            "calibration",
            "kernel",
            "upstream",
            "base",
            "cs",
            "heldout",
            "rungs",
        ):
            check(q[k] == t[k], k + " drift")
        a, b = q["models"][model], t["models"][model]
        for k in (
            "cv",
            "native_keys" if "native_keys" in a else "base_keys",
            "cs_keys",
            "base_fit",
            "cs_fit",
            "loo_median",
        ):
            check(a[k] == b[k], k + " drift")
    for cell, post in r["cells"].items():
        pre = p["cells"][cell]
        check(pre["heldout"] == post["heldout"], "validation changed")
        rows = []
        if video:
            seq = zip(q["plans"], t["plans"], strict=True)
        else:
            seq = zip(a["cells"][cell], b["cells"][cell], strict=True)
        for i, (x, y) in enumerate(seq):
            if video:
                check(
                    x["iter"] == y["iter"] == i and x["clips"] == y["clips"],
                    "input drift",
                )
                for name in ("native", "joint"):
                    for k in ("tasks", "placement", "prices", "reserve", "parents"):
                        check(x[name][k] == y[name][k], k + " drift")
                    for j, f in enumerate(y[name]["clocks"]):
                        g = y[name]
                        if not f:
                            continue
                        check(
                            g["guarded_ms"] <= g["boost"]["T_ms"]
                            and g["score"]["E_j"] < g["boost"]["E_j"],
                            "unsafe DAG",
                        )
                        t0, e0 = g["prices"][j]["0"]
                        tc, ec = g["prices"][j][str(f)]
                        task = g["tasks"][j]
                        w = len(task["gpus"])
                        lock, release = g["switch_ms"][j], g["reset_ms"][j]
                        delta = w * 2 * x[name]["switch_ms"][j] * 1.1
                        peak = 15 * (max(0, w * 1.1 - ec / tc) + w * (1.1 - 0.237))
                        extra = peak + max(0, e0 / t0 - ec / tc) * (lock - 15)
                        check(
                            min(t0, tc) >= 10 * lock and e0 - ec > extra, "unsafe phase"
                        )
                        rows.append(
                            dict(
                                index=i,
                                arm=name,
                                task=j,
                                gpu=task["gpus"],
                                mhz=f,
                                duration_ms=[t0, tc],
                                gross_saving_j=e0 - ec,
                                historical_two_full_charges_j=delta,
                                individual_increment_j=extra,
                                entry_ms=lock,
                                release_ms=release,
                                guard_ms=g["reserve"][j] * (t0 + tc),
                                dag_ms=[g["boost"]["T_ms"], g["guarded_ms"]],
                            )
                        )
            else:
                check(x["case"] == y["case"] and x["case"]["index"] == i, "input drift")
                for arm in ("Base", "CS_L1"):
                    check(
                        x["actions"][arm] == y["actions"][arm], "boost placement drift"
                    )
                for arm in ("CS_L2_only", "CS_L1L2_Open"):
                    z = y["actions"][arm]
                    changed = [h for h in z["groups"] if h["target_sm_mhz"]]
                    if changed:
                        rows.append(
                            dict(
                                index=i,
                                arm=arm,
                                requests=changed,
                                entry_ms=z["switch_ms"],
                                release_ms=z["reset_ms"],
                                mask=z["mask_width"],
                                **(
                                    {"cap_window": z["cap_window"]}
                                    if "cap_window" in z
                                    else {}
                                ),
                            )
                        )
        check(i == 59, "truncated tape")

        def counts(v):
            return {
                s: v[s]
                for s in ("replanned_of_50", "l2_only_locks", "joint_locks", "closed")
            }

        check(pre["replanned_of_50"] == post["replanned_of_50"], "L1 changed")
        result[cell] = dict(
            verified_identical_inputs=60,
            identical_native=60,
            identical_l1=60,
            old=counts(pre),
            new=counts(post),
            actions=rows,
        )
    return dict(
        protocol="CPU diagnostics. Identical calibration, placement, LOO and validation. No measured model effect. For video the individual increment precedes same-group coalescing.",
        prior=old,
        updated=new,
        model=model,
        pins=[p["plan_sha256"], r["plan_sha256"]],
        cells=result,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    text = annotations(args.old, args.new)
    write(args.out, text)
    print(args.new, {k: v["new"] for k, v in text["cells"].items()})

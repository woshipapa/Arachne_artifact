"""Join each rank's measured active time to the same eight-board wall."""

import argparse
import math
from pathlib import Path
from statistics import median
from audit205_b300 import ROOT, EXP, check, lines, load, digest
from audit205_cell import write


def analyze(n):
    base = ROOT / "results" / EXP / f"run-{n}" / "artifacts/outputs"
    doc = ROOT / "docs/research/checks/cs114" / f"205-{n}"
    src = doc / ("pair.json" if (doc / "pair.json").exists() else "cell.json")
    trial = load(src)
    video = trial["framework"] == "Arachne"
    path = base / ("replay/ranks.jsonl" if video else "iter_progress.jsonl")
    raw = lines(path)
    arms = {}
    for arm, tot in trial["arms"].items():
        if video:
            selected = [j for j in raw if j["arm"] == arm and j["iter"] >= 10]
        else:
            selected = [
                j
                for j in raw
                if j["kind"] == "iteration" and j["arm"] == arm and j["index"] >= 10
            ]
        ranks = []
        check(
            [j["iter" if video else "index"] for j in selected] == list(range(10, 60)),
            "indices",
        )
        service = []
        for i in range(8):
            per = []
            for step, j in enumerate(selected, 10):
                if video:
                    r = j["ranks"][i]
                    check(r["rank"] == i, "rank drift")
                    t = j["T_ms"] / 1000
                    active = r["active_ms"] / 1000
                    wait = math.fsum(
                        z["cw_wait_ms"] + z["reset_ms"] for z in r["phases"]
                    )
                    service.extend(
                        z["duration_ms"]
                        for a in r["phases"]
                        for z in a["transitions"]
                        if i == z["rank"]
                    )
                else:
                    r = j["records"][i]["timer"]
                    t = j["iter_ts"]
                    active = r["active_ms"] / 1000
                    wait = r["cw_wait_ms"]
                    if not i:
                        service.extend(
                            v["duration_ms"]
                            for key in ("receipt", "terminal_reset")
                            if (v := j.get(key)) and v["clock_writes"]
                        )
                check(0 <= active <= t and t > 0 and wait >= 0, "active clock or wait")
                per.append(
                    dict(
                        index=step,
                        active_s=active,
                        bubble_s=t - active,
                        wall_s=t,
                        wait_ms=wait,
                    )
                )
            ranks.append(
                dict(
                    rank=i,
                    **{
                        k: math.fsum(q[k] for q in per)
                        for k in ["active_s", "bubble_s", "wall_s", "wait_ms"]
                    },
                    inputs=per,
                )
            )
        check(
            math.isclose(
                math.fsum(g["bubble_s"] for g in ranks), tot["B_gpu_s"], abs_tol=1e-7
            )
            and math.isclose(
                math.fsum(g["wait_ms"] for g in ranks), tot["cw_wait_ms"], abs_tol=1e-6
            ),
            "accounting drift",
        )
        arms[arm] = dict(
            ranks=ranks,
            controller_vectors=len(service),
            controller_sum_ms=math.fsum(service),
            controller_median_ms=median(service) if service else None,
            controller_max_ms=max(service, default=None),
        )
    return dict(
        run=n,
        code_sha=trial["code_sha"],
        journal_sha256=digest(path.read_bytes()),
        receipt_sha256=digest(src.read_bytes()),
        definition="Per rank, B = common T minus active. Active uses "
        + (
            "synchronized full VAE and DiT phase spans"
            if video
            else "CUDA event compute intervals excluding communication"
        )
        + ". No kernel-union claim. Controller service uses one copy of each changed vector including resets. This can overlap workload and is not added to elapsed time.",
        arms=arms,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=int)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    write(a.out, analyze(a.run))

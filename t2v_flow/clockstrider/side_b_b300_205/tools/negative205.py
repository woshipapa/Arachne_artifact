"""No-action W8 control. Describe spread, preserve every paired sample."""

import argparse
import math
from statistics import median
from collections import Counter
from audit205_b300 import ROOT, EXP, load, lines, check
from audit205_cell import write


def analyze(n):
    base = ROOT / "results" / EXP / f"run-{n}" / "artifacts/outputs"
    info = load(base / "details.json")
    check(
        info["block"]["negative_control"]
        and info["block"]["expected_guarded_abstention"],
        "not Balanced",
    )
    source = lines(base / "iter_progress.jsonl")
    data = [x for x in source if x["kind"] == "iteration"]
    check(
        len(data) == 300
        and Counter(x["index"] for x in data) == dict.fromkeys(range(60), 5)
        and all(
            x["clock_writes"] == 0
            and not any(x["requested"])
            and not any(x["planned"])
            and not x["feedback"]
            for x in data
        ),
        "unexpected actuation",
    )
    rows = []
    for i in range(10, 60):
        series = [x for x in data if x["index"] == i]
        check(
            len(series) == 5 and len(set(x["arm"] for x in series)) == 5,
            "incomplete input",
        )
        (ref,) = [x for x in series if x["arm"] == "Base"]

        def tpre(d):
            return max(r["timer"]["pre_dp_ms"] for r in d["records"])

        for pos, x in enumerate(series):
            check(
                [v["slots"] for v in x["records"]]
                == [v["slots"] for v in ref["records"]],
                "slot drift",
            )
            t = (x["iter_ts"] - ref["iter_ts"]) * 1000
            pre = tpre(x) - tpre(ref)
            rows.append(
                dict(
                    i=i,
                    arm=x["arm"],
                    slot=pos + 1,
                    previous=series[pos - 1]["arm"] if pos else "first",
                    earlier=pos < series.index(ref),
                    delta_ms=t,
                    delta_pre_dp_ms=pre,
                    remaining_ms=t - pre,
                    delta_j=x["iter_es"] - ref["iter_es"],
                    delta_b=x["d49"]["bubble_gpu_s"] - ref["d49"]["bubble_gpu_s"],
                    max_loss_diff=max(
                        abs(a["loss"] - b["loss"])
                        for a, b in zip(x["records"], ref["records"], strict=True)
                    ),
                    peak_temp=max(
                        q["post_window_sample"]["temp_c"] for q in x["records"]
                    ),
                )
            )

    def cut(z):
        return dict(
            n=len(z),
            delta_ms=math.fsum(q["delta_ms"] for q in z),
            median_ms=median(q["delta_ms"] for q in z),
            delta_pre_dp_ms=math.fsum(q["delta_pre_dp_ms"] for q in z),
            remaining_ms=math.fsum(q["remaining_ms"] for q in z),
            delta_j=math.fsum(q["delta_j"] for q in z),
            slower=sum(q["delta_ms"] > 0 for q in z),
        )

    results = {}
    for a in dict.fromkeys(k["arm"] for k in rows):
        group = [q for q in rows if q["arm"] == a]
        check(
            len(group) == 50
            and set(Counter(q["slot"] for q in group).values()) == {10}
            and set(Counter(q["previous"] for q in group).values()) == {10},
            "imbalance",
        )
        results[a] = dict(
            all=cut(group),
            slot=[cut([q for q in group if q["slot"] == p]) for p in range(1, 6)],
            previous={
                p: cut([q for q in group if q["previous"] == p])
                for p in sorted({q["previous"] for q in group})
            },
            max_loss_diff=max(r["max_loss_diff"] for r in group),
            extremes=sorted(group, key=lambda x: -abs(x["delta_ms"]))[:5],
        )
    return dict(
        run=n,
        code_sha=info["sha"],
        scope="Control only. Signed paired differences to Base, all fifty inputs. Residual after subtracting the difference in maximum pre-DP CUDA durations is descriptive. It includes launch, submission, communication and tail effects. No inference of cause. Order splits retain paired Base observations.",
        arms=results,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int)
    n = parser.parse_args().n
    dest = ROOT / "docs/research/checks/cs114" / f"205-{n}" / "balanced.json"
    answer = analyze(n)
    write(dest, answer)
    for name, z in answer["arms"].items():
        print(
            name,
            z["all"],
            z["max_loss_diff"],
            [(v["i"], round(v["delta_ms"], 1)) for v in z["extremes"]],
        )

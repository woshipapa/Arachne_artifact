"""Paired diagnostics of identical-command windows. Never trim the main totals."""

from math import fsum
from statistics import median
from replay58 import ratios
from policy58 import action


def compare(log, plan):
    obs = {(d["arm"], d["iter"]): d for d in log if not d["warmup"]}
    result = []
    for arm, ref in (("L2-only", "Base"), ("L2-open", "L1"), ("L2-full", "L1")):
        if (arm, 59) not in obs:
            continue
        for active in (False, True):
            ids = []
            for i in range(10, 60):
                current, base = obs[arm, i], obs[ref, i]
                assert not base["clock_writes"] and not any(base["targets_mhz"])
                assert bool(current["clock_writes"]) == any(current["targets_mhz"])
                assert current["FLOP_r"] == base["FLOP_r"] == 1
                assert current["logical_flops"] == base["logical_flops"]
                record = plan["records"][i]
                assert action(record, arm)[0] == action(record, ref)[0]
                if bool(current["clock_writes"]) == active:
                    ids.append(i)
            if not ids:
                continue

            def costs(name):
                return {
                    k: fsum(obs[name, i][k] for i in ids)
                    for k in ["T_iter_ms", "E_iter_j", "B_gpu_s"]
                }

            c, b = costs(arm), costs(ref)
            result.append(
                dict(
                    arm=arm,
                    ref=ref,
                    writes=active,
                    ids=ids,
                    totals=c,
                    control=b,
                    delta_pct=ratios(c, b),
                    median_ms=median(
                        obs[arm, i]["T_iter_ms"] - obs[ref, i]["T_iter_ms"] for i in ids
                    ),
                    faster=sum(
                        obs[arm, i]["T_iter_ms"] < obs[ref, i]["T_iter_ms"] for i in ids
                    ),
                )
            )
        assert sorted(i for r in result if r["arm"] == arm for i in r["ids"]) == list(
            range(10, 60)
        )
    return result


def table(pairs, line=print):
    line("")
    line("#### 同一放置下按实际频率写入分组")
    line("")
    line("|配对|写入非零频点|轮数|较快轮数|时间差中位数 ms|ΔT / ΔE / ΔP / ΔB|")
    line("|---|---|---:|---:|---:|---:|")
    for r in pairs:
        d = r["delta_pct"]
        delta = " / ".join(
            f"{d[k]:+.3f}%" if d[k] is not None else "—"
            for k in ("T_iter_ms", "E_iter_j", "P_avg_w", "B_gpu_s")
        )
        label = "是" if r["writes"] else "否"
        line(
            f"|{r['arm']} 对 {r['ref']}|{label}|{len(r['ids'])}|{r['faster']}|{r['median_ms']:+.3f}|{delta}|"
        )
    line("")
    line(
        "组内用同一批输入分别求和再取比值。无写入只表示本轮未设非零频点，不能排除上一轮、顺序、缓存或系统状态影响。子集由实际动作决定，仅用于诊断，不据此推算全组调频收益。"
    )

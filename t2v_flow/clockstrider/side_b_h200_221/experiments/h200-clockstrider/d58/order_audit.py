"""Predeclared paired order diagnostics. Never edit or refit from these rows."""

from collections import Counter, defaultdict
from pathlib import Path
from math import fsum
from statistics import fmean
import json
import sys

from order58 import design, original, order
from package58 import EXP
from plan58 import base_dir, check_list, committed, root, seal
from register import read, write, filehash, ARMS
from replay58 import ratios

FIELDS = ("T_iter_ms", "E_iter_j", "P_avg_w")
SUMS = ("T_iter_ms", "E_iter_j", "B_gpu_s")


def describe(rows, sequences=None):
    assert len(rows) == 250
    sequences = sequences or design()
    cells = {(x["arm"], x["iter"]): x for x in rows}
    assert len(cells) == 250
    byslot, bypair, boundary = [defaultdict(list) for _ in range(3)]
    parts = defaultdict(list)
    contrasts = defaultdict(list)
    events = []
    prev = None
    for j, x in enumerate(rows):
        i, k = divmod(j, 5)
        idx = i + 10
        arm = sequences[i][k]
        assert (arm, idx, k) == (x["arm"], x["iter"], x["position"])
        assert not x["warmup"] and x["measured_iter"] == i
        assert bool(x["clock_writes"]) == any(x["targets_mhz"])
        assert arm not in ("L1", "Base") or not x["clock_writes"]
        prior = prev["arm"] if prev else "warmup"
        status = (
            ("written" if prev["clock_writes"] else "unwritten") if prev else "warmup"
        )
        avg = {f: fmean(cells[a, idx][f] for a in ARMS) for f in FIELDS}
        e = dict(
            index=idx,
            arm=arm,
            position=k + 1,
            pre=prior,
            prior_write=None if not prev else bool(prev["clock_writes"]),
            written=x["clock_writes"] > 0,
            writes=x["clock_writes"],
            pct={f: 100 * (x[f] / avg[f] - 1) for f in FIELDS},
        )
        events.append(e)
        byslot[k + 1].append(e)
        (bypair if k else boundary)[prior, arm].append(e)
        dims = dict(
            block=str(i // 10 + 1),
            position=str(k + 1),
            prior_write=status,
            sequence="/".join(sequences[i]),
        )
        for dim, key in dims.items():
            parts[arm, dim, key].append(idx)
        if arm in ("L2-only", "L2-open", "L2-full") and not e["written"]:
            ref = "Base" if arm == "L2-only" else "L1"
            compare = cells[ref, idx]
            assert compare["clock_writes"] == 0 and k != compare["position"]
            contrasts[
                arm, ref, "before" if k < compare["position"] else "after"
            ].append(idx)
        prev = x

    def centered(entries):
        return dict(
            n=len(entries),
            writes=sum(v["writes"] for v in entries),
            prev_wrote=sum(v["prior_write"] is True for v in entries),
            pct={f: fmean(v["pct"][f] for v in entries) for f in FIELDS},
        )

    def paired(arm, ref, ids):
        def sums(a):
            return {f: fsum(cells[a, i][f] for i in ids) for f in SUMS}

        assert len(set(ids)) == len(ids)
        if not ids:
            return dict(arm=arm, ref=ref, ids=[], n=0, delta=None)
        current, control = sums(arm), sums(ref)
        return dict(
            arm=arm,
            ref=ref,
            ids=ids,
            n=len(ids),
            current=current,
            control=control,
            delta=ratios(current, control),
        )

    assert len(byslot) == 5 and all(
        Counter(v["arm"] for v in g) == Counter({a: 10 for a in ARMS})
        for g in byslot.values()
    )
    assert len(bypair) == 20 and all(
        len(g) == 10 and p != a for (p, a), g in bypair.items()
    )
    assert sum(map(len, boundary.values())) == 50
    for a in ARMS:
        for dim in dims:
            assert sorted(
                i
                for (arm, d, _), ids in parts.items()
                if a == arm and dim == d
                for i in ids
            ) == list(range(10, 60))

    return dict(
        slots=[dict(position=k, **centered(v)) for k, v in sorted(byslot.items())],
        neighbors=[
            dict(previous=p, arm=a, **centered(v))
            for (p, a), v in sorted(bypair.items())
        ],
        boundaries=[
            dict(previous=p, arm=a, **centered(v))
            for (p, a), v in sorted(boundary.items())
        ],
        splits=[
            dict(dim=d, key=k, **paired(a, "Base", v))
            for (a, d, k), v in sorted(parts.items())
        ],
        no_command=[
            dict(direction=when, **paired(a, ref, contrasts[a, ref, when]))
            for a, ref in (("L2-only", "Base"), ("L2-open", "L1"), ("L2-full", "L1"))
            for when in ("before", "after")
        ],
        events=events,
    )


def render(raw, out):
    check_list(raw)
    meta = read(raw / "receipt.json")
    assert meta["process_pass"]
    plan_path = root() / meta["plan"]
    assert filehash(plan_path) == meta["plan_sha256"]
    plan = read(plan_path)
    assert original(plan_path, plan) != plan_path
    path = raw / sorted(meta["sites"])[0] / EXP / "iter_progress.jsonl"
    rows = [json.loads(line) for line in path.open()]
    assert len(rows) == 300 and all(x["warmup"] for x in rows[:50])
    assert [(x["iter"], x["arm"]) for x in rows[50:]] == order(plan)
    data = describe(rows[50:], plan["chronology"]["sequences"])
    data.update(
        manifest=filehash(raw / "SHA256SUMS"),
        progress=filehash(path),
        preregistered=committed(base_dir() / "ORDER-AUDIT.md"),
    )
    out.mkdir(parents=True)
    write(out / "order.json", data)
    with (out / "README.md").open("x") as f:

        def p(s=""):
            print(s, file=f)

        def deltas(r):
            d = r["delta"]
            if d is None:
                return "—"
            return " / ".join(
                f"{d[k]:+.3f}%" if d[k] is not None else "—"
                for k in FIELDS + ("B_gpu_s",)
            )

        p(f"### {raw.name} · 执行顺序偏差核查")
        p()
        p(
            "每个位置各组各出现 10 次，同一输入的任意有向相邻组对各出现 10 次。下列偏差为当轮值相对同一输入五组均值的百分比，再按位置取算术平均。第一条的前序为预热，单列且不算作前序写入。"
        )
        p()
        p("|位置|轮数|时间偏差|能耗偏差|功率偏差|写入次数|前序有实际写入的轮数|")
        p("|---:|---:|---:|---:|---:|---:|---:|")
        for r in data["slots"]:
            bias = "|".join(f"{r['pct'][k]:+.3f}%" for k in FIELDS)
            p(f"|{r['position']}|{r['n']}|{bias}|{r['writes']}|{r['prev_wrote']}|")
        p()
        p(
            "同一放置、均无非零频点时，按本组在对照组之前或之后分层。下列百分比均为同输入总量之比减一。"
        )
        p()
        p("|配对|本组顺序|输入数|ΔT / ΔE / ΔP / ΔB|")
        p("|---|---|---:|---|")
        for r in data["no_command"]:
            when = "在前" if r["direction"] == "before" else "在后"
            p(f"|{r['arm']} 对 {r['ref']}|{when}|{r['n']}|{deltas(r)}|")
        p()
        p("|输入块|L2-full 对 Base 的 ΔT / ΔE / ΔP / ΔB|")
        p("|---:|---|")
        for r in data["splits"]:
            if r["dim"] == "block" and r["arm"] == "L2-full":
                p(f"|{r['key']}|{deltas(r)}|")
        p()
        p(
            "[详细表](order.json)含全部前序组合、跨输入边界、五组顺序及逐输入记录。输入组成、前序状态与实际动作可能影响差值。仅作描述，不用于调整 50 输入主表、归因或重新拟合。"
        )
    seal(out)


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))

"""Rank-local shape exposure in recorded execution order. No correction or fitting."""

import gzip
import json
import math
from pathlib import Path
from statistics import fmean
import sys

from register import ARMS, read, write, filehash
from plan58 import base_dir, check_list, committed, root, seal
from order58 import warmup_order, order, original
from policy58 import action
from package58 import EXP
from replay58 import ratios
from video_inputs import tokens

T, E, W, B = ("T_iter_ms", "E_iter_j", "P_avg_w", "B_gpu_s")
FIELDS = (T, E, W, B)
PAIRS = [(a, "Base") for a in ARMS[1:]] + [("L2-full", a) for a in ("L1", "L2-open")]


def video_keys(shape, width):
    b, f, h, w = shape
    return dict(
        VAE=("VAE", b, math.ceil(math.ceil(f / 4) / width), h, w),
        DIT=("DIT", b, math.ceil(tokens(shape) / width), width),
    )


def observed_shapes(task, event, source):
    op = task["args"]["task_type"]
    width = len(task["gpus"])
    if op == "decoder":
        lengths = [source["lengths"][j] for j in task["slots"]]
        assert event["lengths"] == lengths and event["slots"] == task["slots"]
        assert event["sp"] == width and all(s % width == 0 for s in lengths)
        return [(op, s, width) for s in lengths]
    shape = source["shapes"][task["slot"]]
    assert shape == task["shape"] and op in ("VAE", "DIT")
    key = video_keys(shape, width)[op]
    if op == "DIT":
        assert key[2] == event["local_tokens"]
    else:
        assert int(key[2] >= 3) == event["temporal"]
    return [key]


def admitted(plan, probe):
    n = plan["world"]
    assert len(probe["records"]) == n and probe["sp"] == 1
    assert all(r["error"] is None for r in probe["records"])
    seen = [set() for _ in range(n)]
    if plan["kind"] == "flex":
        size = max(v for r in plan["records"] for v in r["source"]["lengths"])
        assert probe["length"] == size
        for s in seen:
            s.add(("decoder", size, 1))
    else:
        assert probe["shape"] == plan["largest"]
        seen[0].update(video_keys(plan["largest"], 1).values())
    return seen


def inspect_row(row, detail, rec, seen):
    tasks, _ = action(rec, row["arm"])
    assert row["iter"] == rec["source"]["index"] == detail["iter"]
    assert row["arm"] == detail["arm"] and row["warmup"] == detail["warmup"]
    ranks = detail["raw"]
    n = len(seen)
    assert len(ranks) == n and row["FLOP_r"] == 1
    assert sum(r["mj"] for r in ranks) / 1e3 == row[E]
    assert max(r["ns"] for r in ranks) / 1e6 == row[T]
    identity = []
    fresh = []
    occurrences = 0
    for i, r in enumerate(ranks):
        assert i == r["rank"]
        assert sum(r["d49_ns"].values()) == max(v["ns"] for v in ranks)
        trace = []
        for e in r["phases"]:
            t = tasks[e["i"]]
            assert i in t["gpus"]
            keys = observed_shapes(t, e, rec["source"])
            for key in keys:
                occurrences += 1
                if key not in seen[i]:
                    fresh.append((i, *key))
                    seen[i].add(key)
            trace.append(
                (tuple(t["gpus"]), tuple(t.get("slots", [t.get("slot")])), tuple(keys))
            )
        identity.append(tuple(trace))
    assert row["clock_writes"] + row["clock_resets"] == sum(
        len(r["writes"]) for r in ranks
    )
    portions = {
        k: row["d49_ns"][k] / 1e6 / n
        for k in ("active", "sync", "handoff", "tail", "clock")
    }
    assert math.isclose(math.fsum(portions.values()), row[T], abs_tol=1e-8)
    cuda = {}
    if "cuda_intervals_ms" in ranks[0]:
        for key in ("active_ms", "a2a_wait_ms", "dp_ar_wait_ms"):
            cuda[key] = fmean(r["cuda_intervals_ms"].get(key, 0) for r in ranks)
    else:
        cuda["a2a_ms"] = fmean(r["a2a_ms"] for r in ranks)
    return (
        tuple(identity),
        dict(
            index=row["iter"],
            arm=row["arm"],
            warmup=row["warmup"],
            position=row.get("position"),
            signatures=occurrences,
            new=len(fresh),
            first=fresh,
            counts_by_rank=[len(a) for a in seen],
            writes=row["clock_writes"],
            resets=row["clock_resets"],
            feedback=row["feedback_evals"],
            rewrites=row["rewrites"],
            rollbacks=row["rollbacks"],
            steps=row["step_downs"],
            times=portions,
            events=cuda,
            **{k: row[k] for k in FIELDS},
        ),
    )


def summarize(rows):
    if not rows:
        return dict(n=0)
    totals = {
        k: sum(r[k] for r in rows)
        for k in (
            "signatures",
            "new",
            "feedback",
            "rewrites",
            "rollbacks",
            "steps",
            "writes",
            "resets",
        )
    }
    return dict(
        n=len(rows),
        **totals,
        new_windows=sum(r["new"] > 0 for r in rows),
        deviation={k: fmean(v["pct"][k] for v in rows) for k in (T, E)},
        times={k: fmean(v["times"][k] for v in rows) for k in rows[0]["times"]},
        events={k: fmean(v["events"][k] for v in rows) for k in rows[0]["events"]},
    )


def ratio(left, right):
    assert len(left) == len(right)
    if not left:
        return None

    def total(rows):
        return {k: math.fsum(v[k] for v in rows) for k in (T, E, B)}

    return ratios(total(left), total(right))


def partition(visible, traces):
    assert len(visible) == len(traces) == 250
    equal = []
    for i in range(50):
        group = visible[5 * i : 5 * (i + 1)]
        assert sorted(v["arm"] for v in group) == sorted(ARMS)
        assert all(
            t["index"] == 10 + i and t["position"] == j and not t["warmup"]
            for j, t in enumerate(group)
        )
        for v in group:
            v["pct"] = {
                k: 100 * (v[k] / fmean(a[k] for a in group) - 1) for k in (T, E)
            }
        if len(set(traces[5 * i : 5 * (i + 1)])) == 1 and not any(
            a["writes"] or a["resets"] for a in group
        ):
            assert not any(t["new"] for t in group[1:])
            equal.append(group)
    groups = {}
    for name, key in [
        ("arm", lambda v: v["arm"]),
        ("slot", lambda v: v["position"] + 1),
        ("block", lambda v: v["index"] // 10),
        ("new", lambda v: "seen" if not v["new"] else "first"),
        ("slot_block", lambda v: (v["position"] + 1, v["index"] // 10)),
        ("arm_new", lambda v: (v["arm"], int(v["new"] > 0))),
        ("slot_new", lambda v: (v["position"] + 1, int(v["new"] > 0))),
    ]:
        group = {}
        for v in visible:
            group.setdefault(key(v), []).append(v)
        groups[name] = [dict(key=k, **summarize(group[k])) for k in sorted(group)]
    assert (
        all(v["n"] == 10 for v in groups["slot_block"])
        and len(groups["slot_block"]) == 25
    )
    comparisons = []
    for part in ("all", "first", "seen"):
        sample = [
            g for g in equal if part == "all" or (g[0]["new"] > 0) == (part == "first")
        ]
        first, second = ([g[i] for g in sample] for i in (0, 1))
        comparisons.append(
            dict(
                kind=part,
                ids=[g[0]["index"] for g in sample],
                n=len(sample),
                first=summarize(first),
                second=summarize(second),
                delta=ratio(first, second),
            )
        )
    sensitivity = []
    for a, b in PAIRS:

        def sub(allowed):
            left = [t for t in visible if t["arm"] == a and t["index"] // 10 in allowed]
            right = [
                t for t in visible if t["arm"] == b and t["index"] // 10 in allowed
            ]
            assert [v["index"] for v in left] == [v["index"] for v in right]
            assert len(left) == 10 * len(allowed)
            return ratio(left, right)

        blocks = set(range(1, 6))
        sensitivity.append(
            dict(
                arm=a,
                reference=b,
                total=sub(blocks),
                omit=[sub(blocks - {k}) for k in sorted(blocks)],
                blocks=[sub({k}) for k in sorted(blocks)],
            )
        )
    return dict(
        splits=groups, exact=comparisons, sensitivity=sensitivity, windows=visible
    )


def render(raw, out):
    check_list(raw)
    report = base_dir() / "reports" / raw.name
    check_list(report)
    audit = read(report / "audit.json")
    manifest = filehash(raw / "SHA256SUMS")
    assert (
        audit["manifest"] == manifest
        and audit["progress"] == 300
        and audit["measured"] == 250
    )
    meta = read(raw / "receipt.json")
    assert meta["process_pass"] and audit["plan"] == meta["plan"]
    file = root() / meta["plan"]
    assert filehash(file) == meta["plan_sha256"]
    plan = read(file)
    assert plan["canonical"] and original(file, plan) != file
    path = raw / sorted(meta["sites"])[0] / EXP
    seen = admitted(plan, read(path / "max-shape.json"))
    init = [sorted(x) for x in seen]
    data = []
    traces = []
    primed = 0
    expected = warmup_order(plan) + order(plan)
    with (
        (path / "iter_progress.jsonl").open() as log,
        gzip.open(path / "rank-audit.jsonl.gz") as ranks,
    ):
        for (i, arm), a, b in zip(expected, log, ranks, strict=True):
            r = json.loads(a)
            assert (r["iter"], r["arm"]) == (i, arm)
            if len(data) == 50 and "video_init" in plan["chronology"]:
                from video_init58 import coverage as video_coverage

                triples = video_coverage(plan, read(path / "video-init.json"))
                assert audit["video_init"]["unique"] == len(triples)
                for shape, va, dt in triples:
                    for op, team in [("VAE", va), ("DIT", dt)]:
                        k = video_keys(shape, len(team))[op]
                        for rank in team:
                            primed += int(k not in seen[rank])
                            seen[rank].add(k)
            if len(data) == 50 and "shape_init" in plan["chronology"]:
                from primes58 import coverage

                shapes = coverage(plan, read(path / "shape-init.json"))
                assert audit["shape_init"]["unique"] == len(shapes)
                for w, length, team in shapes:
                    for rank in team:
                        key = ("decoder", length, w)
                        primed += int(key not in seen[rank])
                        seen[rank].add(key)
            s, v = inspect_row(r, json.loads(b), plan["records"][i], seen)
            data.append(v)
            traces.append(s)
    result = partition(data[50:], traces[50:])
    if "shape_init" in plan["chronology"] or "video_init" in plan["chronology"]:
        result["primed_new"] = primed
        assert not any(t["new"] for t in data[50:])
    assert primed + sum(len(x) for x in init) + sum(t["new"] for t in data) == sum(
        len(z) for z in seen
    )
    result.update(
        manifest=manifest,
        plan=filehash(file),
        registration=committed(base_dir() / "SHAPE-AUDIT-1.md"),
        warmup=data[:50],
        admission=init,
        report=filehash(report / "SHA256SUMS"),
    )
    for s in result["sensitivity"]:
        if s["reference"] == "Base":
            assert s["total"] == audit["arms"][s["arm"]]["delta_pct"]
    out.mkdir(parents=True)
    write(out / "shapes.json", result)
    with (out / "README.md").open("x") as f:

        def p(t=""):
            print(t, file=f)

        def values(d, fields=FIELDS):
            return " / ".join(
                f"{d[k]:+.3f}%" if d[k] is not None else "—" for k in fields
            )

        p(f"# {raw.name} 逐卡形状与位置敏感性")
        p()
        p(
            "按[诊断登记](../../SHAPE-AUDIT-1.md)区分首次和重复的形状。计数包括各卡独立首次出现，准入和预热只更新已见集合。偏差为当轮相对同输入五组均值的百分比。新键不代表已观测的缓存缺失或编译行为。"
        )
        p()
        p("|分组|值|窗口|有新键窗口|新键 / 卡次|写入|改写 / 回滚|T / E 平均偏差|")
        p("|---|---|---:|---:|---:|---:|---:|---:|")
        for label, k in [
            ("组别", "arm"),
            ("位置", "slot"),
            ("十输入块", "block"),
            ("是否首见", "new"),
        ]:
            for v in result["splits"][k]:
                p(
                    f"|{label}|{v['key']}|{v['n']}|{v['new_windows']}|{v['new']} / {v['signatures']}|{v['writes']}|{v['rewrites']} / {v['rollbacks']}|{values(v['deviation'], (T, E))}|"
                )
        p()
        p("## 相同任务与放置，五组均未写频或复位")
        p()
        p(
            "比较第一位置和第二位置的总量。按第一位置是否遇到新形状分层。即使未写频，也可能有参数状态、顺序、前序时钟或设备状态差异。"
        )
        p()
        for r in result["exact"]:
            p(
                f"- {r['kind']} 共 {r['n']} 个输入。"
                + (
                    "ΔT / ΔE / ΔP / ΔB 为 " + values(r["delta"]) + "。"
                    if r["delta"]
                    else "无配对。"
                )
            )
        same = result["exact"][0]
        if same["n"]:
            p()
            names = list(same["first"]["times"]) + list(same["first"]["events"])
            p(
                "第一和第二位置分别按卡、窗口取平均，单位 ms。前五列为 D49 主机时段，此后的事件可与主机重叠。"
            )
            p()
            p("|位置|" + "|".join(names) + "|")
            p("|---|" + "---:|" * len(names))
            for label, key in (("第一", "first"), ("第二", "second")):
                row = {**same[key]["times"], **same[key]["events"]}
                p("|" + label + "|" + "|".join(f"{row[z]:.3f}" for z in names) + "|")
            p()
            p("|输入|位置 1 至 5|新键|第一对第二 ΔT / ΔE / ΔP / ΔB|")
            p("|---:|---|---:|---:|")
            for idx in same["ids"]:
                rows = [x for x in result["windows"] if x["index"] == idx]
                p(
                    f"|{idx}|{' / '.join(x['arm'] for x in rows)}|{rows[0]['new']}|{values(ratio(rows[:1], rows[1:2]))}|"
                )
        p()
        p("## 五个十输入块的描述统计")
        p()
        p(
            "负值块数按 T、E 各自计算。范围为依次留出每个完整块后其余四块的总量比变化。主表仍使用全体五十个输入。"
        )
        p()
        p("|组别对照|全部 ΔT / ΔE|下降块数 T / E|留一块 ΔT 范围|留一块 ΔE 范围|")
        p("|---|---:|---:|---:|---:|")
        for r in result["sensitivity"]:

            def limits(k):
                seq = [g[k] for g in r["omit"]]
                return f"{min(seq):+.3f}% 至 {max(seq):+.3f}%"

            sign = " / ".join(str(sum(v[k] < 0 for v in r["blocks"])) for k in (T, E))
            p(
                f"|{r['arm']} 对 {r['reference']}|{values(r['total'], (T, E))}|{sign}|{limits(T)}|{limits(E)}|"
            )
        p()
        p(
            "[逐窗口和全部分层](shapes.json)及[原始窗口](../../raw/"
            + raw.name
            + ")。诊断保留原始告警，不改变主表，不据此调整价格、权重或执行顺序。"
        )
    seal(out)


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))

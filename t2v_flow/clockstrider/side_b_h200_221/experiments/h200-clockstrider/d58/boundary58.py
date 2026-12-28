"""Audit, without moving, local D49 and NVML cuts for asynchronous clock calls."""

from collections import Counter
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import statistics
import sys

from package58 import EXP
from clock_segments import physical
from plan58 import check_list, committed, seal
from register import ARMS, filehash, read, write


def inspect_rank(meter, rank, following):
    a, b, pre, post = (meter[k] for k in ("a", "b", "pre", "post"))
    assert pre <= a < b <= post
    assert (a, b, meter["i"]) == (rank["a"], rank["b"], rank["i"])
    assert rank["meter_ns"] == [a - pre, post - b]
    assert rank["ns"] == b - a and rank["mj"] == meter["e1"] - meter["e0"] >= 0
    if following:
        assert post <= following["pre"] and following["i"] == meter["i"] + 1
    samples = [q for q in meter["points"] if a <= q[0] <= b]
    assert len(samples) == rank["n"]
    stats = Counter(
        samples=len(samples),
        c4=sum(bool(t[3] & 4) for t in samples),
        over_700W=sum(t[2] > 700000 for t in samples),
        over_600W=sum(t[2] > 600000 for t in samples),
        mj=rank["mj"],
    )
    assert stats["c4"] == rank["c4"]
    entries = []
    writes = rank["writes"]
    for j, (cmd, phases, phase) in enumerate(physical(rank)):
        assert cmd is writes[j]
        target = cmd["target"]
        lo, hi = phase["start"], phase["end"]
        assert a <= lo <= hi <= b
        submit, start, end = (cmd[k] for k in ("submitted", "start", "end"))
        assert a <= submit <= b and submit <= start <= end
        assert (cmd["queue_ns"], cmd["call_ns"]) == (start - submit, end - start)
        if j:
            assert writes[j - 1]["end"] <= start
        if target:
            assert str(phase["i"]) == cmd["phase"]
            assert submit <= hi
            hits = [
                t[0] for t in samples if lo <= t[0] <= hi and abs(t[1] - target) <= 15
            ]
            assert len(hits) == phase["observed"]
        else:
            if "terminal" in phase:
                from terminal.evidence import marker

                assert phase is rank["phases"][-1]
                marker(phase, cmd)
            else:
                assert submit >= hi
            hits = []
        late = end > b
        cross = end >= following["pre"] if following else None
        entry = dict(
            rank=rank["rank"],
            ordinal=meter["i"],
            task=phase["i"],
            target=target,
            queue_ns=start - submit,
            service_ns=end - start,
            in_meter_service_ns=max(min(b, end) - start, 0),
            beyond_b_ns=max(0, end - b),
            beyond_post_ns=max(0, end - post),
            seen_in_phase=len(hits),
            seen_after_return=sum(t >= end for t in hits),
            returned_after_phase=bool(target and end > hi),
            late=late,
            crosses_next=cross,
            to_next_pre_ns=(following["pre"] - end) if following else None,
            gap_mj=(following["e0"] - meter["e1"]) if following else None,
            reasons=[
                name
                for name, flag in (
                    ("queue_gt_5ms", start - submit > 5000000),
                    ("outside_local_meter", late),
                    ("crosses_next", cross),
                )
                if flag
            ],
        )
        if "superseded_reset" in cmd:
            superseded = cmd["superseded_reset"]
            entry["superseded_reset"] = superseded
            if superseded["queue_ns"] > 5000000:
                entry["reasons"].append("superseded_queue_gt5")
        if target and len(phases) > 1:
            continued = []
            for tail in phases[1:]:
                assert hi <= tail["start"] < tail["end"] <= b
                keep = [
                    s[0]
                    for s in samples
                    if tail["start"] <= s[0] <= tail["end"] and abs(s[1] - target) <= 15
                ]
                assert len(keep) == tail["observed"]
                continued.append(
                    dict(
                        task=tail["i"],
                        samples=len(keep),
                        after_return=sum(t >= end for t in keep),
                        handoff_ns=tail["start"] - hi,
                    )
                )
                hi = tail["end"]
            entry["continued"] = continued
            if not hits or not all(v["samples"] for v in continued):
                entry["reasons"].append("missing_phase_readback")
        entries.append(entry)
    return entries, stats, max((q[2] for q in samples), default=0)


def group(events):
    gaps = [x["to_next_pre_ns"] for x in events if x["to_next_pre_ns"] is not None]
    return dict(
        calls=len(events),
        sets=sum(bool(x["target"]) for x in events),
        seen_in_phase=sum(x["seen_in_phase"] > 0 for x in events),
        seen_after_return=sum(x["seen_after_return"] > 0 for x in events),
        queue_gt_5ms=sum(x["queue_ns"] > 5000000 for x in events),
        service_gt_15ms=sum(x["service_ns"] > 15000000 for x in events),
        median_service_ns=statistics.median(x["service_ns"] for x in events)
        if events
        else None,
        max_service_ns=max((x["service_ns"] for x in events), default=0),
        max_queue_ns=max((x["queue_ns"] for x in events), default=0),
        late=sum(x["late"] for x in events),
        late_set=sum(bool(x["target"]) and x["late"] for x in events),
        crosses_next=sum(bool(x["crosses_next"]) for x in events),
        unpaired_last=sum(x["crosses_next"] is None for x in events),
        min_to_next_pre_ns=min(gaps) if gaps else None,
    )


def audit(raw, dest):
    check_list(raw)
    proof = read(raw / "receipt.json")
    audit_id = committed(raw / "SHA256SUMS")
    assert proof["process_pass"]
    sites = sorted(proof["sites"])
    world = 8 * len(sites)
    source = raw / sites[0] / EXP
    stats = {k: Counter() for k in ARMS}
    peak = Counter()
    all_calls = []
    marked = []

    def decode(handle):
        for line in handle:
            yield json.loads(line)

    with ExitStack() as stack:

        def rows(p):
            return decode(
                stack.enter_context(
                    gzip.open(p, "rt") if p.suffix == ".gz" else p.open()
                )
            )

        streams = [
            rows(raw / sites[j // 8] / EXP / f"telemetry-{j:02d}.jsonl.gz")
            for j in range(world)
        ]
        current = [next(f) for f in streams]
        log = rows(source / "iter_progress.jsonl")
        events = rows(source / "rank-audit.jsonl.gz")
        for j, (x, event) in enumerate(zip(log, events, strict=True)):
            arm = event["arm"]
            assert len(event["raw"]) == world
            assert (x["arm"], x["iter"], x["warmup"]) == (
                arm,
                event["iter"],
                event["warmup"],
            )
            assert x["warmup"] == (j < 50)
            following = [next(f, None) for f in streams]
            assert all((v is None) == (j == 299) for v in following)
            calls = []
            for i, r in enumerate(event["raw"]):
                assert r["rank"] == i and r["i"] == j
                entries, c, m = inspect_rank(current[i], r, following[i])
                if j >= 50:
                    stats[arm].update(c)
                    peak[arm] = max(peak[arm], m)
                calls.extend(
                    dict(v, iter=x["iter"], arm=arm, warmup=x["warmup"])
                    for v in entries
                )
            current = following
            g = group(calls)
            assert (
                g["sets"] == x["clock_writes"]
                and g["calls"] - g["sets"] == x["clock_resets"]
            )
            carried = [t for c in calls for t in c.get("continued", ())]
            dropped = [
                c["superseded_reset"]["queue_ns"]
                for c in calls
                if "superseded_reset" in c
            ]
            assert len(dropped) == x.get("superseded_resets", 0)
            assert max(dropped, default=0) / 1e6 == x.get("slot_wait_ms", 0)
            assert len(carried) == x.get("held_phases", 0)
            assert sum(t["samples"] > 0 for t in carried) == x.get("held_hits", 0)
            assert g["seen_in_phase"] + x.get("held_hits", 0) == x["observed_phases"]
            assert g["max_queue_ns"] / 1e6 == x["cw_wait_ms"]
            assert g["max_service_ns"] / 1e6 == x["cw_call_ms"]
            assert arm not in ("Base", "L1") or not calls
            reasons = sorted({s for t in calls for s in t["reasons"]})
            if reasons:
                marked.append(
                    dict(
                        ordinal=j,
                        arm=arm,
                        iter=x["iter"],
                        warmup=x["warmup"],
                        reasons=reasons,
                    )
                )
            all_calls.extend(calls)
        assert j == 299
    measured = [v for v in all_calls if not v["warmup"]]
    arms = {
        k: dict(
            group([v for v in measured if v["arm"] == k]), **stats[k], peak_mw=peak[k]
        )
        for k in ARMS
    }
    summary = dict(
        name=raw.name,
        code=proof["code"],
        manifest=audit_id,
        world=world,
        warmup=group([v for v in all_calls if v["warmup"]]),
        measured=group(measured),
        arms=arms,
        rank={
            str(i): group([v for v in measured if v["rank"] == i]) for i in range(world)
        },
        marked=marked,
        boundary_pass=not marked,
        calls_sha=None,
    )
    dest.mkdir(parents=True, exist_ok=False)
    write(dest / "calls.json", all_calls)
    summary["calls_sha"] = filehash(dest / "calls.json")
    write(dest / "summary.json", summary)
    with (dest / "README.md").open("x") as f:

        def line(s=""):
            print(s, file=f)

        line(f"# {raw.name} 异步时钟和本卡计量边界")
        line()
        line(
            "逐卡按原始整数纳秒核对全部 300 个窗口。下表只汇总 250 个计量窗口。命令含设频、解锁。读回按任务内至少一次命中目标 ±15 MHz 计数，另列驱动调用返回后仍命中者。超过 600 W 与 700 W 仅作分布统计，功率上限配置按原始记录。"
        )
        line()
        line(
            "|组别|命令|设频 / 读回 / 返回后读回|排队峰值 ms|服务峰值 ms|服务 >15 ms|晚返回 / 其中设频|0x4 / 总样本|>600 / >700 W|峰值 W|"
        )
        line("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for k, v in arms.items():
            line(
                f"|{k}|{v['calls']}|{v['sets']} / {v['seen_in_phase']} / {v['seen_after_return']}|{v['max_queue_ns'] / 1e6:.6f}|{v['max_service_ns'] / 1e6:.6f}|{v['service_gt_15ms']}|{v['late']} / {v['late_set']}|{v['c4']} / {v['samples']}|{v['over_600W']} / {v['over_700W']}|{v['peak_mw'] / 1000:.3f}|"
            )
        line()
        line(
            f"全块附加边界判定为 **{'通过' if not marked else 'HOLD'}**，预热 {sum(t['warmup'] for t in marked)} 个标记窗口，计量 {sum(not t['warmup'] for t in marked)} 个标记窗口。单独列出排队超过 5 ms 或调用晚于本卡 D49 终点的命令。末窗无下一次起点记为缺失。间隔能量包含其他工作，不归入任何组。保持原有全部 T、E、B 和反馈结果。"
        )
        line()
        if marked:
            line("|预热|输入|臂|卡|MHz|排队 ms|服务 ms|晚返回 ms|距下次起点前读表 ms|")
            line("|---|---:|---|---:|---:|---:|---:|---:|---:|")
            for v in all_calls:
                if v["reasons"]:
                    gap = v["to_next_pre_ns"]
                    delay = f"{gap / 1e6:.6f}" if gap is not None else "—"
                    line(
                        f"|{v['warmup']}|{v['iter']}|{v['arm']}|{v['rank']}|{v['target']}|{v['queue_ns'] / 1e6:.6f}|{v['service_ns'] / 1e6:.6f}|{v['beyond_b_ns'] / 1e6:.6f}|{delay}|"
                    )
            line()
        line(
            f"[原始计量](../../raw/{raw.name}) · [逐命令](calls.json) · [分卡统计](summary.json)"
        )
    seal(dest)
    print(raw.name, summary["measured"], len(marked))


if __name__ == "__main__":
    audit(*map(Path, sys.argv[1:]))

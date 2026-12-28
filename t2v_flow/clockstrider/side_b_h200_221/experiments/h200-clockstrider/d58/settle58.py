"""Independent per-command queue diagnosis. Keep physical writes and phase hits apart."""

from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import sys

from clock_segments import continuations, physical, enabled, latest, local_links
from package58 import EXP
from plan58 import base_dir, root, check_list, seal
from policy58 import action
from register import read, write, ARMS, filehash


def delay(w, previous):
    submitted, start, end = (w[k] for k in ("submitted", "start", "end"))
    assert submitted <= start <= end and end - start == w["call_ns"]
    assert start - submitted == w["queue_ns"]
    prior = 0
    if previous is not None:
        assert previous["submitted"] <= submitted and previous["end"] <= start
        prior = max(0, previous["end"] - submitted)
    free = start - submitted - prior
    assert free >= 0 and prior + free == w["queue_ns"]
    return dict(
        occupied_ns=prior, remaining_ns=free, exceeds_limit=start - submitted > 5000000
    )


def summarize(items):
    commands = [v for v in items if v["type"] == "command"]
    flagged = [v for v in commands if v["exceeds_limit"]]
    continued = [v for v in items if v["type"] == "continuation"]
    peaks = [v for v in items if v["type"] == "power"]
    return dict(
        commands=len(commands),
        sets=sum(t["target"] > 0 for t in commands),
        excess=len(flagged),
        busy=sum(v["occupied_ns"] > 0 for v in flagged),
        occupied_ns=sum(v["occupied_ns"] for v in flagged),
        total_delay_ns=sum(v["queue_ns"] for v in flagged),
        same_after_reset=sum(v["same_after_reset"] for v in flagged),
        eligible=sum(v["eligible"] for v in flagged),
        late=sum(v["late"] for v in commands),
        held=len(continued),
        hits=sum(v["hits"] > 0 for v in continued),
        power_gt700w=len(peaks),
        mask_0x4=sum(bool(z["mask"] & 4) for z in peaks),
    )


def analyze(raw):
    check_list(raw)
    meta = read(raw / "receipt.json")
    assert meta["process_pass"]
    edge = base_dir() / "window-audit" / raw.name
    check_list(edge)
    summary = read(edge / "summary.json")
    assert summary["manifest"] == filehash(raw / "SHA256SUMS")
    sites = sorted(meta["sites"])
    folder = raw / sites[0] / EXP
    plan = read(root() / meta["plan"])
    items = []
    with ExitStack() as ctx:
        ranks = ctx.enter_context(gzip.open(folder / "rank-audit.jsonl.gz", "rt"))
        progress = ctx.enter_context((folder / "iter_progress.jsonl").open())
        meters = [
            ctx.enter_context(
                gzip.open(
                    raw / sites[r // 8] / EXP / f"telemetry-{r:02d}.jsonl.gz", "rt"
                )
            )
            for r in range(plan["world"])
        ]
        for j, (s, y) in enumerate(zip(ranks, progress, strict=True)):
            bundle, x = json.loads(s), json.loads(y)
            idx, arm = x["iter"], x["arm"]
            assert (bundle["iter"], bundle["arm"]) == (idx, arm)
            assert (j < 50) == x["warmup"] and idx == j // 5
            tasks, _ = action(plan["records"][idx], arm)
            common = (
                continuations(tasks, x["targets_mhz"])
                if plan["kind"] == "video"
                else {}
            )
            current = []
            for r, stream in zip(bundle["raw"], meters, strict=True):
                m = json.loads(next(stream))
                assert [m[k] for k in ("a", "b", "i")] == [r["a"], r["b"], j]
                base = dict(
                    iter=idx, ordinal=j, arm=arm, warmup=x["warmup"], rank=r["rank"]
                )
                links = (
                    local_links(tasks, x["targets_mhz"], r["rank"])
                    if latest(plan)
                    else common
                )
                writes = r["writes"]
                for order, (cmd, cluster, phase) in enumerate(physical(r)):
                    assert writes[order] is cmd
                    prev = writes[order - 1] if order else None
                    task = phase["i"]
                    h = cmd["target"]
                    repeated = bool(
                        h
                        and order >= 2
                        and not prev["target"]
                        and writes[order - 2]["target"] == h
                    )
                    eligible = bool(h and task in links)
                    assert not eligible or repeated
                    assert not (enabled(plan) and eligible)
                    current.append(
                        dict(
                            base,
                            type="command",
                            task=task,
                            **cmd,
                            **delay(cmd, prev),
                            same_after_reset=repeated,
                            eligible=eligible,
                            late=cmd["end"] > r["b"],
                            previous_target=prev["target"] if prev else None,
                        )
                    )
                    if h:
                        for previous, tail in zip(cluster, cluster[1:]):
                            assert enabled(plan) and links[tail["i"]] == previous["i"]
                            assert (
                                previous["end"] <= tail["start"] < tail["end"] <= r["b"]
                            )
                            current.append(
                                dict(
                                    base,
                                    type="continuation",
                                    task=tail["i"],
                                    target=h,
                                    prior_task=previous["i"],
                                    gap_ns=tail["start"] - previous["end"],
                                    duration_ns=tail["end"] - tail["start"],
                                    hits=tail["observed"],
                                )
                            )
                for stamp, sm, mw, mask in m["points"]:
                    if mw <= 700000 or not r["a"] <= stamp <= r["b"]:
                        continue
                    phases = [t for t in r["phases"] if t["start"] <= stamp <= t["end"]]
                    assert len(phases) <= 1
                    p = phases[0] if phases else {}
                    current.append(
                        dict(
                            base,
                            type="power",
                            ns=stamp,
                            sm=sm,
                            mw=mw,
                            mask=mask,
                            task=p.get("i"),
                            target=p.get("target"),
                            window_writes=sum(bool(t["target"]) for t in writes),
                        )
                    )
            a = summarize(current)
            assert (
                a["sets"] == x["clock_writes"]
                and a["commands"] - a["sets"] == x["clock_resets"]
            )
            assert a["held"] == x.get("held_phases", 0) and a["hits"] == x.get(
                "held_hits", 0
            )
            replaced = [
                v["superseded_reset"]["queue_ns"]
                for v in current
                if "superseded_reset" in v
            ]
            assert len(replaced) == x.get("superseded_resets", 0)
            assert (max(replaced, default=0) > 5000000) == (
                "superseded_queue_gt5" in x["anomalies"]
            )
            assert bool(a["excess"]) == ("clock_queue_gt5" in x["anomalies"])
            items.extend(current)
        assert j == 299 and all(next(t, None) is None for t in meters)
    main = [a for a in items if not a["warmup"]]
    result = summarize(main)
    warmup = summarize([a for a in items if a["warmup"]])
    for actual, key in [(result, "measured"), (warmup, "warmup")]:
        assert (
            actual["commands"] == summary[key]["calls"]
            and actual["late"] == summary[key]["late"]
        )
        assert actual["excess"] == summary[key]["queue_gt_5ms"]
    spans = {arm: summarize([x for x in main if x["arm"] == arm]) for arm in ARMS}
    assert sum(v["power_gt700w"] for v in spans.values()) == sum(
        summary["arms"][a]["over_700W"] for a in ARMS
    )
    return dict(
        manifest=summary["manifest"],
        boundary=filehash(edge / "SHA256SUMS"),
        by_arm=spans,
        measured=result,
        warmup=warmup,
        entries=items,
    )


def emit(raw, dest):
    d = analyze(raw)
    dest.mkdir(parents=True)
    write(dest / "details.json", d)
    with (dest / "README.md").open("x") as f:

        def p(t=""):
            print(t, file=f)

        p(f"# {raw.name} 锁频排队和功率样本复核")
        p()
        p(
            "计量期按串行命令的时间戳，将排队拆成前次调用返回之前和返回之后的时间。前者包括前命令尚未执行的部分，不能与总排队相加。可续持按相邻任务的输入、参与卡组和真实目标单独核对，不能据此估算假想收益。"
        )
        p()
        p(
            "|组别|设频 / 命令|超 5 ms / 前命令未完成|超限排队合计 / 重叠 ms|重设同频 / 符合续持条件|实绩续持 / 命中|晚返回|>700 W / 其中 0x4|"
        )
        p("|---|---:|---:|---:|---:|---:|---:|---:|")
        for k, r in d["by_arm"].items():
            p(
                f"|{k}|{r['sets']} / {r['commands']}|{r['excess']} / {r['busy']}|{r['total_delay_ns'] / 1e6:.4f} / {r['occupied_ns'] / 1e6:.4f}|{r['same_after_reset']} / {r['eligible']}|{r['held']} / {r['hits']}|{r['late']}|{r['power_gt700w']} / {r['mask_0x4']}|"
            )
        p()
        p("## 全部超限和晚返回，包括预热")
        p()
        p("|输入|组别|卡|MHz|排队 ms|前次未完成 ms|剩余 ms|服务 ms|晚返回|")
        p("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in d["entries"]:
            if r["type"] == "command" and (r["exceeds_limit"] or r["late"]):
                p(
                    f"|{r['iter']}|{r['arm']}|{r['rank']}|{r['target']}|{r['queue_ns'] / 1e6:.6f}|{r['occupied_ns'] / 1e6:.6f}|{r['remaining_ns'] / 1e6:.6f}|{r['call_ns'] / 1e6:.6f}|{r['late']}|"
                )
        p()
        p(
            "输入 0 至 9 是预热。余量包括线程排队和调度，不足以判定驱动内部原因。每个超过 700 W 的样本均保留任务内目标、实际频率、掩码及时间。交接或等待区间的目标为空。[明细](details.json)与[原始计量](../../raw/"
            + raw.name
            + ")。"
        )
    seal(dest)


if __name__ == "__main__":
    emit(*map(Path, sys.argv[1:]))

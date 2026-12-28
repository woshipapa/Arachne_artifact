"""Classify previously flagged physical calls. Do not simulate new times or hits."""

from pathlib import Path
import sys
import json

from clock_segments import continuations, local_links, latest, enabled
from plan58 import base_dir, root, check_list, committed, seal
from policy58 import action
from register import read, write
from package58 import EXP


def classify(name):
    raw = base_dir() / "raw" / name
    before = base_dir() / "clock-audit" / name
    for d in (raw, before):
        check_list(d)
    manifest = committed(raw / "SHA256SUMS")
    rec = read(raw / "receipt.json")
    plan = read(root() / rec["plan"])
    assert plan["kind"] == "video" and plan["canonical"]
    assert not latest(plan) and not enabled(plan)
    source = raw / sorted(rec["sites"])[0] / EXP
    progress = list(
        map(json.loads, (source / "iter_progress.jsonl").read_text().splitlines())
    )
    assert len(progress) == 300
    d = read(before / "details.json")
    assert d["manifest"] == manifest
    rows = []
    for cmd in d["entries"]:
        if cmd["type"] != "command" or not cmd["exceeds_limit"]:
            continue
        i, a, r, j = (cmd[k] for k in ("iter", "arm", "rank", "task"))
        x = progress[cmd["ordinal"]]
        assert (i, a) == (x["iter"], x["arm"])
        tasks, _ = action(plan["records"][i], a)
        targets = x["targets_mhz"]
        old = continuations(tasks, targets)
        new = local_links(tasks, targets, r)
        same = cmd["target"] and j in old
        assert bool(same) == cmd["eligible"]
        prev = new.get(j) if cmd["target"] else None
        if prev is not None:
            assert (
                targets[prev] == targets[j] == cmd["target"] and cmd["same_after_reset"]
            )
            assert not any(r in t["gpus"] for t in tasks[prev + 1 : j])
        rows.append(
            dict(
                iter=i,
                arm=a,
                ordinal=cmd["ordinal"],
                rank=r,
                task=j,
                prev=prev,
                mhz=cmd["target"],
                wait_ns=cmd["queue_ns"],
                old=bool(same),
                new=prev is not None,
                before=tasks[prev]["gpus"] if prev is not None else None,
                gpu_group=tasks[j]["gpus"],
            )
        )
    return dict(
        name=name,
        manifest=manifest,
        source=committed(before / "SHA256SUMS"),
        flags=len(rows),
        matched_v1=sum(t["old"] for t in rows),
        matched_v2=sum(t["new"] for t in rows),
        rows=rows,
    )


def emit(dest, names):
    data = [classify(n) for n in names]
    dest.mkdir(parents=True)
    write(dest / "flags.json", data)
    with (dest / "README.md").open("x") as out:

        def line(t=""):
            print(t, file=out)

        line("# 同卡相邻性检查")
        line()
        line(
            "依据原始超过 5 ms 的硬件指令和最终逐阶段目标，只核对相邻性。v1 要求完全相同的本机 DiT 卡组，v2 针对单张卡。旧块保持原排队、边界及 HOLD 判定。下表不代表节省时间、已消除毛刺或已通过复测。"
        )
        line()
        for d in data:
            line(
                f"- [{d['name']}](../../clock-audit/{d['name']}) 超限 {d['flags']} 次，符合 v1 条件 {d['matched_v1']} 次，符合 v2 条件 {d['matched_v2']} 次。"
            )
        line()
        line("|块|输入|臂|卡|当前任务|前组|现组|目标 MHz|原排队 ms|v1|v2|")
        line("|---|---:|---|---:|---:|---|---|---:|---:|---|---|")
        for d in data:
            for r in d["rows"]:
                line(
                    f"|{d['name']}|{r['iter']}|{r['arm']}|{r['rank']}|{r['task']}|{r['before']}|{r['gpu_group']}|{r['mhz']}|{r['wait_ns'] / 1e6:.6f}|{r['old']}|{r['new']}|"
                )
    seal(dest)


if __name__ == "__main__":
    emit(Path(sys.argv[1]), sys.argv[2:])

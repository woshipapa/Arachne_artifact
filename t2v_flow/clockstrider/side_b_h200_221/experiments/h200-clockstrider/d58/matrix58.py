"""Read-only cross-check and CSV export for the canonical five-arm receipts."""

from collections import Counter
import csv
import json
import math
from pathlib import Path
import sys
from clock_segments import LATEST, FLEX
from gate110 import T, E, B
from overview58 import release_family
from package58 import EXP
from plan58 import base_dir, root, check_list, seal
from register import read, filehash, ARMS, LANG, VIDEO, FRAMES

W = "P_avg_w"
TRACK = {"flex": FLEX, "video": LATEST}
SETS = {
    "flex": tuple(
        (m, ds)
        for m in LANG
        for ds in ("github", "common_crawl", "wikipedia", "balanced")
    ),
    "video": tuple((m, ds) for m in VIDEO for ds in FRAMES),
}


def store_csv(path, rows):
    assert rows
    with path.open("x", newline="") as f:
        cols = list(dict.fromkeys(k for x in rows for k in x))
        writer = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_schedule(records):
    assert len(records) == 300
    previous = []
    for n in range(60):
        group = records[5 * n : 5 * n + 5]
        seq = [v["arm"] for v in group]
        assert sorted(seq) == sorted(ARMS)
        if n % 2:
            assert seq == list(reversed(previous))
        previous = seq
        for j, v in enumerate(group):
            assert v["iter"] == n and v["warmup"] == (n < 10)
            assert v["FLOP_r"] == 1 and v["blocking_wait_ms"] == 0
            if n >= 10:
                assert v["measured_iter"] == n - 10 and v["position"] == j
            if v["arm"] in ("Base", "L1"):
                assert v["clock_writes"] == v["clock_resets"] == 0
                assert not any(v["targets_mhz"])
        assert len({v["logical_flops"] for v in group}) == 1
    assert Counter((v["arm"], v["position"]) for v in records[50:]) == Counter(
        {(a, j): 10 for a in ARMS for j in range(5)}
    )
    return records[50:]


def reconcile(part, total, world):
    """Reconstruct every aggregate from integer GPU-ns and board mJ."""
    assert len(part) == 50
    wall = mj = busy = 0
    for v in part:
        d = v["d49_ns"]
        q, r = divmod(sum(d.values()), world)
        assert r == 0 and q == round(v[T] * 1e6) > 0
        assert sum(d.values()) - d["active"] == round(v[B] * 1e9)
        wall += q
        busy += d["active"]
        mj += round(1000 * v[E])
        assert (
            v["feedback_evals"]
            == v["step_downs"] + v["rollbacks"] + v["vetoes"] + v["holds"]
        )
    assert round(total[T] * 1e6) == wall
    assert round(total[E] * 1000) == mj
    idle = world * wall - busy
    assert round(total[B] * 1e9) == idle
    assert math.isclose(mj * 1e6 / wall, total[W], rel_tol=1e-12)
    for k in (
        "logical_flops",
        "physical_flops",
        "actual_locks",
        "clock_writes",
        "observed_phases",
        "feedback_evals",
        "rewrites",
        "changed",
    ):
        assert sum(z[k] for z in part) == total[k]
    assert (
        total["logical_flops"] > 0 and total["physical_flops"] >= total["logical_flops"]
    )
    return dict(wall_ns=wall, board_mj=mj, bubble_gpu_ns=idle)


def application(folder):
    base = base_dir()
    check_list(folder)
    audit = read(folder / "audit.json")
    name = folder.name
    assert name == audit["name"]
    raw = base / "raw" / name
    cuts = base / "window-audit" / name
    events = base / "clock-audit" / name
    for d in raw, cuts, events:
        check_list(d)
    proof = read(raw / "receipt.json")
    boundary = read(cuts / "summary.json")
    trace = read(events / "details.json")
    assert (
        filehash(raw / "SHA256SUMS")
        == boundary["manifest"]
        == trace["manifest"]
        == audit["manifest"]
    )
    assert proof["process_pass"] and all(
        v["post_reset"] and not v["shm_leaks"] for v in proof["sites"].values()
    )
    cap = root() / audit["plan"]
    plan = read(cap)
    assert proof["code"] == audit["code"] and proof["plan_sha256"] == filehash(cap)
    assert proof["package"] == audit["package"]
    assert plan["control"] == audit["control"]
    edition = release_family(audit, plan)
    pilot = plan["provenance"]["pilot"]
    raw_rows = (
        (raw / sorted(proof["sites"])[0] / EXP / "iter_progress.jsonl")
        .read_text()
        .splitlines()
    )
    measured = verify_schedule([json.loads(v) for v in raw_rows])
    attrs = dict(
        attempt=name,
        world=plan["world"],
        system=plan["kind"],
        version=edition,
        model=plan["model"],
        dataset=plan["domain"],
        pilot=pilot,
    )
    evidence = dict(
        **attrs,
        code=proof["code"],
        plan_sha256=proof["plan_sha256"],
        package_sha256=proof["package"],
        order_manifest_sha256=filehash(cap.parent / "SHA256SUMS"),
        parent_sha256=plan["chronology"]["parent"],
        raw_manifest_sha256=audit["manifest"],
        report_manifest_sha256=filehash(folder / "SHA256SUMS"),
        cuts_manifest_sha256=filehash(cuts / "SHA256SUMS"),
        commands_manifest_sha256=filehash(events / "SHA256SUMS"),
        oracle_sha256=filehash(base / "oracle" / (pilot + ".json")),
    )
    g = audit["r110"]
    pre = audit["control"]
    elig = audit["eligibility"]
    assert not any(
        (
            pre["baseline_locked_points"],
            pre["baseline_targets"],
            elig["locked_native_keys"],
        )
    )
    sums = []
    for arm in ARMS:
        v = audit["arms"][arm]
        part = [r for r in measured if r["arm"] == arm]
        exact = reconcile(part, v, plan["world"])
        a = g["ape_pct"][arm]
        pred = g["predicted"][arm]
        for k in (T, E):
            assert abs(a[k] - 100 * abs(pred[k] / v[k] - 1)) < 1e-7
        hot = trace["by_arm"][arm]
        z = boundary["arms"][arm]
        assert z["sets"] == v["clock_writes"] and z["over_700W"] == hot["power_gt700w"]
        assert z["calls"] == v["resets"] + v["clock_writes"]
        assert math.isclose(z["c4"] / z["samples"], v["c4_frac"], abs_tol=1e-12)
        assert pre["changed"] == v["changed"] or (
            arm in ("Base", "L2-only") and not v["changed"]
        )
        tr = v["transport"]
        row = dict(
            **attrs,
            arm=arm,
            **exact,
            M_s=v[T] / 1000,
            M_kJ=v[E] / 1000,
            M_W=v[W],
            M_B_gpu_s=v[B],
            delta_T_pct=v["delta_pct"][T],
            delta_E_pct=v["delta_pct"][E],
            delta_P_pct=v["delta_pct"][W],
            delta_B_pct=v["delta_pct"][B],
            C_s=pred[T] / 1000,
            C_kJ=pred[E] / 1000,
            C_B_gpu_s=pred[B],
            R110_T_APE_pct=a[T],
            R110_E_APE_pct=a[E],
            changed_of_50=v["changed"],
            FLOP_r=format(v["FLOP_r"], ".4f"),
            padded_over_logical=v["physical_flops"] / v["logical_flops"],
            baseline_locked_fit=pre["baseline_locked_points"],
            frequency_predictions=pre["frequency_predictions"],
            corrected_prices=elig["corrected_prices"],
            l2_only_locks=pre["l2_only_locks"],
            joint_locks=pre["joint_locks"],
            **{
                k: v.get(k)
                for k in (
                    "planned_locks",
                    "actual_locks",
                    "clock_writes",
                    "resets",
                    "held_phases",
                    "held_hits",
                    "superseded_resets",
                    "observed_phases",
                    "feedback_evals",
                    "rewrites",
                    "step_downs",
                    "rollbacks",
                    "vetoes",
                    "rollbacks_or_vetoes",
                    "holds",
                    "cw_wait_ms",
                    "cw_call_ms",
                    "slot_wait_ms",
                    "peak_w",
                    "samples",
                    "c4_frac",
                    "peak_gib",
                )
            },
            over_700W=hot["power_gt700w"],
            over_700W_with_0x4=hot["mask_0x4"],
            queue_gt_5ms=z["queue_gt_5ms"],
            late_calls=z["late"],
            **{
                k: tr.get(k)
                for k in (
                    "local_cache_hits",
                    "prefetch_hits",
                    "remote_get_count",
                    "parallel_h2d_count",
                    "cross_site_dit_bytes_per_direction",
                    "cross_site_bytes_per_direction",
                )
            },
            medium=audit["d31"]["equipment"],
            post_reset=True,
            iter_progress=len(raw_rows),
            boundary_pass=boundary["boundary_pass"],
            R110_evidence=g["evidence_pass"],
            R110_performance=g["performance_pass"],
            full_time_noninferior=g["noninferior_time"],
            strict_double=None if g["balanced"] else audit["strict_double"],
            strict_triple=None if g["balanced"] else audit["strict_triple"],
            action_rewrites=g["rewrites"],
            alerts=len(audit["alerts"]),
        )
        sums.append(row)
    oracles = []
    for scope, table in {
        "full": audit["pilot_errors"],
        **audit.get("independent_holdouts", {}),
    }.items():
        for k, v in table.items():
            oracles.append(
                dict(
                    **attrs,
                    scope=scope,
                    fit=k,
                    n=v["n"],
                    T_MAPE_pct=v["T_MAPE_pct"],
                    E_MAPE_pct=v["E_MAPE_pct"],
                )
            )
    return evidence, sums, oracles


def catalog(evidence, totals):
    """One cell per system, model, input and width. Never pick a retry."""
    result = []
    current = [
        t
        for t in totals
        if t["version"] == TRACK[t["system"]] and t["arm"] == "L2-full"
    ]
    assert len(current) == sum(e["version"] == TRACK[e["system"]] for e in evidence)
    for w in (8, 16):
        for kind, coords in SETS.items():
            for model, domain in coords:
                matching = [
                    x
                    for x in current
                    if (x["world"], x["system"], x["model"], x["dataset"])
                    == (w, kind, model, domain)
                ]
                if not matching:
                    state = "pending"
                elif len(matching) > 1:
                    state = "multiple"
                elif not (
                    matching[0]["boundary_pass"] and matching[0]["R110_evidence"]
                ):
                    state = "HOLD"
                else:
                    state = "measured"
                result.append(
                    dict(
                        world=w,
                        system=kind,
                        version=TRACK[kind],
                        model=model,
                        dataset=domain,
                        state=state,
                        attempts=",".join(v["attempt"] for v in matching),
                    )
                )
    assert len(result) == 42
    assert len(current) == sum(
        len(r["attempts"].split(",")) for r in result if r["attempts"]
    )
    return result


def emit(dest):
    base = base_dir()
    evidence, totals, errors = [], [], []
    for folder in sorted((base / "reports").glob("*")):
        if not (folder / "audit.json").is_file() or "r110" not in read(
            folder / "audit.json"
        ):
            continue
        e, s, err = application(folder)
        evidence.append(e)
        totals.extend(s)
        errors.extend(err)
    todo = catalog(evidence, totals)
    dest.mkdir(parents=True, exist_ok=False)
    for file, items in [
        ("receipts", evidence),
        ("arms", totals),
        ("holdouts", errors),
        ("coverage", todo),
    ]:
        store_csv(dest / (file + ".csv"), items)
    with (dest / "README.md").open("x") as f:

        def line(t=""):
            print(t, file=f)

        line("# H200 规范五臂应用数据")
        line()
        line(
            f"[实测与盲预测](arms.csv)共 {len(evidence)} 个完成运行，{len(totals)} 个执行臂。[来源和指纹](receipts.csv)逐运行绑定计量、时钟、执行边界、母计划、轮换计划和留出结果。每轮按 D49 各项 GPU 纳秒之和除以卡数核对墙钟，板卡能耗按毫焦复算，气泡为总 GPU 纳秒减活动段。每臂 50 个计量输入，每个位置恰有 10 次。10 个预热输入全部排除。"
        )
        line()
        line(
            "[稀疏留出 MAPE](holdouts.csv)中 full 为所有独立留出点，paired_short 为 512、8192，extra_65536 为额外外推。重复使用标定的单元共享同一 pilot，禁止将相同标定计为额外观测。R110_T_APE_pct 和 R110_E_APE_pct 单独比较每臂的 50 轮 [C] 总量与 [M] 总量。"
        )
        line()
        line(
            "FLOP_r 核对原始逻辑工作，另列 padded_over_logical。视频按完整批量、原始序列、全深度和重算核对逻辑注意力工作，均匀切分补齐按每组向上取整，实际执行的补齐不从总时间或总能耗扣除。解码器文档总长和长度平方和均与输入核对。c4_frac 是计量期原始遥测的 0x4 占比。未适用字段为空。"
        )
        line()
        line(
            "[42 个目标单元](coverage.csv)按预登记版本分组，按独立编号保留所有重复尝试。pending 表示该版本还没有通过采集并产生完整五组报告，HOLD 表示有报告且证据或边界未通过。measured 仅说明证据可核对。收益、严格双赢、闭环实际改写与整体 R110 判定独立。早期固定顺序和未形成完整应用报告的诊断保留在[原始记录](../../raw)。"
        )
        line()
        line("|卡数|系统|版本|已出报告的单元|其中 HOLD|重复|未齐|")
        line("|---:|---|---|---:|---:|---:|---:|")
        for w in (8, 16):
            for kind in SETS:
                g = Counter(
                    x["state"] for x in todo if (x["world"], x["system"]) == (w, kind)
                )
                size = sum(g.values())
                line(
                    f"|{w}|{kind}|{TRACK[kind]}|{size - g['pending']}/{size}|{g['HOLD']}|{g['multiple']}|{g['pending']}|"
                )
        line()
        line("## 所有规范版本的实测")
        line()
        line(
            "仅列 L2-full 对本次 Base 的总量变化。Balanced 的原始差值仅用于负对照。证据、边界和单元收益分别给出，不从统计中移除失败块。"
        )
        line()
        line(
            "|运行|卡|模型与输入|版本|ΔT / ΔE / ΔP / ΔB|证据 / 边界 / R110 单元收益|评估 / 改写|"
        )
        line("|---|---:|---|---|---|---|---:|")
        for t in totals:
            if t["arm"] != "L2-full":
                continue
            n = t["attempt"]
            delta = " / ".join(
                format(t["delta_" + k + "_pct"], "+.3f") + "%"
                if t["delta_" + k + "_pct"] is not None
                else "—"
                for k in ("T", "E", "P", "B")
            )
            flags = " / ".join(
                "通过" if t[q] else "未通过"
                for q in ("R110_evidence", "boundary_pass", "R110_performance")
            )
            line(
                f"|[{n}](../../reports/{n})|{t['world']}|{t['model']} {t['dataset']}|{t['version']}|{delta}|{flags}|{t['feedback_evals']} / {t['rewrites']}|"
            )
    seal(dest)


if __name__ == "__main__":
    emit(Path(sys.argv[1]))

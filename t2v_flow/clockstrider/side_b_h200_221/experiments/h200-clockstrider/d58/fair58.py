"""Reconstruct eligibility from the sealed inputs, unfiltered trials and held keys."""

from pathlib import Path
from math import isfinite
from policy58 import action, identity
from register import BASELEN, FITLEN, HELDLEN, FRAMES, CLOCKS, read, pure
from plan58 import check_list, base_dir, score_fields


def raw_layout(tasks):
    return [
        (
            t["name"],
            t["slot"],
            t["args"]["task_type"],
            t["gpus"],
            t["dependencies"],
            t["shape"],
        )
        for t in tasks
    ]


def flex_checks(cap, plan, ref, stats):
    journal = read(cap.with_name(cap.stem + "-ledger.json"))
    native = plan["fit"]["native_keys"]
    fit = plan["fit"]["fit_keys"]
    widths = ref["widths"]
    assert sorted(native) == sorted([w, 0, s] for w in widths for s in BASELEN)
    assert sorted(fit) == sorted(
        [w, f, s] for w in widths for f in CLOCKS for s in FITLEN
    )
    stats["locked_native_keys"] = sum(f != 0 for w, f, s in native)
    stats["native_keys"] = len(native)
    stats["fit_keys"] = len(fit)
    for item, rec in zip(journal, plan["records"], strict=True):
        assert item["native_pool_points"] == len(native)
        assert item["locked_points"] == stats["locked_native_keys"]
        for key in ("N0", "C0"):
            trial = min(
                (v for v in item[key]["trials"] if "layout" in v),
                key=lambda v: v["objective"],
            )
            assert (
                trial["layout"] == item[key]["layout"]
                and trial["objective"] == item[key]["objective"]
            )
        assert item["C0"]["layout"] == item["C1"]["layout"]
        assert item["C1"]["targets"] == rec["base"]["targets"]
        assert item["C0"]["layout"] == [
            [len(t["gpus"]), t["slots"]] for t in rec["base"]["tasks"]
        ]
        stats["checked_base_winners"] += 1
        source = rec["source"]
        for role in ("base", "l1"):
            ts = rec[role]["tasks"]
            slots = [idx for t in ts for idx in t["slots"]]
            assert sorted(slots) == list(range(plan["world"]))
            for t in ts:
                assert len(t["gpus"]) in widths
                assert all(
                    source["lengths"][idx] % len(t["gpus"]) == 0 for idx in t["slots"]
                )
            seq = [source["lengths"][idx] for idx in slots]
            assert min(seq) >= 512 and max(seq) <= 32000
            assert (
                sum(seq) == source["sum_l"]
                and sum(x * x for x in seq) == source["sum_l2"]
            )
    return fit, -1, ref.get("held", HELDLEN)


def video_checks(cap, plan, ref, stats):
    assert plan["ga"]["use_topology"] is True and plan["menu"] == ref["menu"]
    assert all(
        tuple([w, r]) == pure(plan["model"], w, plan["world"]) for w, r in plan["menu"]
    )
    native, fit = plan["fit"]["native"], plan["fit"]["physics"]
    assert sorted(native) == sorted(x for x in fit if x[-1] == 0)
    stats["locked_native_keys"] = sum(x[-1] != 0 for x in native)
    stats["native_keys"] = len(native)
    stats["fit_keys"] = len(fit)
    assert all(x[6] in FRAMES[plan["domain"]][0] for x in fit)
    for i, rec in enumerate(plan["records"]):
        runs = read(cap.parent / "search" / f"{i:02d}.json")
        assert len(runs) == 2
        for run in runs:
            assert [v["seed"] for v in run["trials"]] == plan["seeds"]
            for trial in run["trials"]:
                for t in trial["tasks"]:
                    w = len(t["gpus"])
                    assert (
                        t["args"]["sp"] == w
                        and list(pure(plan["model"], w, plan["world"])) in plan["menu"]
                    )
                    assert t["args"]["target_sm_mhz"] == 0
                    stats["pure_trial_tasks"] += 1
        b = min(runs[0]["trials"], key=lambda v: v["score"])
        assert b["seed"] == rec["native_seed"]
        assert raw_layout(b["tasks"]) == raw_layout(rec["base"]["tasks"])
        stats["checked_base_winners"] += 1
        for role, key in [("base", "l2_sm_mhz"), ("l1", "joint_sm_mhz")]:
            p = rec[role]
            assert [t["args"][key] for t in p["tasks"]] == p["targets"]
    return fit, 6, FRAMES[plan["domain"]][1]


def verify(path, oracle):
    cap = Path(path)
    check_list(cap.parent)
    plan = read(cap)
    raw = base_dir() / "raw" / plan["provenance"]["pilot"]
    meta = read(raw / "receipt.json")
    ref = read(base_dir().parents[2] / meta["plan"])
    if plan.get("canonical"):
        from canonical58 import PIN, digest
        from register import filehash

        pack = base_dir() / "r108"
        check_list(pack)
        assert plan["canonical"] == ref["canonical"] == PIN
        assert filehash(pack / "SHA256SUMS") == plan["input_manifest"]
        assert plan["source_inputs"] == ref["inputs"]
        if plan["kind"] == "flex":
            src = read(pack / "documents.json")[plan["domain"]][str(plan["world"])]
            assert filehash(pack / "documents.json") == ref["inputs"]
        else:
            src = read(pack / "videos.json")[plan["model"] + "-" + plan["domain"]]
            assert digest(src) == ref["inputs"]
        assert src == [z["source"] for z in plan["records"]]
        for record in plan["records"]:
            for key in ("base", "l1"):
                part = record[key]
                for t, f in zip(part["tasks"], part["targets"], strict=True):
                    assert f in t["allowed_mhz"]
    stats = dict(
        checked_base_winners=0,
        pure_trial_tasks=0,
        baseline_targets=0,
        corrected_prices=0,
        held_rows=0,
    )
    fn = flex_checks if plan["kind"] == "flex" else video_checks
    train, axis, held = fn(cap, plan, ref, stats)
    assert all(row[axis] not in held for row in train)
    for k, rows in oracle["tests"].items():
        assert all(row["key"] not in train and row["key"][axis] in held for row in rows)
        assert {row["key"][axis] for row in rows} == set(held)
        assert score_fields(rows) == oracle["errors"][k]
        stats["held_rows"] += len(rows)
    for rec in plan["records"]:
        assert rec["changed"] == (identity(rec["base"]) != identity(rec["l1"]))
        for arm in ("Base", "L1"):
            tasks, targets = action(rec, arm)
            stats["baseline_targets"] += sum(map(bool, targets))
            assert all(t["args"]["target_sm_mhz"] == 0 for t in tasks)
            for t in tasks:
                assert len(t["prices"]) == len(CLOCKS)
                assert all(isfinite(v) and v > 0 for pair in t["prices"] for v in pair)
                if not rec["source"]["warmup"]:
                    stats["corrected_prices"] += sum(
                        p != t["prices"][0] for p in t["prices"][1:]
                    )
    assert stats["locked_native_keys"] == stats["baseline_targets"] == 0
    assert stats["checked_base_winners"] == 60 and stats["corrected_prices"] > 0
    return stats


if __name__ == "__main__":
    import sys

    for arg in sys.argv[1:]:
        file = Path(arg)
        pilot = read(file)["provenance"]["pilot"]
        print(
            pilot,
            file.name,
            verify(file, read(base_dir() / "oracle" / (pilot + ".json"))),
        )

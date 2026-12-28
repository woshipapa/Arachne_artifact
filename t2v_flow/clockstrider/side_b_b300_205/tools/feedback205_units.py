"""Distinguish Full rank windows, gang decisions and actually changed requests."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json


def check(expr, what):
    if not expr:
        raise ValueError(what)


def groups(rows):
    check(
        [r["index"] for r in rows] == list(range(10, 60))
        and len({r["arm"] for r in rows}) == 1,
        "expected all 50 measurements of one arm",
    )
    by_rank = Counter()
    by_group = Counter()
    keys = Counter()
    per_step = []
    width = Counter()
    for r in rows:
        check(
            r["measured"] is True and len(r["planned"]) == len(r["requested"]) == 8,
            "wrong window",
        )
        slots = defaultdict(list)
        ids = set()
        raw = Counter()
        one = Counter()
        for ev in r["feedback"]:
            gang = tuple(ev["gang"])
            i = ev["rank"]
            check(
                gang
                and gang == tuple(sorted(set(gang)))
                and all(type(j) is int and 0 <= j < 8 for j in gang)
                and i in gang
                and i not in ids
                and ev["occurrence"] == 0,
                "missing or repeated rank",
            )
            ids.add(i)
            check(
                r["planned"][i] == ev["plan_mhz"] > 0
                and r["requested"][i] == ev["target_mhz"],
                "target mismatch",
            )
            kind = (
                ev["reason"] == "hold",
                ev["reason"] == "step_down",
                ev["rollback"],
                ev["veto"],
            )
            check(
                all(type(k) is bool for k in kind) and sum(kind) == 1,
                "overlapping dispositions",
            )
            action = ("holds", "step_downs", "rollbacks", "vetoes")[kind.index(True)]
            slots[gang].append((action, {k: v for k, v in ev.items() if k != "rank"}))
            raw[action] += 1
            raw["rewrites"] += int(ev["plan_mhz"] != ev["target_mhz"])
        check(ids == {i for i, f in enumerate(r["planned"]) if f}, "skipped assessment")
        check(
            raw["rewrites"]
            == r["feedback_rewrites"]
            == sum(a != b for a, b in zip(r["planned"], r["requested"], strict=True)),
            "rewrite count",
        )
        for gang, records in slots.items():
            action, v = records[0]
            check(
                len(gang) == len(records) and all(q == records[0] for q in records),
                "inconsistent gang feedback",
            )
            width[str(len(gang))] += 1
            keys[(gang, tuple(v["shape"]), v["occurrence"], v["plan_mhz"])] += 1
            one[action] += 1
            one["rewrites"] += int(v["plan_mhz"] != v["target_mhz"])
        raw["evals"] = len(ids)
        one["evals"] = len(slots)
        by_rank.update(raw)
        by_group.update(one)
        per_step.append(
            dict(
                index=r["index"],
                ranks=raw["evals"],
                groups=one["evals"],
                rewrites=one["rewrites"],
            )
        )

    def proof(c):
        fields = ("evals", "holds", "step_downs", "rollbacks", "vetoes", "rewrites")
        check(c["evals"] == sum(c[k] for k in fields[1:5]), "decision count")
        return {k: c[k] for k in fields}

    return dict(
        rank_windows=proof(by_rank),
        group_decisions=proof(by_group),
        distinct_keys=len(keys),
        repeated_keys=sum(n >= 2 for n in keys.values()),
        maximum_visits=max(keys.values(), default=0),
        groups_by_width=dict(sorted(width.items())),
        per_iteration=per_step,
    )


def audit(progress, cell):
    block = json.loads(cell.read_bytes())
    check(
        block["framework"] == "FlexSP"
        and block["warmup"] == 10
        and block["measured"] == 50,
        "five-arm text only",
    )
    (full,) = (k for k, v in block["arms"].items() if v["label"] == "L1+L2-full")
    data = [json.loads(s) for s in progress.read_text().splitlines()]
    (meta,) = (d for d in data if d.get("kind") == "replay")
    check(block["plan_sha256"] == meta["plan_sha256"], "plan binding")
    rows = [d for d in data if d.get("kind") == "iteration"]
    check(
        len(rows) == 300 and all(r["arm"] == full or not r["feedback"] for r in rows),
        "non-Full observation",
    )
    result = groups([r for r in rows if r["arm"] == full and r["index"] >= 10])
    stat = result["rank_windows"]
    tot = block["arms"][full]
    for source, k in (
        ("evals", "feedback_evals"),
        ("holds", "holds"),
        ("rewrites", "feedback_rewrites"),
        ("step_downs", "step_downs"),
        ("rollbacks", "rollbacks"),
    ):
        check(tot[k] == stat[source], "summary " + k)
    check(
        tot["rollbacks_or_vetoes"] == stat["rollbacks"] + stat["vetoes"],
        "veto accounting",
    )
    return dict(
        run=block["run"],
        model=block["model"],
        cell=block["cell"],
        arm=full,
        progress_sha256=sha256(progress.read_bytes()).hexdigest(),
        cell_sha256=sha256(cell.read_bytes()).hexdigest(),
        plan_sha256=block["plan_sha256"],
        **result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for k in ("progress", "cell", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    result = audit(args.progress, args.cell)
    with args.out.open("x") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")
    print(result["run"], result["rank_windows"], result["group_decisions"])

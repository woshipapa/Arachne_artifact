"""Version control for the single independent R123 early-return validation."""

import gzip
import json
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

from package58 import EXP
from plan58 import base_dir, check_list, committed, seal, root
from register import read, write
from unified221.edge import MODE

PILOT = "c123w360"
TRIAL = "edge123w360"


def variant(base, protocol, original, manifest):
    assert (
        base["kind"] == "video" and base["world"] == 8 and base["model"] == "wan21_1_3b"
    )
    assert base["domain"] == "360p" and base["scheme"] == "five"
    assert base["provenance"]["pilot"] == PILOT and not base.get("mechanisms")
    assert "release_edge" not in base["chronology"]
    data = deepcopy(base)
    data["chronology"]["release_edge"] = dict(
        mode=MODE,
        protocol=protocol,
        parent=original,
        fit_manifest=manifest,
        trial=TRIAL,
    )
    return data


def original():
    from unified221.revision import PLANS, oracle_path

    folder = base_dir() / PLANS / PILOT
    check_list(folder)
    plan = folder / "plan.json"
    manifest = committed(folder / "SHA256SUMS")
    score = oracle_path(base_dir(), read(plan))
    committed(score)
    assert read(score)["plan"] == manifest
    protocol = committed(base_dir() / "EDGE-123-1.md")
    return variant(read(plan), protocol, committed(plan), manifest)


def verify_registration(data):
    from unified221.trace import verify

    verify(data, original())
    assert data == original()
    return data["chronology"]["release_edge"]["fit_manifest"]


def build(folder):
    assert folder.resolve() == base_dir() / "unified-trials" / TRIAL
    data = original()
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "plan.json", data)
    seal(folder)


def summary(records, meta):
    counts = Counter()
    active = Counter()
    issues = []
    detail = []
    for line, a in enumerate(records, 1):
        assert len(a["raw"]) == 8
        for row in a["raw"]:
            counts["rank_windows"] += 1
            for p in row["phases"]:
                last = p is row["phases"][-1] and bool(p.get("gradient"))
                assert last == ("release_edge" in p)
                if not last:
                    continue
                m = p["release_edge"]
                counts["events"] += 1
                counts["observed"] += int(m["ready"])
                counts["requested"] += int(m["requested"])
                hz = p["target"]
                assert hz == m["expected"] and m["index"] == p["i"]
                if not hz:
                    continue
                assert a["arm"] in ("L2-only", "L2-open", "L2-full") and not a["warmup"]
                active[a["arm"]] += 1
                ok = (
                    m["ready"]
                    and m["requested"]
                    and m.get("advanced_ns", 0) > 0
                    and m.get("margin_ns", -1) >= 0
                    and m.get("observed_ns", -1) * 2 >= m.get("duration_ns", 0) > 0
                )
                if not ok:
                    issues.append([line, row["rank"]])
                detail.append(
                    dict(line=line, arm=a["arm"], rank=row["rank"], target=hz, **m)
                )
    assert (
        counts["rank_windows"] == 2400
        and meta["measured"] == 250
        and meta["warmup"] == 50
    )
    v = meta["by_arm"]
    primary = v["L2-full"]
    strict = (
        primary["wall_ns"] < min(v[k]["wall_ns"] for k in ("Base", "L1"))
        and primary["board_mj"] < min(v[k]["board_mj"] for k in ("Base", "L1"))
        and primary["bubble_gpu_ns"] < v["Base"]["bubble_gpu_ns"]
    )
    gates = meta["verdict"]["checks"]
    passed = (
        not issues
        and counts["events"] == counts["observed"]
        and counts["requested"] == sum(active.values())
        and len(active) == 3
        and all(gates.values())
        and meta["stable"]
    )
    return dict(
        counts=dict(counts),
        active=dict(active),
        failed=issues,
        engineering=passed,
        strict_performance=strict,
        eligible_for_separate_registration=passed and strict,
        detail=detail,
    )


def audit(name):
    assert name == TRIAL
    folder = base_dir() / "raw" / name
    check_list(folder)
    receipt = read(folder / "receipt.json")
    verify_registration(read(root() / receipt["plan"]))
    report = base_dir() / "unified-reports" / name
    check_list(report)
    meta = read(report / "audit.json")
    assert meta["identity"]["pin"] == committed(folder / "SHA256SUMS")
    assert meta["name"] == name and meta["receipt"] == receipt
    with gzip.open(folder / "a" / EXP / "rank-audit.jsonl.gz") as fp:
        verdict = summary(map(json.loads, fp), meta)
    verdict["independent_report"] = committed(report / "SHA256SUMS")
    out = base_dir() / "unified-edges" / name
    out.mkdir(parents=True, exist_ok=False)
    write(out / "verdict.json", verdict)
    seal(out)
    print({k: v for k, v in verdict.items() if k != "detail"})


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(Path(sys.argv[2]))
    elif sys.argv[1] == "audit":
        audit(sys.argv[2])
    else:
        raise SystemExit("expected build or audit")

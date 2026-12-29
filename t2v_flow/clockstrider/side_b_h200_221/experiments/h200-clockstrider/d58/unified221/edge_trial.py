"""Version control for each independent R123 early-return validation."""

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
from unified221 import byte_edge

PILOT = "c123w360"
TRIAL = "edge123w360"
DIRECT_PILOT = "c123dw360"
DIRECT_TRIAL = "edge123dw360"
PAIR_PILOT = "c123pc360"
PAIR_TRIAL = "edge123pc360"
GROUP_PILOT = "c123pc360g"
GROUP_TRIAL = "edge123pc360g"
PEER_TRIAL = "edge123pc360k"
BYTE_TRIAL = byte_edge.TRIAL
INITIAL_SITE_TRIAL = byte_edge.INITIAL_SITE_TRIAL
SITE_TRIAL = byte_edge.SITE_TRIAL
PAIR_TRIALS = (PAIR_TRIAL, GROUP_TRIAL, PEER_TRIAL, *byte_edge.TRIALS)
ENTRIES = {
    INITIAL_SITE_TRIAL: (GROUP_PILOT, "TCP-124-EDGE-1.md"),
    SITE_TRIAL: (GROUP_PILOT, "TCP-124-EDGE-2.md"),
    BYTE_TRIAL: (GROUP_PILOT, "PAIR-2-EDGE-THIRD-1.md"),
    PEER_TRIAL: (GROUP_PILOT, "PAIR-2-PEERS-1.md"),
    GROUP_TRIAL: (GROUP_PILOT, "PAIR-2-OPS-GRADIENT-8.md"),
    TRIAL: (PILOT, "EDGE-123-1.md"),
    DIRECT_TRIAL: (DIRECT_PILOT, "EDGE-123-2.md"),
    PAIR_TRIAL: (PAIR_PILOT, "EDGE-123-16.md"),
}


def variant(base, protocol, original, manifest, trial=TRIAL):
    assert base["kind"] == "video"
    assert ("tcp124" in base["chronology"]) == (trial in byte_edge.SITE_TRIALS)
    if trial in byte_edge.SITE_TRIALS:
        byte_edge.verify_trial(base, trial)
    if trial in PAIR_TRIALS:
        assert base["world"] == 16 and base["model"] == "cogvideox_5b"
        assert base["geometry"] == [42, 48, 64]
        assert base["menu"] == [[1, 1], [2, 1], [3, 1], [6, 1]]
        assert base["chronology"]["video_link"] == base["provenance"]["link"]
        if trial in (GROUP_TRIAL, PEER_TRIAL, *byte_edge.TRIALS):
            operators = base["provenance"]["link"].get("operators", {})
            assert operators.get("operators") == "op123d"
    else:
        assert base["world"] == 8 and base["model"] == "wan21_1_3b"
    assert base["domain"] == "360p" and base["scheme"] == "five"
    assert base["provenance"]["pilot"] == ENTRIES[trial][0] and not base.get(
        "mechanisms"
    )
    from unified221.calibration import extended

    assert extended(base) == (trial in (DIRECT_TRIAL, *PAIR_TRIALS))
    assert "release_edge" not in base["chronology"]
    data = deepcopy(base)
    data["chronology"]["release_edge"] = dict(
        mode=MODE,
        protocol=protocol,
        parent=original,
        fit_manifest=manifest,
        trial=trial,
    )
    if trial in (DIRECT_TRIAL, *PAIR_TRIALS):
        data["chronology"]["release_edge"].update(
            restore_lead_ms=120.0, min_lock_phase_ms=500.0
        )
    if trial in byte_edge.TRIALS:
        data["chronology"]["release_edge"].update(
            mode=byte_edge.MODE, byte_rule=byte_edge.contract()
        )
    if trial in (PEER_TRIAL, *byte_edge.TRIALS):
        from unified221.peer_liveness import contract

        assert "peer_liveness" not in base["chronology"]
        data["chronology"]["peer_liveness"] = contract()
    return data


def original(trial=TRIAL):
    from unified221.revision import PLANS, PLANS124, oracle_path

    pilot, note = ENTRIES[trial]
    folder = (
        base_dir() / (PLANS124 if trial in byte_edge.SITE_TRIALS else PLANS) / pilot
    )
    check_list(folder)
    plan = folder / "plan.json"
    manifest = committed(folder / "SHA256SUMS")
    score = oracle_path(base_dir(), read(plan))
    committed(score)
    assert read(score)["plan"] == manifest
    protocol = committed(base_dir() / note)
    data = variant(read(plan), protocol, committed(plan), manifest, trial)
    if trial in byte_edge.SITE_TRIALS:
        # The new GA changed placement. An earlier plan is not a valid parent.
        from unified221.fabric124 import verify_training
        from unified221.audit124 import replay
        from unified221.trace import verify

        verify_training(base_dir(), data)
        audit = base_dir() / "ga-audit-124" / pilot
        check_list(audit)
        committed(audit / "SHA256SUMS")
        verify(
            read(audit / "audit.json"), dict(manifest=manifest, **replay(data, folder))
        )
    if trial == SITE_TRIAL:
        # Only a control-fence implementation fix is eligible for this replay.
        # Both arms, input identities, scores, targets, and byte rule must match.
        previous = base_dir() / "unified-trials" / INITIAL_SITE_TRIAL
        check_list(previous)
        committed(previous / "SHA256SUMS")
        committed(previous / "plan.json")
        old = read(previous / "plan.json")
        assert old == original(INITIAL_SITE_TRIAL)
        require_same_experiment(old, data)
    if trial == BYTE_TRIAL:
        # Remove only the versioned event marker. The old execution order,
        # frequencies, peer contract, and all application fields must match.
        parent = base_dir() / "unified-trials" / PEER_TRIAL
        check_list(parent)
        committed(parent / "SHA256SUMS")
        prior = read(parent / "plan.json")
        committed(parent / "plan.json")
        assert prior == original(PEER_TRIAL)
        test = deepcopy(data)
        test["chronology"]["release_edge"] = prior["chronology"]["release_edge"]
        from unified221.trace import verify

        verify(test, prior)
    return data


def require_same_experiment(old, new):
    from unified221.trace import verify

    copy = deepcopy(new)
    revised = copy["chronology"]["release_edge"]
    original_edge = old["chronology"]["release_edge"]
    assert (
        revised["trial"] == SITE_TRIAL and original_edge["trial"] == INITIAL_SITE_TRIAL
    )
    assert revised["protocol"] != original_edge["protocol"]
    for key in ("trial", "protocol"):
        revised[key] = original_edge[key]
    verify(copy, old)
    assert copy == old


def verify_registration(data):
    from unified221.trace import verify

    expected = original(data["chronology"]["release_edge"]["trial"])
    verify(data, expected)
    assert data == expected
    return data["chronology"]["release_edge"]["fit_manifest"]


def build(folder):
    assert folder.resolve().parent == base_dir() / "unified-trials"
    data = original(folder.name)
    folder.mkdir(exist_ok=False, parents=True)
    write(folder / "plan.json", data)
    seal(folder)


def summary(records, meta):
    counts = Counter()
    active = Counter()
    issues = []
    detail = []
    world = 16 if meta["name"] in PAIR_TRIALS else 8
    assert meta["name"] in ENTRIES and meta["identity"]["card_count"] == world
    assert meta["telemetry_windows"] == 300 * world
    coverage = [Counter() for _ in range(world)]
    marker_arms = Counter()
    for line, a in enumerate(records, 1):
        assert [row["rank"] for row in a["raw"]] == list(range(world))
        assert a["warmup"] == (line <= 50)
        for row in a["raw"]:
            counts["rank_windows"] += 1
            local = coverage[row["rank"]]
            local["windows"] += 1
            local["with_samples"] += int(row["n"] > 0)
            for p in row["phases"]:
                last = p is row["phases"][-1] and bool(p.get("gradient"))
                assert last == ("release_edge" in p)
                if not last:
                    continue
                m = p["release_edge"]
                assert ("byte_edge" in m) == (meta["name"] in byte_edge.TRIALS)
                if meta["name"] in byte_edge.TRIALS:
                    byte_edge.verify_copy(m, p["gradient"])
                    counts["third_byte_checks"] += 1
                    marker_arms[a["arm"], a["warmup"]] += 1
                local["events"] += 1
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
                local["targeted"] += 1
                local["qualified"] += int(ok)
                if not ok:
                    issues.append([line, row["rank"]])
                detail.append(
                    dict(line=line, arm=a["arm"], rank=row["rank"], target=hz, **m)
                )
    assert (
        counts["rank_windows"] == 300 * world
        and meta["measured"] == 250
        and meta["warmup"] == 50
    )
    if meta["name"] in byte_edge.TRIALS:
        from register import ARMS

        assert set(marker_arms) == {
            (arm, warmup) for arm in ARMS for warmup in (False, True)
        }
        assert counts["third_byte_checks"] == counts["events"] > 0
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
        and all(c["with_samples"] == c["windows"] == 300 for c in coverage)
        and counts["events"] == counts["observed"]
        and counts["requested"] == sum(active.values())
        and len(active) == 3
        and all(gates.values())
        and meta["stable"]
    )
    return dict(
        counts=dict(counts),
        by_rank=[dict(rank=i, **lane) for i, lane in enumerate(coverage)],
        active=dict(active),
        failed=issues,
        engineering=passed,
        strict_performance=strict,
        eligible_for_separate_registration=passed and strict,
        detail=detail,
    )


def audit(name):
    assert name in ENTRIES
    folder = base_dir() / "raw" / name
    check_list(folder)
    receipt = read(folder / "receipt.json")
    data = read(root() / receipt["plan"])
    assert data["chronology"]["release_edge"]["trial"] == name
    verify_registration(data)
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

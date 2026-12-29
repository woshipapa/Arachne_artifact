"""Read-only verification before a separate paired video registration.

Reconstruct the independent decision from the sealed rank log and both site
receipts. Neither a partial prefix nor a positive performance label suffices.
This module does not register, build or launch any measurement.
"""

import gzip
import json

from order58 import abba
from package58 import EXP
from plan58 import base_dir, check_list, committed, root
from receipt import audit as receipt_audit
from register import ARMS, filehash, read
from unified221.edge_trial import (
    PAIR_TRIALS,
    PEER_TRIAL,
    BYTE_TRIAL,
    SITE_TRIAL,
    summary,
    verify_registration,
)
from unified221.report import joint_result
from unified221.trace import verify


def ordered(ranks):
    schedule = abba()
    for idx, row in enumerate(ranks):
        iteration, pos = divmod(idx, 5)
        assert iteration < len(schedule)
        assert (row["iter"], row["position"], row["arm"]) == (
            iteration,
            pos,
            schedule[iteration][pos],
        )
        yield row


def qualify(meta, ranks, receipt, verdict, report_digest, *, expected=PEER_TRIAL):
    """Require the exact original gates, including strict speedup over L1."""
    assert meta["name"] == expected and expected in (PEER_TRIAL, BYTE_TRIAL, SITE_TRIAL)
    assert (meta["scheme"], meta["model"], meta["domain"]) == (
        "five",
        "cogvideox_5b",
        "360p",
    )
    assert meta["order"] == list(ARMS)
    assert receipt["process_pass"] is True and set(receipt["sites"]) == {"a", "d"}
    verify(meta["receipt"], receipt)
    for host in receipt["sites"].values():
        assert host["rc"] == host["node_rc"] == 0
        assert host["post_reset"] and host["exclusive"] and not host["shm_leaks"]
    assert receipt["sites"]["a"]["progress"] == 300
    arms = meta["by_arm"]
    assert set(arms) == set(ARMS)
    assert len({v["logical_flops"] for v in arms.values()}) == 1
    for name, arm in arms.items():
        assert arm["iterations"] == 50 and arm["FLOP_r"] == 1.0
        assert arm["cw_wait_ms"] <= 5.0 and not arm["flags"]
        if name in ("Base", "L1"):
            assert arm["clock_writes"] == arm["clock_resets"] == 0
        if name != "L2-full":
            assert arm["feedback_evals"] == 0
    checks = joint_result(
        arms, meta["order"], not meta["stable"], meta["control"], "five", False
    )
    verify(meta["verdict"], checks)
    result = summary(ordered(ranks), meta)
    result["independent_report"] = report_digest
    verify(verdict, result)
    assert result["eligible_for_separate_registration"] is True
    return result


def proof(trial_name=BYTE_TRIAL):
    """Return evidence hashes only after a full committed trial qualifies."""
    assert trial_name in (BYTE_TRIAL, SITE_TRIAL)
    base = base_dir()
    raw, report, decision = [
        base / folder / trial_name
        for folder in ("raw", "unified-reports", "unified-edges")
    ]
    pins = {}
    for key, folder in (("raw", raw), ("report", report), ("decision", decision)):
        check_list(folder)
        pins[key] = committed(folder / "SHA256SUMS")
    receipt = receipt_audit(raw)
    verify(receipt, read(raw / "receipt.json"))
    path = root() / receipt["plan"]
    assert path == base / "unified-trials" / trial_name / "plan.json"
    assert committed(path) == receipt["plan_sha256"]
    trial = read(path)
    assert trial["chronology"]["release_edge"]["trial"] == trial_name
    verify_registration(trial)
    meta = read(report / "audit.json")
    assert meta["identity"]["pin"] == pins["raw"]
    ranklog = raw / "a" / EXP / "rank-audit.jsonl.gz"
    assert filehash(ranklog) == meta["rank_sha"]
    with gzip.open(ranklog, "rb") as stream:
        qualify(
            meta,
            map(json.loads, stream),
            receipt,
            read(decision / "verdict.json"),
            pins["report"],
            expected=trial_name,
        )
    return dict(trial=trial_name, **pins)


def unstarted(plan, history):
    """The independent trial cannot count as an attempt at a main-table arm."""

    def identity(spec):
        return tuple(
            spec.get(k) for k in ("kind", "world", "model", "domain", "scheme")
        )

    assert plan["kind"] == "video" and plan["world"] == 16
    assert plan["scheme"] in ("five", "megatron")
    for name, old in history:
        if identity(plan) != identity(old):
            continue
        assert (
            name in PAIR_TRIALS and old["chronology"]["release_edge"]["trial"] == name
        )


def check_history(plan):
    def recorded():
        for path in sorted((base_dir() / "raw").glob("*/receipt.json")):
            spec = root() / read(path)["plan"]
            yield path.parent.name, read(spec)

    unstarted(plan, recorded())


if __name__ == "__main__":
    print(json.dumps(proof(), sort_keys=True))

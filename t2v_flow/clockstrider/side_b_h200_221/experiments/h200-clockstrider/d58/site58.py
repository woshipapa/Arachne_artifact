"""Verify the application and calibration really used the same reserved devices."""

import csv
from pathlib import Path
from package58 import EXP, replacement
from register import read, filehash, sha, git
from plan58 import root, base_dir, check_list

NAME = {"a": "NVIDIA H200", "d": "NVIDIA L20X"}


def layout(meta):
    sites = tuple(meta["sites"])
    assert sites in (("a",), ("d",), ("a", "d"))
    return sites


def enrollment(proof):
    plan = root() / proof["plan"]
    assert filehash(plan) == proof["plan_sha256"]
    if replacement(read(plan)):
        assert layout(proof) == ("a", "d")
        d = base_dir() / "pair2/identity.json"
    else:
        d = root() / EXP / "d58/identity.json"
    pin = sha(git(root(), "show", proof["code"] + ":" + str(d.relative_to(root()))))
    assert pin == filehash(d)
    claims = read(d)
    assert len(claims["a"]) == len(claims["d"]) == 8
    assert len(set(claims["a"] + claims["d"])) == 16
    return claims, pin


def workers(raw):
    check_list(raw)
    proof = read(raw / "receipt.json")
    sites = layout(proof)
    assert proof["process_pass"]
    claims, pin = enrollment(proof)
    world = len(sites) * 8
    allrows = read(raw / sites[0] / EXP / "workers.json")
    assert len(allrows) == world and len({r["uuid_hash"] for r in allrows}) == world
    output = []
    for j, k in enumerate(sites):
        path = raw / k / EXP
        rec = read(path / "identity-receipt.json")
        assert read(path / "workers.json") == allrows
        assert rec["site"] == k and rec["physical_ids"] == claims[k]
        assert rec["code"] == read(path / "source.json")
        assert rec["code"]["code"] == proof["code"]
        assert rec["plan"] == proof["plan_sha256"]
        assert rec["code"]["bindings"][EXP + "identity.json"] == pin
        assert filehash(path / "identity.json") == pin
        assert read(path / "identity.json") == claims
        assert (path / "node_rcs.txt").read_text().split() == [k, "0"]
        assert read(path / "after.json") == dict(idle=True, leaked=[])
        for which in ("pre.csv", "post_reset.csv"):
            with (path / which).open() as f:
                snaps = list(csv.DictReader(f))
            assert len(snaps) == 8
            for i, r in enumerate(snaps):
                assert (int(r["index"]), r["name"]) == (i, NAME[k])
                assert (
                    int(r["memory.total"]) == 143771 and float(r["power.limit"]) == 700
                )
                assert int(r["memory.used"]) == int(r["utilization.gpu"]) == 0
                assert (
                    int(r["clocks.current.sm"]) <= 500 and float(r["power.draw"]) < 150
                )
        for i in range(8):
            n = j * 8 + i
            z = allrows[n]
            assert (z["site"], z["local"], z["rank"]) == (k, i, n)
            assert z["plan"] == proof["plan_sha256"] and z["code"] == filehash(
                path / "source.json"
            )
            assert z["uuid_hash"] == claims[k][i]
            assert (
                f"name='{NAME[k]}', major=9, minor=0," in z["cuda"]
                and "multi_processor_count=132," in z["cuda"]
            )
            output.append(
                dict(
                    rank=n,
                    site=k,
                    local=i,
                    name=NAME[k],
                    torch=z["torch"],
                    identity=z["uuid_hash"],
                )
            )
    from attention58 import required, verify

    if required(read(root() / proof["plan"])):
        trial = read(raw / sites[0] / EXP / "sdpa-backend.json")
        verify(trial, world, proof["plan_sha256"])
        assert all(t["torch"] == r["torch"] for t, r in zip(trial, output, strict=True))
        for k in sites:
            assert read(raw / k / EXP / "sdpa-backend.json") == trial
    assert len({r["torch"] for r in output}) == 1
    return output


def matched(raw, plan):
    cohort = base_dir() / "raw" / plan["provenance"]["pilot"]
    assert filehash(cohort / "SHA256SUMS") == plan["provenance"]["manifest"]
    p, c = workers(cohort), workers(raw)
    assert p == c and len(c) == plan["world"]
    return dict(
        card_count=len(c),
        sites=[z["site"] for z in c[::8]],
        labels=[z["name"] for z in c[::8]],
        torch=c[0]["torch"],
        pin=filehash(raw / "SHA256SUMS"),
        calibration=filehash(cohort / "SHA256SUMS"),
    )

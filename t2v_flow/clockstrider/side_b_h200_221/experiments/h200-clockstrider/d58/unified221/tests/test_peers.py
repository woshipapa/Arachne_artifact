"""Only reciprocal inter-site worker connections may change."""

from copy import deepcopy
import json
import socket

import pytest

from unified221 import peer_liveness as p


def matrix():
    return [
        dict(
            counts=[2 if i // 8 != j // 8 else 0 for i in range(16)],
            verified=16,
            initial=[dict(n=16, options=[30, 30, 120, 1])],
        )
        for j in range(16)
    ]


def test_scope_and_ambiguity():
    records = [() for _ in range(16)]
    records[0] = ("a", "b", "x", "s")
    records[1] = ("c",)
    records[8] = ("d",)
    records[9] = ("y",)
    ends = dict(a=("c", 0), b=("d", 1), x=("unknown", 2), s=("y", 3))
    assert p.select(0, ends, records) == dict(b=8, s=9)
    records[11] = ("y",)
    with pytest.raises(AssertionError):
        p.select(0, ends, records)


def test_real_readback_and_unmodified_listener():
    with socket.socket() as server, socket.socket() as client:
        server.bind(("localhost", 0))
        server.listen()
        client.connect(server.getsockname())
        conn, _ = server.accept()
        with conn:
            listener = p.readback(server)
            before = p.readback(client)
            assert p.protect(client, True) == before
            assert p.protect(client, False) == (30, 30, 120, 1)
            assert p.readback(server) == listener
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 31)
            with pytest.raises(RuntimeError):
                p.protect(client, False)


def test_reject_drift_and_one_sided_channels():
    rows = matrix()
    assert p.verify(rows, 2) == 128
    before = dict(matrix=rows, pairs=128, options=p.contract())
    p.confirm(before, deepcopy(before), 2)
    for i in range(3):
        after = deepcopy(before)
        if i == 0:
            after["matrix"][1]["initial"][0]["options"][3] = 0
        if i == 1:
            after["matrix"][2]["counts"][9] = 1
        if i == 2:
            after["matrix"][3]["counts"][4] = 2
        with pytest.raises(AssertionError):
            p.confirm(before, after, 2)


def test_option_not_inherited_by_old_capsules():
    plan = dict(world=16, kind="video", chronology={})
    assert not p.enabled(plan)
    plan["chronology"]["peer_liveness"] = p.contract()
    assert p.enabled(plan)
    with pytest.raises(AssertionError):
        p.enabled(dict(plan, world=8))
    plan["chronology"]["peer_liveness"]["idle_s"] = 40
    with pytest.raises(AssertionError):
        p.enabled(plan)


def test_failure_before_cleanup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    try:
        try:
            raise TimeoutError("missing publication")
        except TimeoutError as error:
            raise RuntimeError("test") from error
    except RuntimeError as error:
        p.failure(3, 5, 2, "L1", error)
        with pytest.raises(FileExistsError):
            p.failure(3, 5, 2, "L1", error)
    v = json.loads((tmp_path / "failure-rank-3.json").read_bytes())
    assert [x["name"] for x in v["causes"]] == ["RuntimeError", "TimeoutError"]
    assert (v["rank"], v["index"], v["position"], v["arm"]) == (3, 5, 2, "L1")

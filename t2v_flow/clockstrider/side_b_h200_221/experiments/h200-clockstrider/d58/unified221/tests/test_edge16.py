"""Per-device release checks cannot be satisfied by counts on the other node."""

import pytest

from unified221.calibration import TAG
from unified221.edge_trial import PAIR_PILOT, PAIR_TRIAL, summary, variant
from unified221.feedback import Feedback


def test_pair_identity_and_symmetric_timing():
    parent = dict(
        kind="video",
        world=16,
        model="cogvideox_5b",
        geometry=[42, 48, 64],
        menu=[[1, 1], [2, 1], [3, 1], [6, 1]],
        domain="360p",
        scheme="five",
        direct=dict(version=TAG, parent="a" * 64, protocol="b" * 64, mhz=[1050, 900]),
        provenance=dict(pilot=PAIR_PILOT, idle_w=80.0, link={"medium": "Gloo/TCP"}),
        chronology={"video_link": {"medium": "Gloo/TCP"}},
    )
    new = variant(parent, "doc", "plan", "fit", PAIR_TRIAL)
    assert Feedback.for_plan(new).policy.dev.restore_lead_ms == 120
    assert new["chronology"].pop("release_edge")["trial"] == PAIR_TRIAL
    assert new == parent
    for k, v in (
        ("world", 8),
        ("geometry", [42, 48, 128]),
        ("model", "wan21_1_3b"),
        ("domain", "720p"),
        ("provenance", dict(pilot="c123dw360", link={"medium": "Gloo/TCP"})),
        ("menu", [[1, 1], [2, 1], [3, 1], [5, 1], [6, 1]]),
        ("chronology", {"video_link": {"medium": "IB"}}),
        ("scheme", "uniform"),
    ):
        with pytest.raises(AssertionError):
            variant(dict(parent, **{k: v}), "doc", "plan", "fit", PAIR_TRIAL)


def sample(world=16):
    def totals(n):
        return dict(wall_ns=n, board_mj=n, bubble_gpu_ns=n)

    meta = dict(
        name=PAIR_TRIAL,
        measured=250,
        warmup=50,
        telemetry_windows=world * 300,
        identity=dict(card_count=world),
        stable=True,
        by_arm={"Base": totals(30), "L1": totals(20), "L2-full": totals(10)},
        verdict=dict(checks={"observed": True}),
    )
    logs = []
    for i in range(300):
        arm = ("Base", "L1", "L2-only", "L2-open", "L2-full")[i % 5]
        raw = []
        for rank in range(world):
            target = 1050 if i >= 50 and i % 5 >= 2 and rank in (1, 15) else 0
            marker = dict(
                index=1,
                ready=True,
                expected=target,
                requested=bool(target),
                duration_ns=100,
                observed_ns=50,
                advanced_ns=1,
                margin_ns=0,
            )
            raw.append(
                dict(
                    n=2,
                    rank=rank,
                    phases=[
                        dict(
                            i=1,
                            gradient={"bytes": 1},
                            target=target,
                            release_edge=marker,
                        )
                    ],
                )
            )
        logs.append(dict(warmup=i < 50, arm=arm, raw=raw))
    return logs, meta


def test_one_bad_window_on_second_host_denies_release():
    logs, meta = sample()
    got = summary(logs, meta)
    assert (
        got["eligible_for_separate_registration"]
        and got["counts"]["rank_windows"] == 4800
    )
    assert got["by_rank"][15]["qualified"] == 150
    last = logs[-1]["raw"][-1]
    last["phases"][-1]["release_edge"]["observed_ns"] = 49
    got = summary(logs, meta)
    assert (
        got["failed"] == [[300, 15]] and not got["eligible_for_separate_registration"]
    )
    last["phases"][-1]["release_edge"]["observed_ns"] = 50
    last["n"] = 0
    assert not summary(logs, meta)["eligible_for_separate_registration"]
    last["n"] = 1
    meta["by_arm"]["L1"]["wall_ns"] = 10
    assert not summary(logs, meta)["eligible_for_separate_registration"]
    last["rank"] = 7
    with pytest.raises(AssertionError):
        summary(logs, meta)


def test_cannot_substitute_a_single_host():
    with pytest.raises(AssertionError):
        summary(*sample(8))

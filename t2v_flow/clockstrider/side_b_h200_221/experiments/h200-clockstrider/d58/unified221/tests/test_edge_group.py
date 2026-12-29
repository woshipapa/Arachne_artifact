"""The grouped service price and exact pilot must travel together."""

from copy import deepcopy

import pytest

from unified221.calibration import TAG
from unified221.edge_trial import GROUP_PILOT, GROUP_TRIAL, PAIR_TRIAL, variant


def test_same_workload_but_no_old_operator_or_pilot():
    link = {"medium": "Gloo/TCP", "operators": {"operators": "op123d"}}
    parent = dict(
        kind="video",
        world=16,
        model="cogvideox_5b",
        geometry=[42, 48, 64],
        menu=[[1, 1], [2, 1], [3, 1], [6, 1]],
        domain="360p",
        scheme="five",
        direct=dict(version=TAG, parent="a" * 64, protocol="b" * 64, mhz=[1050, 900]),
        provenance=dict(pilot=GROUP_PILOT, idle_w=80.0, link=link),
        chronology={"video_link": link},
    )
    updated = variant(parent, "doc", "plan", "fit", GROUP_TRIAL)
    rule = updated["chronology"].pop("release_edge")
    assert updated == parent and rule["trial"] == GROUP_TRIAL
    assert (rule["restore_lead_ms"], rule["min_lock_phase_ms"]) == (120, 500)
    with pytest.raises(AssertionError):
        variant(parent, "doc", "plan", "fit", PAIR_TRIAL)
    for name, value in (
        ("pilot", "c123pc360"),
        ("operators", "op123c"),
        ("operators", ""),
    ):
        altered = deepcopy(parent)
        info = altered["provenance"]
        if name == "pilot":
            info["pilot"] = value
        else:
            info["link"]["operators"]["operators"] = value
        with pytest.raises(AssertionError):
            variant(altered, "doc", "plan", "fit", GROUP_TRIAL)


def test_peer_retry_preserves_original_controls_and_release():
    from unified221.edge_trial import PEER_TRIAL
    from unified221.peer_liveness import contract

    link = {"medium": "Gloo/TCP", "operators": {"operators": "op123d"}}
    base = dict(
        kind="video",
        world=16,
        model="cogvideox_5b",
        geometry=[42, 48, 64],
        menu=[[1, 1], [2, 1], [3, 1], [6, 1]],
        domain="360p",
        scheme="five",
        direct=dict(version=TAG, parent="a" * 64, protocol="b" * 64, mhz=[1050, 900]),
        provenance=dict(pilot=GROUP_PILOT, idle_w=80.0, link=link),
        chronology={"video_link": link},
        records=[dict(control=7)],
    )
    parent = variant(base, "old", "plan", "fit", GROUP_TRIAL)
    trial = variant(base, "new", "plan", "fit", PEER_TRIAL)
    assert trial["chronology"].pop("peer_liveness") == contract()
    trial["chronology"]["release_edge"].update(trial=GROUP_TRIAL, protocol="old")
    assert trial == parent
    base["chronology"]["peer_liveness"] = {}
    with pytest.raises(AssertionError):
        variant(base, "new", "plan", "fit", PEER_TRIAL)

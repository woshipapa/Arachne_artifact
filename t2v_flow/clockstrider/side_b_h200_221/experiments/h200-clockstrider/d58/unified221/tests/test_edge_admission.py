"""No promotion on a partial, mistimed or previously started paired cell."""

from copy import deepcopy

import pytest

from order58 import abba
from register import ARMS
from unified221.edge_admission import qualify, unstarted
from unified221.edge_trial import PEER_TRIAL, summary
from unified221.report import joint_result
from unified221.tests.test_edge16 import sample


def fixture():
    rows, meta = sample()
    ordered = []
    for i, order in enumerate(abba()):
        for j, name in enumerate(order):
            row = rows[5 * i + ARMS.index(name)]
            ordered.append(dict(row, iter=i, position=j))
    receipt = dict(
        process_pass=True,
        sites={
            site: dict(
                rc=0,
                node_rc=0,
                post_reset=True,
                exclusive=True,
                shm_leaks=[],
                progress=300 if site == "a" else None,
            )
            for site in ("a", "d")
        },
    )
    ctrl = dict(frequency_predictions=8, l2_only_locks=2, joint_locks=2, changed=25)
    arms = meta["by_arm"]
    for name in ARMS:
        writes = int(name.startswith("L2-"))
        arms.setdefault(name, deepcopy(arms["L1"])).update(
            iterations=50,
            logical_flops=40,
            FLOP_r=1.0,
            cw_wait_ms=5.0,
            flags=0,
            clock_writes=writes,
            clock_resets=writes,
            observed_sets=writes,
            feedback_evals=int(name == "L2-full"),
            rewrites=int(name == "L2-full"),
            changed=25 if name not in ("Base", "L2-only") else 0,
        )
    meta.update(
        scheme="five",
        name=PEER_TRIAL,
        model="cogvideox_5b",
        domain="360p",
        order=list(ARMS),
        control=ctrl,
        receipt=receipt,
        verdict=joint_result(arms, list(ARMS), False, ctrl, "five", False),
    )
    return ordered, meta


def call(rows, meta, *, published=None):
    if published is None:
        published = dict(summary(rows, meta), independent_report="r")
    return qualify(meta, iter(rows), meta["receipt"], published, "r")


def test_independent_complete_pair_eligible():
    rows, meta = fixture()
    verdict = call(rows, meta)
    assert verdict["counts"]["rank_windows"] == 4800 and not verdict["failed"]
    assert verdict["eligible_for_separate_registration"] is True


@pytest.mark.parametrize(
    "failure",
    [
        "partial",
        "order",
        "timing",
        "coverage",
        "equal_time",
        "equal_energy",
        "wire_reset",
        "node",
        "spill",
        "flops",
        "no_write",
        "base",
        "episode",
        "other",
        "no_feedback",
        "stale_summary",
        "missing_sample",
    ],
)
def test_rejects_noop_or_failed_observation(failure):
    rows, meta = fixture()
    v = meta["by_arm"]
    last = rows[-1]["raw"][-1]
    published = None
    if failure == "partial":
        rows.pop()
    if failure == "order":
        rows[47], rows[48] = rows[48], rows[47]
    if failure == "timing":
        v["L2-only"]["cw_wait_ms"] = 5.000001
    if failure == "coverage":
        current = next(r for r in reversed(rows) if r["arm"] == "L2-full")
        current["raw"][-1]["phases"][0]["release_edge"]["observed_ns"] = 49
    if failure == "equal_time":
        v["L1"]["wall_ns"] = v["L2-full"]["wall_ns"]
        assert meta["verdict"]["qualified_triple"]
    if failure == "equal_energy":
        v["L1"]["board_mj"] = v["L2-full"]["board_mj"]
    if failure == "wire_reset":
        meta["receipt"]["sites"]["d"]["post_reset"] = False
    if failure == "node":
        del meta["receipt"]["sites"]["d"]
    if failure == "spill":
        meta["receipt"]["sites"]["d"]["shm_leaks"] = ["segment"]
    if failure == "flops":
        v["L2-only"]["logical_flops"] += 1
    if failure == "no_write":
        v["L2-only"]["clock_writes"] = 0
    if failure == "base":
        v["Base"]["clock_resets"] = 1
    if failure == "episode":
        v["Base"]["iterations"] = 49
    if failure == "other":
        meta["name"] = "edge123pc360g"
    if failure == "no_feedback":
        v["L2-full"]["feedback_evals"] = 0
    if failure == "stale_summary":
        published = dict(summary(rows, meta), independent_report="other")
    if failure == "missing_sample":
        last["n"] = 0
    with pytest.raises(AssertionError):
        call(rows, meta, published=published)


def test_trial_is_independent_and_started_main_is_ineligible():
    spec = dict(
        kind="video", world=16, model="cogvideox_5b", domain="360p", scheme="five"
    )
    trial = dict(spec, chronology=dict(release_edge=dict(trial=PEER_TRIAL)))
    history = [
        (PEER_TRIAL, trial),
        ("solo", dict(spec, world=8)),
        ("even", dict(spec, scheme="megatron")),
    ]
    unstarted(spec, history)
    with pytest.raises(AssertionError):
        unstarted(spec, [*history, ("main", spec)])
    with pytest.raises(AssertionError):
        unstarted(spec, [("not-the-trial", trial)])
    with pytest.raises(AssertionError):
        unstarted(dict(spec, world=8), [])

from copy import deepcopy
import pytest
from unified221.trace import verify, meter
from unified221.report import joint_result, delta


def test_never_round_metered_integers():
    large = (1 << 61) + 123
    verify([large], (large,))
    with pytest.raises(AssertionError):
        verify([large - 1], (large,))
    with pytest.raises(AssertionError):
        verify(float(large), large)


def test_endpoint_audit():
    r = dict(
        i=2,
        a=101,
        b=140,
        ns=39,
        mj=1300,
        meter_ns=[7, 8],
        n=2,
        c4=1,
        sm=1500,
        mean_w=702,
        max_w=704,
        phases=[
            dict(
                i=0,
                start=110,
                end=133,
                target=0,
                samples=1,
                observed=0,
                mean_sm_mhz=1450,
            )
        ],
        writes=[],
        parking=[],
        clock_anomalies=[],
    )
    t = dict(
        i=2,
        a=101,
        b=140,
        pre=94,
        post=148,
        e0=1,
        e1=1301,
        points=[
            [92, 900, 80000, 4],
            [108, 1550, 700000, 12],
            [130, 1450, 704000, 0],
            [147, 900, 80000, 4],
        ],
    )
    assert meter(t, r, 2) == 1
    for k in ("a", "b", "e0", "pre", "post", "i"):
        bad = deepcopy(t)
        bad[k] += 1
        with pytest.raises(AssertionError):
            meter(bad, r, 2)
    wrong = deepcopy(r)
    wrong["phases"][0]["observed"] = 1
    with pytest.raises(AssertionError):
        meter(t, wrong, 2)


def test_no_exit_only_or_sign_only_claim():
    ctr = dict(changed=1, frequency_predictions=20, l2_only_locks=1, joint_locks=1)
    arms = ["Base", "L1", "L2-only", "L2-open", "L2-full"]

    def task(ns, mj, b, w):
        return dict(
            changed=1,
            feedback_evals=1,
            rewrites=1,
            wall_ns=ns,
            board_mj=mj,
            bubble_gpu_ns=b,
            P_avg_w=mj * 1e6 / ns,
            clock_writes=w,
            observed_sets=w,
        )

    totals = dict(
        zip(
            arms,
            [
                task(100, 100, 50, 0),
                task(90, 98, 40, 0),
                task(100, 99, 42, 1),
                task(91, 92, 52, 1),
                task(89, 94, 42, 2),
            ],
            strict=True,
        )
    )

    def verdict(flag=False):
        return joint_result(totals, arms, flag, ctr, "five", False)

    assert verdict()["qualified_triple"]
    assert not verdict(True)["qualified_double"]
    assert verdict(True)["status"] == "HOLD"
    totals["L2-full"]["wall_ns"] = 91
    assert verdict()["status"] == "NO_DOUBLE_WIN"
    totals["L2-full"]["rewrites"] = 0
    assert verdict()["status"] == "NO_EFFECT_PROOF"
    assert delta(totals["L2-full"], totals["Base"])["wall_ns"] == pytest.approx(-9)

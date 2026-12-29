"""Connection checks outside all SP12 calibration windows, without new heartbeats."""

from unified221 import peer_liveness


def applies(plan):
    # A local-only calibration or application must keep its original wait policy.
    if plan["kind"] != "video-pilot" or plan["world"] != 16 or "pair2" not in plan:
        return False
    if not any(int(x["sp"]) > 8 for x in plan["grid"]):
        return False
    assert plan["pair2"]["channels"] == 16
    assert plan["pair2"]["operators"] == "op123d"
    assert sorted(
        (x["op"], x["sp"], x["target"], x["split"]) for x in plan["grid"] if x["sp"] > 8
    ) == [("DIT", 12, 0, "fit"), ("VAE", 12, 0, "fit")]
    assert (12, 1) in map(tuple, plan["menu"])
    return True


def default_minutes(plan):
    # Only the global group has inactive ranks waiting on a whole model pass.
    # Transfer and broker deadlines and the guard's 600 s progress check are unchanged.
    return 30 if applies(plan) else 10


def before(plan, rank, gather):
    if applies(plan):
        return peer_liveness.audit(rank, gather, 1 + plan["pair2"]["channels"])
    return None


def after(plan, rank, gather, links):
    assert (links is not None) == applies(plan)
    if links is not None:
        peer_liveness.audit(rank, gather, 1 + plan["pair2"]["channels"], links)

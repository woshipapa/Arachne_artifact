"""An existing first-copy trial cannot stand in for the new physical validation."""

from copy import deepcopy
import pytest
from unified221.tests.test_edge_admission import fixture, call
from unified221.edge_admission import qualify
from unified221.edge_trial import summary
from unified221.byte_edge import TRIAL, contract


def test_all_arms_include_every_marker_and_cannot_reuse_old_verdict():
    rows, meta = fixture()
    previous = call(rows, meta)
    meta["name"] = TRIAL
    with pytest.raises(AssertionError):
        summary(rows, meta)
    for r in rows:
        for lane in r["raw"]:
            for p in lane["phases"]:
                mark = p["release_edge"]
                mark.update(byte_edge=deepcopy(contract()["layout"]), copied=3170893824)
                p["gradient"] = dict(payload_bytes=9512681472, params=168, unused=0)
    result = summary(rows, meta)
    assert result["counts"]["third_byte_checks"] == 4800
    verdict = dict(result, independent_report="d")
    assert (
        qualify(meta, iter(rows), meta["receipt"], verdict, "d", expected=TRIAL)
        == verdict
    )
    with pytest.raises(AssertionError):
        qualify(meta, iter(rows), meta["receipt"], previous, "d", expected=TRIAL)
    # Warmup Boost, measured Boost and a locked phase are each checked.
    for i in (0, 51, 298):
        m = rows[i]["raw"][-1]["phases"][-1]["release_edge"]
        original = m["copied"]
        m["copied"] = m["byte_edge"]["first_bytes"]
        with pytest.raises(AssertionError):
            summary(rows, meta)
        m["copied"] = original

"""Two-site protocol isolation, sparse calibration, per-width pricing and native replay."""

from copy import deepcopy
import json
from pathlib import Path
import pytest

from unified221 import audit124, byte_edge, edge, edge_trial, fabric124 as f, revision
from unified221.registry import widths
from unified221.tests.test_byte_edge import original
from unified221.tests.test_fabric124 import tasks


def plan():
    p = original()
    p.update(pins=revision.DEEP, fit=dict(native_locks=0, native=[[0]]))
    p["chronology"]["tcp124"] = dict(
        placement=f.IDENTITY,
        registration="d" * 64,
        calibration=dict(
            layers=42,
            source=f.REFERENCE,
            framework=f.FRAMEWORK,
            sha256=f.MODULE_SHA,
            fit=dict(resolved_mode="dit_only"),
            rows=[dict(target=0)],
        ),
    )
    return p


def test_dedicated_paths_and_unchanged_marker():
    p = plan()
    name = p["provenance"]["pilot"] + ".json"
    trial = edge_trial.variant(p, "protocol", "file", "manifest", byte_edge.SITE_TRIAL)
    assert revision.oracle_path(Path("."), trial) == Path("unified-oracle-124") / name
    assert "release_edge" not in p["chronology"] and edge.enabled(trial)
    rule = trial["chronology"]["release_edge"]["byte_rule"]
    assert rule == byte_edge.contract() and rule["layout"]["ordinal"] == 56
    assert edge.trial_timing(trial) == dict(
        restore_lead_ms=120.0, min_lock_phase_ms=500.0
    )
    trial["chronology"]["release_edge"]["trial"] = byte_edge.TRIAL
    with pytest.raises(AssertionError):
        edge.enabled(trial)
    with pytest.raises(AssertionError):
        edge_trial.variant(p, "a", "b", "c", byte_edge.TRIAL)
    with pytest.raises(AssertionError):
        edge_trial.variant(original(), "a", "b", "c", byte_edge.SITE_TRIAL)
    p["chronology"].pop("tcp124")
    assert revision.oracle_path(Path("."), p) == Path("unified-oracle-2") / name


@pytest.mark.parametrize(
    "wrong", ["uniform", "locked", "new-cost", "width", "fit", "transport", "digest"]
)
def test_mismatched_provenance_rejected(wrong):
    p = plan()
    f.verify_binding(p)
    m = p["chronology"]["tcp124"]
    c = m["calibration"]
    if wrong == "uniform":
        p["scheme"] = "megatron"
    if wrong == "locked":
        c["rows"][0]["target"] = 900
    if wrong == "new-cost":
        p["fit"]["native"][0][-1] = 1050
    if wrong == "width":
        p["world"] = 8
    if wrong == "fit":
        c["fit"]["resolved_mode"] = "other"
    if wrong == "transport":
        p["chronology"]["video_link"] = {}
    if wrong == "digest":
        c["sha256"] = "0" * 64
    with pytest.raises(AssertionError):
        f.verify_binding(p)


def test_only_training_boost_observations():
    from register import FRAMES

    p = plan()
    p.update(res="360p", grid=[])
    frames = FRAMES["360p"]
    selected = [i for i in range(13, 86, 4) if i not in frames[1]][:3]
    train = {}
    for op in ("DIT", "VAE"):
        for sp in widths(16, p["model"]):
            for frame in selected if sp == 2 else selected[:1]:
                for hz in (0, 900, 1050, 1650):
                    p["grid"].append(
                        dict(
                            shape=[1, frame, 352, 656],
                            op=op,
                            sp=sp,
                            split="fit",
                            target=hz,
                        )
                    )
                    train[p["model"], p["res"], 352, 656, op, 1, frame, sp, hz] = dict(
                        ms=3.5 if not hz else -1
                    )
    test_frame = next(iter(frames[1]))
    p["grid"].append(
        dict(shape=[1, test_frame, 352, 656], op="DIT", sp=2, split="held", target=0)
    )
    rows = f.boost_rows(p, train)
    assert len(rows) == 12 and all(v["target"] == 0 and v["ms"] == 3.5 for v in rows)
    polluted = deepcopy(train)
    polluted[p["model"], p["res"], 352, 656, "DIT", 1, test_frame, 2, 0] = dict(ms=1)
    with pytest.raises(AssertionError):
        f.boost_rows(p, polluted)
    p["grid"][-1]["split"] = "fit"
    with pytest.raises(AssertionError):
        f.boost_rows(p, polluted)


@pytest.mark.parametrize("op", ["native", "boost"])
@pytest.mark.parametrize("width", [12, 16])
@pytest.mark.parametrize("ms", [1.0, 1e6])
def test_inclusive_network_and_unchanged_neighbors(monkeypatch, op, width, ms):
    import link58
    import math

    params = dict(A=2.0, B=0.5)
    rate = 12.0 / 1200
    cfg = dict(
        fit=dict(fit_params={width: params}), wide={str(width): dict(per_byte_ms=rate)}
    )
    spec = dict(tcp124=cfg, model="hunyuan_60l", res="720p")

    def volume(key, left):
        assert (
            key == ("hunyuan_60l", "720p", 704, 1280, "DIT", 1, 33, width, 0)
            and left == width // 2
        )
        return 1200

    monkeypatch.setattr(link58, "bytes_per_direction", volume)
    row = dict(native=ms, boost=0.1, physical={width // 2: dict(ms=ms)})
    for item in (row, json.loads(json.dumps(row))):
        pay, audit = f.ga_time(spec, [1, 33, 704, 1280], "DIT", width, item, op)
        assert pay * (1 + 2 * math.exp(-0.5)) == pytest.approx(max(ms, 12.0))
        assert audit["residual_ms"] == max(ms - 12.0, 0.0)
        assert f.ga_time(spec, [], "DIT", 6, item, op) == (item[op], None)
        assert f.ga_time(spec, [], "VAE", width, item, op) == (item[op], None)


def test_replay_both_split_corners():
    s = {"calls": 20, "0+3": 10, "3+0": 10, "2+1": 8}
    assert audit124.counts(dict(feasible_splits=s)) == dict(calls=20, left=10, right=10)
    for k in ["0+3", "3+0", "calls"]:
        with pytest.raises((AssertionError, KeyError)):
            audit124.counts(
                dict(feasible_splits={x: v for x, v in s.items() if x != k})
            )


@pytest.mark.parametrize(
    "src,dst,n",
    [([4], [8, 10], 1), ([0, 8], [1, 5], 0), ([3], [5, 7], 0), ([1, 2], [8], 0)],
)
def test_replay_colocation_preserves_identity(src, dst, n):
    before = tasks(src, dst)
    got, moved = audit124.relocated(before)
    assert moved == n and got == f.colocate(before)
    assert before[0]["gpus"] == src and got[1]["gpus"] == dst

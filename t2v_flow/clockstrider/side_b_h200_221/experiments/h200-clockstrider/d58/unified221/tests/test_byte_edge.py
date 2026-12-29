"""One existing blocking-copy boundary in all five arms, real CPU BF16 gradients."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch

from register import ARMS
from unified221 import byte_edge as b
from unified221.edge import Boundary, enabled, trial_timing
from unified221.edge_trial import variant, PEER_TRIAL
from unified221.gradient import HostGrads
from unified221.calibration import TAG


def original():
    link = {"medium": "Gloo/TCP", "operators": {"operators": "op123d"}}
    return dict(
        world=16,
        model="cogvideox_5b",
        geometry=[42, 48, 64],
        scheme="five",
        domain="360p",
        kind="video",
        menu=[[1, 1], [2, 1], [3, 1], [6, 1]],
        direct=dict(version=TAG, parent="a" * 64, protocol="b" * 64, mhz=[1050, 900]),
        provenance=dict(pilot="c123pc360g", link=link),
        chronology={"video_link": link},
        records=[dict(input=9, targets=[0, 1200])],
    )


def test_only_the_registered_marker_changes():
    src = original()
    prior = variant(src, "old", "p", "m", PEER_TRIAL)
    t = variant(src, "new", "p", "m", b.TRIAL)
    assert (
        trial_timing(t)
        == trial_timing(prior)
        == dict(restore_lead_ms=120.0, min_lock_phase_ms=500.0)
    )
    z = t["chronology"]["release_edge"]
    assert z.pop("byte_rule") == b.contract()
    with pytest.raises(AssertionError):
        enabled(t)
    z.update(
        mode=prior["chronology"]["release_edge"]["mode"],
        trial=PEER_TRIAL,
        protocol="old",
    )
    assert t == prior and src == original()


@pytest.mark.parametrize(
    "parts,ordinal",
    [([1, 1, 1], 1), ([1, 1, 8], 3), ([3, 1, 4, 4], 2), ([1, 3, 4, 6], 3)],
)
def test_first_crossing_does_not_assume_equal_copy_sizes(parts, ordinal):
    q = b.crossing(parts)
    assert q["ordinal"] == ordinal
    assert (
        3 * q["previous_bytes"]
        < sum(parts)
        <= 3 * (q["previous_bytes"] + q["trigger_bytes"])
    )


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("ready", [True, False])
def test_identical_observer_on_initial_and_accumulated_gradients(arm, ready):
    sizes = (3, 1, 4, 4) * 3
    net = torch.nn.ParameterList(
        [torch.nn.Parameter(torch.zeros(n, dtype=torch.bfloat16)) for n in sizes]
    )
    host = HostGrads(net)
    host.byte_rule = b.crossing(tuple(2 * k for k in sizes))
    hz = 0 if arm in ("Base", "L1") else 1200
    for step in (1, 2):
        actions = []
        for p in net:
            p.grad = torch.ones_like(p)

        class Event:
            def record(self):
                actions.append("enqueue")

            def query(self):
                actions.append("query")
                # Three tensors have been released. The fourth has reached
                # host memory and is still held until this query returns.
                assert all(p.grad is None for p in net[:3])
                assert all(p.grad is not None for p in net[3:])
                assert all((host.host[i] == step).all() for i in range(4))
                return ready

        class Program:
            local = [7]
            targets = {7: hz}
            lookahead = 0

            def after(self, clock, i, nxt):
                assert i == 7 and nxt is None
                if hz:
                    self.lookahead += 1
                    clock.append("reset")

        marker = Boundary(Program(), actions, 7, Event())
        marker.backward_enqueued()
        receipt = host.flush(marker)
        assert actions == ["enqueue", "query"] + (["reset"] if ready and hz else [])
        row = marker.finish()
        assert row["copied"] == 24 and row["byte_edge"]["ordinal"] == 4
        assert row["requested"] == bool(ready and hz)
        assert actions.count("reset") == int(bool(hz))
        assert receipt["payload_bytes"] == 72 and receipt["added_bytes"] == 72 * (
            step - 1
        )
        assert all(p.grad is None for p in net)
        assert (host.store == step).all()


def mock_host():
    return NS(
        expected=None,
        byte_rule=None,
        params=[
            (str(i), torch.empty(size // 2, dtype=torch.bfloat16, device="meta"))
            for i, size in enumerate(b.cog_sizes())
        ],
    )


def test_real_shape_admission_and_uneven_copies():
    h = mock_host()
    plan = variant(original(), "v", "p", "m", b.TRIAL)
    layout = b.bind(h, dict(bytes=9512681472, unused=[], peak_abs=1.0), plan)
    assert h.expected == set(range(168))
    assert layout == dict(
        total=9512681472,
        params=168,
        first_bytes=56623104,
        previous_bytes=3095396352,
        trigger_bytes=75497472,
        ordinal=56,
    )
    g = dict(params=168, payload_bytes=9512681472, unused=0)
    m = dict(copied=3170893824, byte_edge=layout)
    b.verify_copy(m, g)
    for a in (m["byte_edge"], g):
        for k, v in a.items():
            for fake in (v + 1, float(v)):
                old = a[k]
                a[k] = fake
                with pytest.raises(AssertionError):
                    b.verify_copy(m, g)
                a[k] = old
    with pytest.raises(AssertionError):
        b.verify_copy(dict(m, copied=56623104), g)


@pytest.mark.parametrize(
    "problem",
    ["bytes", "unused", "dtype", "permutation", "prior", "fraction", "world", "name"],
)
def test_bad_admission_before_first_warmup(problem):
    h = mock_host()
    admission = dict(bytes=9512681472, unused=[], peak_abs=1.0)
    plan = variant(original(), "v", "p", "m", b.TRIAL)
    binding = plan["chronology"]["release_edge"]
    saved = deepcopy(binding)
    if problem == "bytes":
        admission["bytes"] -= 1
    if problem == "unused":
        admission["unused"] = ["unused"]
    if problem == "dtype":
        h.params[2] = ("p", h.params[2][1].float())
    if problem == "permutation":
        h.params.reverse()
    if problem == "prior":
        h.expected = {1, 7}
    if problem == "fraction":
        binding["byte_rule"]["denominator"] = 4
    if problem == "world":
        plan["world"] = 8
    if problem == "name":
        binding["trial"] = PEER_TRIAL
    with pytest.raises(AssertionError):
        b.bind(h, admission, plan)
    assert h.byte_rule is None and saved["byte_rule"] == b.contract()

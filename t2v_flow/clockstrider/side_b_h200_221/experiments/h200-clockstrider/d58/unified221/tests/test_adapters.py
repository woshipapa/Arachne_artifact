import math
import pytest
from unified221.video_fit import VideoPhysics
from unified221.registry import pilot
from plan58 import base_dir
from register import read
from price_video import key




def test_host_wait_is_inclusive(monkeypatch):
    from unified221 import video_fit

    spec = dict(model="cogvideox_5b", world=8, res="1080p")
    point = dict(
        op="DIT",
        sp=1,
        target=0,
        shape=[1, 33, 1072, 1936],
        split="fit",
        count=1,
        backward=[[dict(a2a_ms=0, blocking_ns=12000000000)]],
    )
    k = key(spec, "DIT", point["shape"], 1, 0)
    monkeypatch.setattr(video_fit.video, "extract", lambda *args: {k: dict(ms=33000)})
    x = video_fit.training(spec, [point])[k]
    assert x["ms"] == 33000 and x["host_ms"] == 12000 and x["comm_ms"] == 0

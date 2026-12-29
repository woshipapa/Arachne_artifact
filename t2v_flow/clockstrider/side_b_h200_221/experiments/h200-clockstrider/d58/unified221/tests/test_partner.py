import pytest
from unified221.network import select


def test_network_selection_has_fixed_cost_and_tie_rule():
    rows = [
        dict(case=j, channels=k, ms=500 if k else 600, directed=2**20)
        for j in range(2)
        for k in [0, 4, 8, 16]
    ]
    assert select(rows, "video") == dict(channels=4, MiB_s=2)
    with pytest.raises(AssertionError):
        select(rows[:-1], "video")
    flex = [dict(case=j, channels=4, ms=500, directed=j * 2**20) for j in (64, 1024)]
    assert select(flex, "flex") == dict(channels=4, MiB_s=2048)
    flex[0]["channels"] = 16
    with pytest.raises(AssertionError):
        select(flex, "flex")

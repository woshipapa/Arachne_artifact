"""Explain R103 held predictions using the sealed interpolation brackets only."""

from bisect import bisect_left
import math
import sys

from package58 import EXP
from plan58 import check_list, root, base_dir, committed
from price_video import reference, key
from register import read, write


def audit(folder):
    source = read(folder / "receipt.json")
    check_list(folder)
    plan = read(root() / source["plan"])
    group = base_dir() / "unified-plans" / folder.name
    check_list(group)
    app = read(group / "plan.json")
    assert app["provenance"]["manifest"] == committed(folder / "SHA256SUMS")
    oracle = base_dir() / "unified-oracle" / (folder.name + ".json")
    score = read(oracle)
    assert score["plan"] == committed(group / "SHA256SUMS")
    values = read(folder / "a" / EXP / "result.json")["rows"]
    rows = []
    for r, spec in zip(values, plan["grid"], strict=True):
        if spec["op"] != "VAE" or spec["target"]:
            continue
        assert all(r[k] == v for k, v in spec.items())
        k = key(plan, "VAE", spec["shape"], spec["sp"])
        t = math.ceil(math.ceil(k[6] / 4) / k[7])
        assert int(t >= 3) == r["observed_temporal"]
        rows.append(
            dict(
                key=k,
                split=spec["split"],
                batch=k[5],
                frames=k[6],
                sp=k[7],
                local_frames=t,
                temporal=t >= 3,
                work=reference().vae_work(k),
                ms=r["ms"],
                energy_j=r["j"],
            )
        )
    fit = sorted((v for v in rows if v["split"] == "fit"), key=lambda v: v["work"])
    points = reference().Encoder(
        {r["key"]: dict(steady=dict(ms=r["ms"], energy_j=r["energy_j"])) for r in fit}
    )
    work = [x for x, y in points.points]
    tests = []
    for obs, pair in zip(
        (v for v in rows if v["split"] == "held"), score["tests"]["CS_VAE"], strict=True
    ):
        assert tuple(pair["key"]) == obs["key"]
        x = obs["work"]
        idx = min(max(1, bisect_left(work, x)), len(work) - 1)
        lo, hi = work[idx - 1 : idx + 1]
        assert [obs["ms"], obs["energy_j"]] == pair["measured"]
        ms, j = points(obs["key"])
        assert [ms, j * obs["sp"]] == pair["predicted"]
        tests.append(
            dict(
                **obs,
                brackets=[v for v in fit if v["work"] in (lo, hi)],
                extrapolated=not lo <= x <= hi,
                exact_match=x in work,
                predicted_ms=ms,
                predicted_j=j * obs["sp"],
                signed_T_pct=100 * (ms / obs["ms"] - 1),
                signed_E_pct=100 * (j * obs["sp"] / obs["energy_j"] - 1),
            )
        )
    return dict(plan=score["plan"], oracle=committed(oracle), fit=fit, held=tests)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        output = base_dir() / "unified-diagnosis" / (arg + ".json")
        output.parent.mkdir(exist_ok=True)
        assert not output.exists()
        write(output, audit(base_dir() / "raw" / arg))

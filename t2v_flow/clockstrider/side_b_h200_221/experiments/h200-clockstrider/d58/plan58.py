"""Host-side provenance gates, plan output and independent forecast scoring."""

from pathlib import Path
from math import fsum
import csv
import os
from register import read, filehash, CLOCKS, git, sha, ARMS
from package58 import EXP


def check_list(folder):
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert filehash(folder / name) == digest, name


def seal(folder):
    with (folder / "SHA256SUMS").open("x") as out:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p != folder / "SHA256SUMS":
                print(filehash(p), p.relative_to(folder), file=out, sep="  ")
    check_list(folder)


def base_dir():
    return Path(__file__).resolve().parents[3] / "results/h200-clockstrider/d58"


def root():
    return base_dir().parents[2]


def committed(path):
    name = str(path.resolve().relative_to(root()))
    data = git(root(), "show", "HEAD:" + name)
    assert sha(data) == filehash(path), path
    return sha(data)


def pilot_source(folder, kind):
    check_list(folder)
    committed(folder / "SHA256SUMS")
    receipt = read(folder / "receipt.json")
    assert receipt["process_pass"] and receipt["pure_candidates"] == 36
    source = root() / receipt["plan"]
    assert committed(source) == receipt["plan_sha256"]
    spec = read(source)
    from canonical58 import PIN

    assert spec["canonical"] == PIN and spec["sp1_group"]
    assert source.parent == base_dir() / "r108"
    check_list(source.parent)
    committed(source.parent / "SHA256SUMS")
    assert spec["kind"] == kind and spec["clocks"] == list(CLOCKS)
    from site58 import workers, layout

    device_rows = workers(folder)
    primary = layout(receipt)[0]
    assert len(device_rows) == spec["world"]
    data = read(folder / primary / EXP / "result.json")
    assert (
        data["plan"] == receipt["plan_sha256"]
        and data["code"]["code"] == receipt["code"]
    )
    assert len(data["rows"]) == receipt["sites"][primary]["progress"]
    # No oracle values enter pricing, error bands, power estimates or admission.
    idle = []
    for k in receipt["sites"]:
        with (folder / k / EXP / "pre.csv").open() as stream:
            idle.extend(float(r["power.draw"]) for r in csv.DictReader(stream))
    assert len(idle) == spec["world"] and all(0 < w < 150 for w in idle)
    provenance = dict(
        pilot=folder.name,
        manifest=filehash(folder / "SHA256SUMS"),
        pilot_code=receipt["code"],
        sites=list(layout(receipt)),
        plan_code=git(root(), "rev-parse", "HEAD").decode().strip(),
        idle_w=fsum(idle) / len(idle),
    )
    return spec, data["rows"], provenance


def collect(rows):
    assert len(rows) == 60 and [p["source"]["index"] for p in rows] == list(range(60))
    assert [p["source"]["warmup"] for p in rows] == [True] * 10 + [False] * 50
    return dict(
        changed=sum(p["changed"] for p in rows[10:]),
        order_changed=sum(p["order_changed"] for p in rows[10:]),
        l2_only_locks=sum(bool(f) for p in rows[10:] for f in p["base"]["targets"]),
        joint_locks=sum(bool(f) for p in rows[10:] for f in p["l1"]["targets"]),
        frequency_predictions=sum(
            len(t["prices"]) - 1
            for p in rows[10:]
            for path in ("base", "l1")
            for t in p[path]["tasks"]
        ),
        baseline_locked_points=0,
        baseline_targets=0,
    )


def package(kind, spec, domain, rows, provenance, model_fit):
    return dict(
        canonical=spec["canonical"],
        source_inputs=spec["inputs"],
        input_manifest=committed(base_dir() / "r108/SHA256SUMS"),
        sp1_group=True,
        kind=kind,
        world=spec["world"],
        model=spec["model"],
        geometry=spec["geometry"],
        domain=domain,
        arms=ARMS,
        clocks=CLOCKS,
        records=rows,
        provenance=provenance,
        fit=model_fit,
        control=collect(rows),
        acts=spec.get("acts", "resident"),
        parameters=dict(
            read(base_dir() / "registration/matrix.json"),
            flex_holdout=[512, 8192, 65536],
        ),
    )


def score_fields(tests):
    assert tests and all(
        r["measured"][i] > 0 and r["predicted"][i] > 0 for i in range(2) for r in tests
    )
    return dict(
        n=len(tests),
        **{
            k: fsum(100 * abs(r["predicted"][i] / r["measured"][i] - 1) for r in tests)
            / len(tests)
            for i, k in enumerate(("T_MAPE_pct", "E_MAPE_pct"))
        },
    )


def check_source_env():
    r = root()
    check_list(base_dir() / "registration")
    assert not git(r, "status", "--porcelain", "--", str(Path(__file__).parent)), (
        "Commit planner code before use"
    )
    assert os.environ.get("OMP_NUM_THREADS") == "1"


def digest_file(path, rel):
    assert (
        filehash(path) == read(base_dir() / "registration/bindings.json")["sha256"][rel]
    )

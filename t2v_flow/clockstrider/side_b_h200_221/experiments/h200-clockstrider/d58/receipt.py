"""Read downloaded immutable evidence; no imputation or retry stitching."""

import csv
import json
import sys
from pathlib import Path
from register import read, filehash, write, pure, S8, S16
from package58 import EXP


def audit(folder):
    args = read(folder / "args.json")
    out = dict(sites={}, pure_candidates=0, plan=args["plan"], package=args["package"])
    assert filehash(folder / "PACKAGE.SHA256SUMS") == args["package"]
    for s in args["sites"]:
        base = folder / s
        assert filehash(base / "PACKAGE.SHA256SUMS") == args["package"]
        exp = base / EXP
        source = read(exp / "source.json")
        for k in ("code", "registration"):
            assert out.setdefault(k, source[k]) == source[k]
        assert out.setdefault("plan_sha256", source["plan"]) == source["plan"]
        assert read(exp / "identity-receipt.json")["plan"] == source["plan"]
        a = read(exp / "after.json")
        post = list(csv.DictReader((exp / "post_reset.csv").open()))
        reset = (
            len(post) == 8
            and a["idle"]
            and not a["leaked"]
            and read(exp / "reset.json")["rc"] == 0
            and all(
                float(r["power.limit"]) == 700
                and int(r["memory.used"]) == int(r["utilization.gpu"]) == 0
                and int(r["clocks.current.sm"]) <= 500
                and float(r["power.draw"]) < 150
                for r in post
            )
        )
        cli = read(base / "results/h200-clockstrider/run-1/report.json")
        node = dict(
            rc=int((base / "exit_rc").read_text()),
            node_rc=int((exp / "node_rcs.txt").read_text().split()[1]),
            post_reset=reset,
            shm_leaks=a["leaked"],
            status=cli["status"],
            exclusive=cli["hardware_env"]["gpu_exclusive_verified"],
            peaks_mhz=[int(r["clocks.current.sm"]) for r in post],
            progress=None,
        )
        if (exp / "iter_progress.jsonl").exists():
            node["progress"] = sum(
                1 for line in (exp / "iter_progress.jsonl").open() if json.loads(line)
            )
        if (exp / "clock-probe.json").exists():
            c = read(exp / "clock-probe.json")
            node.update(
                lock_observed=sum(1500 in x["at"] for x in c),
                boost_observed=sum(max(x["after"]) > 1500 for x in c),
                ranges=sorted(set(y for x in c for y in x["at"])),
                probe_cards=len(c),
            )
            assert len(c) == len(args["sites"]) * 8
        out["sites"][s] = node
    for n, d in ((8, S8), (16, S16)):
        for m, menu in d.items():
            for sp in menu:
                assert pure(m, sp, n) == (sp, 1)
                out["pure_candidates"] += 1
    out["process_pass"] = all(
        n["rc"] == n["node_rc"] == 0
        and n["exclusive"]
        and n["post_reset"]
        and n["status"] == "success"
        and n.get("lock_observed") == n.get("boost_observed") == n.get("probe_cards")
        for n in out["sites"].values()
    )
    return out


def record(folder, target):
    import shutil

    info = audit(folder)
    target.mkdir(parents=True, exist_ok=False)
    for name in ["args.json", "PACKAGE.SHA256SUMS"]:
        shutil.copy2(folder / name, target / name)
    for k in info["sites"]:
        shutil.copytree(folder / k, target / k)
        assert not any(p.is_symlink() for p in (target / k).rglob("*"))
    write(target / "receipt.json", info)
    with (target / "SHA256SUMS").open("x") as f:
        for p in sorted(target.rglob("*")):
            if p.is_file() and p != target / "SHA256SUMS":
                print(filehash(p), p.relative_to(target), file=f, sep="  ")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        record(*map(Path, sys.argv[1:]))
    else:
        print(json.dumps(audit(Path(sys.argv[1])), indent=2))
